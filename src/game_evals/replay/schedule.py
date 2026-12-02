"""Resolve and freeze the Avalon replay protocol before dispatch."""

import hashlib
import json
import tomllib
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ..experiment import validate_max_output_tokens
from .forecast import (
    INSTRUCTIONS,
    PROMPT_VERSION,
    TASK,
    brier_score,
    forecast_task,
    scoring_key,
    validate_forecast,
)
from .reader import (
    CLUE_CONDITIONS,
    CONDITIONS,
    DATASET_REVISION,
    checkpoints,
    clue_pair_views,
    load_game,
    load_manifest,
    seat_view,
    servant_seats,
)

BENCHMARK_MODELS = ("gpt-5-nano", "gpt-5.6-luna", "gpt-6-luna")
REQUESTED_MODELS = {
    "gpt-5-nano": "gpt-5-nano-2025-08-07",
    "gpt-5.6-luna": "gpt-5.6-luna",
    "gpt-6-luna": "gpt-6-luna",
}
REASONING_EFFORT = "medium"
CHECKPOINT_RULE = "before_team_approval_ballot"
REPEAT_RULE = "stable-strict-development-rankings-v1"


def _prompt_fingerprint():
    return hashlib.sha256(INSTRUCTIONS.encode()).hexdigest()


def _manifest_fingerprint(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _resolve_clue_cases(config, games):
    if "clue_pairs" not in config:
        return {}
    pairs = config["clue_pairs"]
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Replay clue_pairs must be a nonempty list of audited cases")
    fields = {"game", "seat", "checkpoint", "clue_position", "audit"}
    cases = {}
    for pair in pairs:
        if (
            not isinstance(pair, dict) or pair.keys() != fields
            or any(not isinstance(pair[field], str) or not pair[field].strip()
                   for field in fields - {"clue_position"})
            or type(pair["clue_position"]) is not int or pair["clue_position"] < 1
        ):
            raise ValueError(f"Replay clue_pairs require {', '.join(sorted(fields))}")
        if pair["game"] not in games:
            raise ValueError("Replay clue pair game must belong to the selected split")
        identity = pair["game"], pair["seat"], pair["checkpoint"]
        if identity in cases:
            raise ValueError(f"Duplicate replay clue pair for {identity}")
        cases[identity] = pair
    return cases


def resolve_experiment(config_path):
    """Return a frozen snapshot and JSON-serializable logical request rows.

    Each row has identity fields, a view, an adapter task payload and a separate
    privileged scoring key. Persist the snapshot and rows before any dispatch.
    """
    path = Path(config_path)
    with path.open("rb") as config_file:
        config = tomllib.load(config_file)
    snapshot, rows, _ = resolve_schedule(config, path.parent)
    return snapshot, rows


def resolve_schedule(config, directory):
    """Resolve a parsed configuration into a snapshot, requests, and event streams."""
    directory = Path(directory)
    if config["experiment"] != "avalon_replay":
        raise ValueError("Expected an Avalon replay experiment")
    validate_max_output_tokens(config)
    split = config["split"]
    fixture = config.get("fixture")
    configured_models = tuple(config["models"])
    if configured_models != BENCHMARK_MODELS or config["reasoning_effort"] != REASONING_EFFORT:
        raise ValueError("Use the Avalon benchmark lineup at medium reasoning effort")
    if config["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Unknown Avalon replay prompt version")

    manifest_path = directory / config["manifest"]
    manifest = load_manifest(manifest_path)
    if config.get("dataset_revision", manifest["revision"]) != manifest["revision"]:
        raise ValueError("Requested dataset revision does not match the pinned manifest")
    if split not in ("development", "held_out"):
        raise ValueError(f"Unknown Avalon replay split {split!r}")
    if fixture and (split != "development" or config["provider"] != "offline"):
        raise ValueError("Replay fixtures require the offline provider and development split")
    requested_models = (
        REQUESTED_MODELS.copy() if config["provider"] == "openai" or split == "held_out"
        else {model: model for model in configured_models}
    )
    if split == "held_out":
        selection = config.get("repeat_selection")
        if isinstance(selection, str):
            selection_path = directory / selection
            if not selection_path.is_file():
                raise ValueError(
                    "Held-out replay requires the saved development repeat selection at "
                    f"{selection_path}"
                )
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
        repeats = validate_repeat_selection(
            selection, manifest, requested_models, max_output_tokens=config.get("max_output_tokens"),
        )
    else:
        selection = None
        repeats = 1 if fixture else 3

    if fixture and (fixture["game"] not in manifest[split] or fixture["model"] not in configured_models):
        raise ValueError("Replay fixture must select a development game and a benchmark model")

    games = [fixture["game"]] if fixture else manifest[split]
    models = [fixture["model"]] if fixture else list(configured_models)
    clue_cases = _resolve_clue_cases(config, games)
    snapshot = {
        **config,
        "dataset": manifest,
        "dataset_revision": manifest["revision"],
        "manifest_sha256": _manifest_fingerprint(manifest),
        "split": split,
        "games": games,
        "models": list(configured_models),
        "active_models": models,
        "requested_models": requested_models,
        "checkpoint_rule": CHECKPOINT_RULE,
        "conditions": list(CONDITIONS + CLUE_CONDITIONS if clue_cases else CONDITIONS),
        "prompt_version": PROMPT_VERSION,
        "prompt": INSTRUCTIONS,
        "prompt_sha256": _prompt_fingerprint(),
        "repeats": repeats,
        "repeat_decision": selection,
        "validation_retries": 1,
    }
    rows = []
    decisions_by_seat = []
    event_streams = {}
    resolved_clues = {}
    for game in games:
        state = load_game(manifest_path, game, manifest=manifest)
        event_streams[game] = state["events"]
        selected_seats = servant_seats(state)
        decisions = checkpoints(state)
        if fixture:
            if fixture["seat"] not in selected_seats:
                raise ValueError("Replay fixture must select an ordinary servant")
            selected_seats = [fixture["seat"]]
            decisions = [decision for decision in decisions if decision["checkpoint"] == fixture["checkpoint"]]
            if not decisions:
                raise ValueError("Replay fixture must select an existing pre-ballot checkpoint")
        for decision in decisions:
            for seat in selected_seats:
                decisions_by_seat.append({"game": game, "seat": seat, **decision})
                views = {
                    condition: seat_view(state, seat, decision["checkpoint"], condition)
                    for condition in CONDITIONS
                }
                key = scoring_key(state, views["actions_only"])
                identity = game, seat, decision["checkpoint"]
                if identity in clue_cases:
                    pair = clue_cases[identity]
                    pair_views, clue = clue_pair_views(views["with_dialogue"], pair["clue_position"])
                    views.update(pair_views)
                    resolved_clues[identity] = {
                        **pair, **decision, "clue": clue, "game_sha256": manifest["sha256"][game],
                    }
                for model in models:
                    for repeat in range(1, repeats + 1):
                        for condition, view in views.items():
                            rows.append({
                                "game": game, "seat": seat, "checkpoint": decision["checkpoint"],
                                "task": TASK, "condition": condition, "model": model, "repeat": repeat,
                                "view": view, "payload": forecast_task(view), "scoring_key": key,
                            })
    if unresolved := clue_cases.keys() - resolved_clues.keys():
        raise ValueError(f"Replay clue pairs require existing servant pre-ballot cases: {sorted(unresolved)}")
    if resolved_clues:
        snapshot["clue_pairs"] = [resolved_clues[identity] for identity in clue_cases]
    snapshot["schedule"] = decisions_by_seat
    snapshot["request_count"] = len(rows)
    return snapshot, rows, event_streams


def _repeat_identity(row):
    return row["game"], row["seat"], row["checkpoint"], row["model"], row["repeat"]


def validate_development_snapshot(snapshot):
    """Require the frozen settings of a full paid development run."""
    validate_max_output_tokens(snapshot)
    manifest = snapshot.get("dataset")
    if (
        snapshot.get("experiment") != "avalon_replay"
        or snapshot.get("split") != "development"
        or snapshot.get("fixture")
        or snapshot.get("provider") != "openai"
        or snapshot.get("repeats") != 3
        or snapshot.get("prompt_version") != PROMPT_VERSION
        or snapshot.get("prompt_sha256") != _prompt_fingerprint()
        or snapshot.get("prompt") != INSTRUCTIONS
        or snapshot.get("dataset_revision") != DATASET_REVISION
        or not isinstance(manifest, dict)
        or manifest.get("revision") != DATASET_REVISION
        or snapshot.get("manifest_sha256") != _manifest_fingerprint(manifest)
        or snapshot.get("games") != manifest.get("development")
        or snapshot.get("models") != list(BENCHMARK_MODELS)
        or snapshot.get("active_models") != list(BENCHMARK_MODELS)
        or snapshot.get("requested_models") != REQUESTED_MODELS
        or snapshot.get("reasoning_effort") != REASONING_EFFORT
        or snapshot.get("checkpoint_rule") != CHECKPOINT_RULE
        or snapshot.get("conditions") != list(CONDITIONS)
    ):
        raise ValueError("Use a saved three-repeat OpenAI development run with the frozen Avalon replay protocol")


def choose_held_out_repeats(snapshot, schedule, responses, *, development_run_id):
    """Freeze one or three held-out repeats from saved development responses.

    The schedule is the persisted sequence from resolve_experiment. Responses
    are a mapping from (game, seat, checkpoint, model, repeat) to a validated
    percentage mapping or raw response for the with-dialogue condition.
    """
    validate_development_snapshot(snapshot)
    if not isinstance(development_run_id, str) or not development_run_id.strip():
        raise ValueError("Repeat selection requires the development run ID")

    expected = [row for row in schedule if row["condition"] == "with_dialogue"]
    scheduled_games = {row["game"] for row in expected}
    schedule_cells = {_repeat_identity(row) for row in expected}
    expected_cells = {
        (decision["game"], decision["seat"], decision["checkpoint"], model, repeat)
        for decision in snapshot["schedule"]
        for model in BENCHMARK_MODELS
        for repeat in (1, 2, 3)
    }
    if (
        scheduled_games != set(snapshot["games"])
        or len(scheduled_games) != 5
        or schedule_cells != expected_cells
        or len(schedule_cells) != len(expected)
    ):
        raise ValueError("The repeat selection requires the complete development schedule")

    scores = defaultdict(list)
    missing = 0
    for row in expected:
        value = responses.get(_repeat_identity(row))
        try:
            probabilities = validate_forecast(value, row["view"]["targets"])
        except ValueError:
            missing += 1
            continue
        score = brier_score(
            {seat: percent / 100 for seat, percent in probabilities.items()},
            row["scoring_key"]["spies"],
        )
        scores[row["model"], row["repeat"], row["game"]].append(score)

    game_weighted_scores = {}
    if missing == 0:
        for repeat in (1, 2, 3):
            game_weighted_scores[str(repeat)] = {
                model: mean(mean(scores[model, repeat, game]) for game in sorted(scheduled_games))
                for model in BENCHMARK_MODELS
            }
    rankings, repeats = _rank_repeats(game_weighted_scores)
    return {
        "rule": REPEAT_RULE,
        "development_run_id": development_run_id,
        "dataset_revision": snapshot["dataset_revision"],
        "manifest_sha256": snapshot["manifest_sha256"],
        "prompt_version": snapshot["prompt_version"],
        "prompt_sha256": snapshot["prompt_sha256"],
        "models": list(BENCHMARK_MODELS),
        "requested_models": snapshot["requested_models"].copy(),
        "reasoning_effort": REASONING_EFFORT,
        **({"max_output_tokens": snapshot["max_output_tokens"]} if "max_output_tokens" in snapshot else {}),
        "condition": "with_dialogue",
        "eligible_development_predictions": len(expected),
        "missing_development_predictions": missing,
        "rankings": rankings,
        "game_weighted_scores": game_weighted_scores,
        "repeats": repeats,
    }


def _rank_repeats(scores):
    rankings = []
    tied = False
    for repeat in sorted(scores):
        by_model = scores[repeat]
        ranking = sorted(BENCHMARK_MODELS, key=by_model.__getitem__)
        rankings.append(ranking)
        ordered_scores = [by_model[model] for model in ranking]
        tied |= any(
            right - left <= 1e-12 for left, right in zip(ordered_scores, ordered_scores[1:])
        )
    stable = bool(rankings) and all(ranking == rankings[0] for ranking in rankings)
    return rankings, 1 if stable and not tied else 3


def validate_repeat_selection(selection, manifest, requested_models, *, max_output_tokens=None):
    """Check saved provenance and that the evidence supports the chosen count."""
    if (
        not isinstance(selection, dict)
        or selection.get("rule") != REPEAT_RULE
        or selection.get("dataset_revision") != DATASET_REVISION
        or selection.get("manifest_sha256") != _manifest_fingerprint(manifest)
        or selection.get("prompt_version") != PROMPT_VERSION
        or selection.get("prompt_sha256") != _prompt_fingerprint()
        or selection.get("models") != list(BENCHMARK_MODELS)
        or selection.get("requested_models") != REQUESTED_MODELS
        or selection["requested_models"] != requested_models
        or selection.get("reasoning_effort") != REASONING_EFFORT
        or selection.get("condition") != "with_dialogue"
        or type(selection.get("repeats")) is not int
        or selection["repeats"] not in (1, 3)
        or not isinstance(selection.get("development_run_id"), str)
        or not selection["development_run_id"].strip()
    ):
        raise ValueError("Repeat selection does not match the frozen Avalon replay protocol")
    validate_max_output_tokens(selection)
    if selection.get("max_output_tokens") != max_output_tokens:
        raise ValueError("Repeat selection and experiment must use the same max_output_tokens")
    eligible = selection.get("eligible_development_predictions")
    missing = selection.get("missing_development_predictions")
    scores = selection.get("game_weighted_scores")
    if (
        type(eligible) is not int
        or eligible <= 0
        or eligible % (len(BENCHMARK_MODELS) * 3)
        or type(missing) is not int
        or not 0 <= missing <= eligible
        or not isinstance(scores, dict)
        or scores.keys() != (set() if missing else {"1", "2", "3"})
        or any(
            not isinstance(by_model, dict) or by_model.keys() != set(BENCHMARK_MODELS)
            or any(type(score) not in (int, float) or not 0 <= score <= 1 for score in by_model.values())
            for by_model in scores.values()
        )
    ):
        raise ValueError("Repeat selection contains invalid development evidence")
    rankings, repeats = _rank_repeats(scores)
    if selection.get("rankings") != rankings or selection["repeats"] != repeats:
        raise ValueError("Repeat selection count or rankings do not match the development scores")
    return selection["repeats"]
