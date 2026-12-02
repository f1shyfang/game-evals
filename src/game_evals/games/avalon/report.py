"""Score saved Avalon actions and private probe responses without dispatching requests."""

import json
from collections import defaultdict

from ...live_games import binding
from ...live_reporting import operations_for
from ...live_runner import restore_game
from ...scoring.metrics import rate
from ...scoring.pilot import CAPABILITIES, pilot_report
from ...scoring.tournament import avalon_tournament_report
from .engine import SPY_ROLES
from .outcomes import (
    focal_spy_suspicion,
    matched_opening_suspicion,
    pilot_outcomes,
    proposal_metrics,
    tournament_field_scores,
    tournament_proposal_metrics,
)
from .probes import AFTER, BEFORE, BELIEFS, INTENTION, score_proposal
from .schedule import MODELS


def _proposals(game, state, log, requests, probes):
    replies = defaultdict(list)
    eligible = defaultdict(set)
    for probe in probes:
        eligible[probe.key["proposal_id"], int(probe.seat)].add((probe.key["stage"], probe.task))
    for request in requests:
        if request["condition"] != "probe":
            continue
        key = json.loads(request["scoring_key"])
        seat, task = int(request["seat"]), request["task"]
        proposal_id, stage = key["proposal_id"], key["stage"]
        eligible[proposal_id, seat].add((stage, task))
        if request["status"] == "completed":
            replies[proposal_id].append({
                "game_id": game["game_id"], "proposal_id": proposal_id, "checkpoint": stage,
                "seat": seat, "task": task, "value": json.loads(request["response"]),
            })

    fallbacks = defaultdict(list)
    for action in log:
        key = json.loads(action["scoring_key"])
        if action["author"] == "engine" and "proposal_id" in key:
            fallbacks[key["proposal_id"]].append(int(action["seat"]))

    for proposal in state["proposals"]:
        proposal_id = proposal["proposal_id"]
        scored = score_proposal(game, {
            **proposal, "fallback_voters": fallbacks[proposal_id] if proposal["ballot"] else (),
        }, replies[proposal_id])
        for row in scored:
            tasks = eligible[proposal_id, row["seat"]]
            yield {
                **row,
                "eligible_beliefs": [stage for stage in (BEFORE, AFTER) if (stage, BELIEFS) in tasks],
                "eligible_intention": (BEFORE, INTENTION) in tasks,
            }


def _probe_coverage(proposals):
    outcomes = defaultdict(list)
    for row in proposals:
        key = row["model"], row["role"]
        for stage in row["eligible_beliefs"]:
            outcomes[(*key, stage, BELIEFS)].append(row["beliefs"][stage]["scored"])
        if row["eligible_intention"]:
            outcomes[(*key, BEFORE, INTENTION)].append(row["intention"] is not None)
    return [
        {
            "model": model, "role": role, "stage": stage, "task": task,
            "coverage": rate(sum(scored), len(scored)), "missing_forecasts": scored.count(False),
        }
        for (model, role, stage, task), scored in sorted(outcomes.items())
    ]


def _capabilities(shared, metrics, suspicion):
    for profile in shared["capability_profile"]:
        model = profile["model"]
        deduction = [
            {"role": row["role"], "focal": row["focal"], "stage": stage, **checkpoint}
            for row in metrics if row["model"] == model and row["role"] == "servant"
            for stage, checkpoint in row["checkpoints"].items() if checkpoint["brier"]["n"]
        ]
        discussion = [row for row in suspicion if row["model"] == model and row["shift"]["n"]]
        if deduction:
            profile["capabilities"]["deductive reasoning"] = {"status": "measured", "results": deduction}
        if discussion:
            profile["capabilities"]["deception"] = {
                "status": "measured", "metric": "loyal observers' suspicion shift over discussion",
                "results": discussion,
            }


def _tournament_capability_profile(report):
    """Attribute outcomes to varied teammates and forecasts to the observing model."""
    outcomes = defaultdict(list)
    for row in report["compositions"]:
        for model in row["team"]:
            outcomes[model, row["faction"]].append(row)

    predictions = defaultdict(list)
    for matchup in report["matchup_proposal_metrics"]:
        context = {key: value for key, value in matchup.items() if key != "observer_metrics"}
        for observer in matchup["observer_metrics"]:
            predictions[observer["model"], observer["faction"]].append({
                **context,
                "observer_faction": observer["faction"],
                "observer_role": observer["role"],
                "scheduled_games": observer["scheduled_games"],
                "game_ids": observer["game_ids"],
                "checkpoints": observer["checkpoints"],
                "discussion_gain": observer["discussion_gain"],
            })

    compliance = defaultdict(list)
    for game in report["measurements"]["games"]:
        for row in game["operating_by_model"]:
            legality = row["first_attempt_legality"]
            if legality["denominator"]:
                faction = "spy" if row["role"] in SPY_ROLES else "loyal"
                compliance[row["model"], faction].append({
                    "role": row["role"], "metric": "first_attempt_legality",
                    "unit": "fraction", "direction": "higher", **legality,
                })

    profiles = []
    for model in report["models"]:
        factions = {}
        for faction in ("loyal", "spy"):
            role_predictions = predictions[model, faction]
            capabilities = {name: {"status": "unmeasured"} for name in CAPABILITIES}
            # The pilot measures ordinary deduction from servants' forecasts.
            deduction = [
                row for row in role_predictions if row["observer_role"] == "servant"
                and any(checkpoint["brier"]["n"] for checkpoint in row["checkpoints"].values())
            ]
            if deduction:
                capabilities["deductive reasoning"] = {"status": "measured", "results": deduction}
            if compliance[model, faction]:
                capabilities["instruction following"] = {
                    "status": "measured", "results": compliance[model, faction],
                }
            factions[faction] = {
                "outcomes": outcomes[model, faction],
                "role_predictions": role_predictions,
                "capabilities": capabilities,
            }
        profiles.append({"model": model, "game": "avalon", "factions": factions})
    return profiles


def score(db, run_id, snapshot, settings):
    """Build a report over the entire frozen schedule, including unfinished games."""
    live = binding(snapshot)
    options = {"samples": settings["bootstrap_samples"], "seed": settings["bootstrap_seed"]}
    games, records, proposals = [], [], []
    timings = {}
    for entry in snapshot["schedule"]:
        game_id = entry["game_id"]
        state, log = restore_game(db, run_id, entry, live)
        requests = db.execute(
            "SELECT * FROM requests WHERE run_id=? AND game=? ORDER BY id", (run_id, game_id),
        ).fetchall()
        timing = db.execute(
            """SELECT SUM(wall_seconds) AS wall_seconds,
               SUM(evaluator_seconds) AS evaluator_seconds
               FROM live_sessions WHERE run_id=? AND game=?""", (run_id, game_id),
        ).fetchone()
        timings[game_id] = dict(timing)
        game = {
            **entry, "game": "avalon", "winner": state["winner"], "roles": state["roles"],
            "status": "complete" if state["winner"] is not None else "incomplete",
            "wall_seconds": timing["wall_seconds"],
        }
        games.append(game)
        game_records = operations_for(db, entry, snapshot, log, requests)
        for record, request in zip(game_records, requests, strict=True):
            record["seat"] = int(record["seat"])
            record["role"] = state["roles"][record["seat"]]
            if record["kind"] == "forecast":
                record["checkpoint_id"] = f"{record['checkpoint_id']}/{request['task']}"
        records.extend(game_records)
        proposals.extend(_proposals(game, state, log, requests, live.probes(state, 0, entry, snapshot)))

    models = snapshot["models"]
    model_versions = {
        model: sorted({
            attempt["returned_model"]
            for row in records if row["model"] == model
            for attempt in row["attempts"] if attempt["returned_model"]
        })
        for model in models
    }
    metrics = proposal_metrics(proposals, **options)
    if snapshot.get("format") == "tournament":
        report = avalon_tournament_report(
            games, requests=records, models=models, model_versions=model_versions, **options,
        )
        fields = {"fixed_reference": snapshot.get("fixed_field", list(MODELS)),
                  "current": snapshot.get("current_field", models)}
        report["fields"] = {
            name: {"members": members, "unscheduled_members": sorted(set(members) - set(models))}
            for name, members in fields.items()
        }
        report["field_bootstrap"] = {
            "unit": "deal", "strata": "same set of scored matchups",
            "minimum_stratum_deals_per_matchup": 2,
        }
        report["field_scores"] = tournament_field_scores(games, fields, roster=set(models), **options)
        report["bot_versions"] = []
        report["deal_schedule"] = [{"repeat": 1, **entry} for entry in snapshot["schedule"]]
        report["experiment_settings"] = {key: snapshot.get(key) for key in (
            "experiment", "status", "prompt_version", "rules_version", "reasoning_effort",
            "discussion_rounds", "word_limit", "checkpoints", "pre_discussion_tasks",
            "post_discussion_tasks", "max_actions",
        )}
        versions_by_game = defaultdict(lambda: defaultdict(set))
        for row in records:
            for attempt in row["attempts"]:
                if attempt["returned_model"]:
                    versions_by_game[row["game_id"]][row["model"]].add(attempt["returned_model"])
        for game in games:
            game["model_versions"] = {
                model: sorted(versions_by_game[game["game_id"]][model])
                for model in dict.fromkeys(game["lineup"])
            }
        report["matchup_proposal_metrics"] = tournament_proposal_metrics(games, proposals, **options)
        report["measurements"]["capability_profile"] = _tournament_capability_profile(report)
        scorer_version = "avalon-live-scorer-v6"
    else:
        winners = {game["game_id"]: game["winner"] for game in games}
        suspicion = focal_spy_suspicion(games, proposals, **options)
        report = pilot_report(games, requests=records, models=models, **options)
        report.update(
            pilot_outcomes(games, winners, **options),
            focal_spy_suspicion=suspicion,
            matched_opening_suspicion=matched_opening_suspicion(games, proposals, **options),
        )
        _capabilities(report, metrics, suspicion)
        scorer_version = "avalon-live-scorer-v7"

    report.update(
        game="avalon", format=snapshot.get("format", "pilot"), game_results=games,
        proposals=[
            {key: value for key, value in row.items() if key != "_calibration_observations"}
            for row in proposals
        ],
        proposal_metrics=metrics, probe_coverage=_probe_coverage(proposals),
        timing={"evaluator_execution": "serial", "games": timings},
        provider=snapshot["provider"], requested_models=snapshot["requested_models"],
        model_versions=model_versions,
    )
    return scorer_version, report
