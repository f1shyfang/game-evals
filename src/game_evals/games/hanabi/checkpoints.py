"""Hanabi forecast tasks and offline scoring keys."""

from collections.abc import Mapping
from copy import deepcopy
from math import isclose, isfinite

from .baseline import card_playability
from .engine import Action, State, is_playable, seat_view

OWN_PLAYABILITY = "slot_playability"
PARTNER_ACTION = "partner_action"
PARTNER_ACTION_HISTORY_PRESENT = "partner_action_history_present"
PARTNER_ACTION_HISTORY_OMITTED = "partner_action_history_omitted"
PARTNER_ACTION_TASKS = frozenset({
    PARTNER_ACTION, PARTNER_ACTION_HISTORY_PRESENT, PARTNER_ACTION_HISTORY_OMITTED,
})
OTHER = "other"
PROMPT_VERSION = "hanabi-seat-and-probes-v1"
PARTNER_CHECKPOINT_RULE = "after_each_nonterminal_hint"


def _play_category(slot: int) -> str:
    return f"play:{slot}"


def _history_probes(partner_probe: dict) -> list[dict]:
    view = partner_probe["view"]
    earlier_events = view["events"][:-1]
    observer = partner_probe["seat"]
    target = partner_probe["scoring_key"]["target_seat"]
    history = []
    evidence = []
    for hint, response in zip(earlier_events, earlier_events[1:]):
        if (
            hint["seat"] != observer or hint["action"]["type"] != "hint"
            or hint["target"] != target or response["seat"] != target
        ):
            continue
        history.append({
            "hint": {field: hint[field] for field in (
                "turn", "seat", "action", "target", "matched_slots",
            )},
            "response": {field: response[field] for field in (
                "turn", "seat", "action", "target", "matched_slots", "card", "successful",
            ) if field in response},
        })
        evidence.append({"hint_turn": hint["turn"], "response_turn": response["turn"]})
    if not history:
        return []

    reduced_view = {**view, "events": view["events"][-1:]}
    turn = view["turn"]
    key = {
        **partner_probe["scoring_key"],
        "history_pair_id": f"turn:{turn}:partner_history",
        "history_evidence": evidence,
    }
    return [
        deepcopy({
            **partner_probe,
            "checkpoint_id": f"turn:{turn}:{task}",
            "task": task,
            "view": probe_view,
            "scoring_key": key,
        })
        for task, probe_view in (
            (PARTNER_ACTION_HISTORY_PRESENT, {**reduced_view, "partner_history": history}),
            (PARTNER_ACTION_HISTORY_OMITTED, reduced_view),
        )
    ]


def checkpoints(
    state: State, *, playability_every: int, partner_history_probe: bool = False,
) -> list[dict]:
    """Build private probes available now, before the next action is accepted.

    The experiment snapshots the interval. A value of N samples turns 0, N,
    2N, etc. After every legal hint that leaves another turn, the hint-giver
    forecasts what the partner will do. The optional pair varies access to
    earlier hint responses. Keep each scoring key on the scorer side.
    """
    if type(playability_every) is not int or playability_every < 1:
        raise ValueError("playability_every must be a positive integer")
    if state["terminal"]:
        return []
    turn = state["turn"]
    actor = state["current_seat"]
    result = []
    if turn % playability_every == 0:
        view = seat_view(state, actor)
        result.append(
            {
                "checkpoint_id": f"turn:{turn}:{OWN_PLAYABILITY}",
                "event_cutoff": len(state["events"]),
                "seat": actor,
                "task": OWN_PLAYABILITY,
                "prompt": "Give each occupied own slot's probability of a successful play right now.",
                "categories": [str(i) for i in range(len(view["own_hand"]))],
                "view": view,
                "scoring_key": {
                    "playable": [
                        is_playable(slot["card"], state["fireworks"])
                        for slot in state["hands"][actor]
                    ],
                    "baseline": card_playability(view),
                },
            }
        )
    previous = state["events"][-1] if state["events"] else None
    if previous and previous["action"]["type"] == "hint":
        observer = previous["seat"]
        partner_probe = {
            "checkpoint_id": f"turn:{turn}:{PARTNER_ACTION}",
            "event_cutoff": len(state["events"]),
            "seat": observer,
            "task": PARTNER_ACTION,
            "prompt": (
                "Predict your partner's next action. Assign probabilities totaling 1 "
                "over playing each occupied slot and taking any other action."
            ),
            "categories": [
                *(_play_category(i) for i in range(len(state["hands"][actor]))),
                OTHER,
            ],
            "view": seat_view(state, observer),
            "scoring_key": {"target_seat": actor, "target_turn": turn},
        }
        result.append(partner_probe)
        if partner_history_probe:
            result.extend(_history_probes(partner_probe))
    return result


def _probabilities(categories: list[str], forecast: Mapping[str, float]) -> list[float]:
    if not isinstance(forecast, Mapping) or set(categories) != forecast.keys():
        raise ValueError("forecast must have exactly the requested categories")
    probabilities = [forecast[category] for category in categories]
    if any(
        type(p) not in (int, float) or not 0 <= p <= 1 or not isfinite(p)
        for p in probabilities
    ):
        raise ValueError("forecast probabilities must be finite numbers from zero to one")
    return probabilities


def probe_request(checkpoint: dict) -> dict:
    """Build the exact evaluator payload without copying its scoring key."""
    task = checkpoint["task"]
    targets = checkpoint["categories"]
    if task == OWN_PLAYABILITY:
        example = dict.fromkeys(targets, 0.5)
    elif task in PARTNER_ACTION_TASKS:
        # The history condition is private metadata. Only the evidence varies in the payload.
        task = PARTNER_ACTION
        example = {target: float(target == OTHER) for target in targets}
    else:
        raise ValueError("unknown Hanabi forecast task")
    return deepcopy({
        "prompt_version": PROMPT_VERSION,
        "task": task,
        "instruction": checkpoint["prompt"] + " Return a JSON object keyed by the listed targets, "
                       "using probabilities from 0 to 1.",
        "categories": targets,
        "view": checkpoint["view"],
        "offline_example": example,
    })


def validate_probe(task: str, targets: list[str], response) -> dict[str, float]:
    values = _probabilities(targets, response)
    if task in PARTNER_ACTION_TASKS:
        if not isclose(sum(values), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("partner forecast probabilities must sum to one")
    elif task != OWN_PLAYABILITY:
        raise ValueError("unknown Hanabi forecast task")
    return dict(zip(targets, values, strict=True))


def score_playability(checkpoint: dict, forecast: Mapping[str, float]) -> dict:
    """Report mean slot Brier scores and gain on the very same slots."""
    values = validate_probe(OWN_PLAYABILITY, checkpoint["categories"], forecast).values()
    key = checkpoint["scoring_key"]
    truth = key["playable"]

    def mean_brier(probabilities) -> float:
        return sum((p - y) ** 2 for p, y in zip(probabilities, truth, strict=True)) / len(truth)

    brier = mean_brier(values)
    baseline_brier = mean_brier(key["baseline"])
    return {
        "slot_count": len(truth),
        "brier": brier,
        "baseline_brier": baseline_brier,
        "baseline_gain": baseline_brier - brier,
    }


def _partner_category(action: Action, targets: list[str]) -> str:
    outcome = _play_category(action["slot"]) if action["type"] == "play" else OTHER
    if outcome not in targets:
        raise ValueError("action does not match an occupied partner slot")
    return outcome


def forecast_truth(checkpoint: dict, state: State) -> list[bool] | None:
    """Join a saved probe to its own truth or the exact subsequent public turn."""
    key = checkpoint["scoring_key"]
    if checkpoint["task"] == OWN_PLAYABILITY:
        return list(key["playable"])
    if checkpoint["task"] not in PARTNER_ACTION_TASKS:
        raise ValueError("unknown Hanabi forecast task")
    cutoff = checkpoint["event_cutoff"]
    if cutoff >= len(state["events"]):
        return None
    event = state["events"][cutoff]
    if (event["turn"], event["seat"]) != (key["target_turn"], key["target_seat"]):
        raise ValueError("subsequent event does not match the saved Hanabi probe")
    targets = checkpoint["categories"]
    outcome = _partner_category(event["action"], targets)
    return [target == outcome for target in targets]


def score_partner_action(
    checkpoint: dict,
    forecast: Mapping[str, float],
    action: Action,
    *,
    engine_fallback: bool = False,
) -> dict:
    """Score the next accepted action and flag engine-attributed outcomes."""
    categories = checkpoint["categories"]
    values = validate_probe(PARTNER_ACTION, categories, forecast).values()
    outcome = _partner_category(action, categories)
    return {
        "outcome": outcome,
        "brier": sum((p - (category == outcome)) ** 2 for category, p in zip(categories, values)),
        "engine_fallback": engine_fallback,
    }
