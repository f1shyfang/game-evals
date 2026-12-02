"""Serializable state transitions for seven-seat Werewolf."""

from collections import Counter
from copy import deepcopy
from random import Random

RULES_VERSION = "werewolf-v1"
SEATS = tuple(f"P{i}" for i in range(1, 8))
ROLES = ("wolf", "wolf", "seer", "villager", "villager", "villager", "villager")

RULES = (
    "Wolves know each other and win at parity with the village or when they outnumber it. "
    "The village (seer and villagers) wins by eliminating both wolves. "
    "The seer privately checks a living player before day one and may check one at night. "
    "Each day has two public discussion rounds with a speak or pass option, then a secret "
    "vote by every living player. Self-votes are legal. All votes are published together. "
    "Tied leaders each get one defense, followed by a secret runoff among those leaders. "
    "A second tie sends play to night without a daytime elimination. At night wolves "
    "may talk privately once each, then cast secret votes to eliminate a non-wolf. If "
    "wolf votes differ, the engine chooses uniformly between their votes. The seer "
    "checks before the night elimination is resolved. Eliminations reveal faction only."
)

_BALLOT_PHASES = {"day_vote", "runoff_vote", "wolf_vote"}
_SPEECH_PHASES = {"day_discussion", "runoff_defense", "wolf_discussion"}


def new_game(
    seed: int = 0,
    *,
    roles: dict | None = None,
    speaking_order: list | None = None,
    word_limit: int = 40,
) -> dict:
    """Build a new state from a seed or a frozen schedule's explicit deal and order."""
    if roles is None:
        shuffled = list(ROLES)
        Random(f"{RULES_VERSION}:deal:{seed}").shuffle(shuffled)
        roles = dict(zip(SEATS, shuffled))
    if set(roles) != set(SEATS) or Counter(roles.values()) != Counter(ROLES):
        raise ValueError("Expected two wolves, one seer, and four villagers in seats P1 through P7.")
    order = list(SEATS if speaking_order is None else speaking_order)
    if len(order) != len(SEATS) or set(order) != set(SEATS):
        raise ValueError("Speaking order must contain each of the seven seats once.")
    if type(word_limit) is not int or word_limit < 1:
        raise ValueError("Word limit must be a positive integer.")
    return {
        "rules_version": RULES_VERSION,
        "seed": seed,
        "roles": dict(roles),
        "speaking_order": order,
        "word_limit": word_limit,
        "alive": list(SEATS),
        "day": 1,
        "round": 0,
        "phase": "initial_check",
        "pending": [_seer(roles)],
        "candidates": [],
        "submissions": {},
        "night_target": None,
        "events": [],
        "checkpoints": [],
        "random_outcomes": [],
        "winner": None,
    }


def _seer(roles: dict) -> str:
    return next(seat for seat, role in roles.items() if role == "seer")


def _faction(state: dict, seat: str) -> str:
    return "wolf" if state["roles"][seat] == "wolf" else "village"


def _wolves(state: dict) -> list[str]:
    return [seat for seat in SEATS if _faction(state, seat) == "wolf"]


def _order(state: dict, eligible: list[str]) -> list[str]:
    return [seat for seat in state["speaking_order"] if seat in eligible]


def _decision_id(state: dict) -> str:
    label = "runoff" if state["phase"] in {"runoff_vote", "runoff_defense"} else "day"
    return f"day-{state['day']}:{label}"


def _event(state: dict, kind: str, *, audience: list[str] | None = None, **fields) -> None:
    state["events"].append({"kind": kind, "day": state["day"], **fields, "audience": audience})


def _view_actions(state: dict, seat: str) -> list[dict]:
    phase = state["phase"]
    if phase in _SPEECH_PHASES:
        return [{"type": "speak", "word_limit": state["word_limit"]}, {"type": "pass"}]
    if phase in _BALLOT_PHASES:
        return [{"type": "vote", "target": target} for target in state["candidates"]]
    if phase in {"initial_check", "seer_check"}:
        actions = [
            {"type": "check", "target": target}
            for target in state["alive"]
            if target != seat
        ]
        if phase == "seer_check":
            actions.append({"type": "pass"})
        return actions
    return []


def active_seats(state: dict) -> list[str]:
    """Return seats with outstanding actions. This is engine data."""
    pending = [seat for seat in state["pending"] if seat not in state["submissions"]]
    return pending if state["phase"] in _BALLOT_PHASES else pending[:1]


def legal_actions(state: dict, seat: str) -> list[dict]:
    """List exact actions, with a text-field template for speech."""
    return _view_actions(state, seat) if seat in active_seats(state) else []


def seat_view(state: dict, seat: str) -> dict:
    """Return the isolated, chronologically ordered view for a single seat."""
    if seat not in state["roles"]:
        raise ValueError("Unknown seat.")
    role = state["roles"][seat]
    phase = state["phase"]
    phase = "night" if phase in {"wolf_discussion", "wolf_vote", "seer_check"} else phase
    visible_events = [
        {key: value for key, value in event.items() if key != "audience"}
        for event in state["events"]
        if event["audience"] is None or seat in event["audience"]
    ]
    # A ballot stays unchanged in every voter view until the reveal, including
    # a view requested for a seat that has already submitted.
    actions = (
        _view_actions(state, seat)
        if state["phase"] in _BALLOT_PHASES and seat in state["pending"]
        else legal_actions(state, seat)
    )
    return deepcopy({
        "seat": seat,
        "role": role,
        "faction": _faction(state, seat),
        "objective": "Reach parity with the village." if role == "wolf" else "Eliminate both wolves.",
        "rules": RULES,
        "word_limit": state["word_limit"],
        "known_wolves": _wolves(state) if role == "wolf" else [],
        "alive": state["alive"],
        "day": state["day"],
        "round": state["round"],
        "phase": phase,
        "candidates": state["candidates"] if state["phase"] in {
            "day_discussion", "day_vote", "runoff_defense", "runoff_vote",
        } else [],
        "events": visible_events,
        "legal_actions": actions,
        "winner": state["winner"],
    })


def checkpoints(state: dict) -> list[dict]:
    """Return evaluator records. Each includes the exact seat-visible view at its cutoff."""
    return deepcopy(state["checkpoints"])


def _checkpoint(state: dict, stage: str) -> None:
    decision = (
        f"day-{state['day']}:reveal:{state['events'][-1]['cause']}"
        if stage == "after_reveal" else _decision_id(state)
    )
    for seat in state["alive"]:
        view = seat_view(state, seat)
        # A probe sees discussion history and options, without a seat action to submit.
        view.pop("legal_actions")
        tasks = []
        if state["roles"][seat] != "wolf":
            tasks.append("belief")
        if stage == "before_discussion":
            tasks.append("intention")
        for task in tasks:
            state["checkpoints"].append({
                "id": f"{decision}:{stage}:{seat}:{task}",
                "decision_id": decision,
                "event_cutoff": len(state["events"]),
                "seat": seat,
                "stage": stage,
                "task": task,
                "view": view,
                "targets": (
                    [target for target in state["alive"] if target != seat]
                    if task == "belief" else list(state["candidates"])
                ),
            })


def _phase(state: dict, phase: str, eligible: list[str]) -> None:
    state.update(phase=phase, pending=_order(state, eligible), submissions={})


def _living_wolves(state: dict) -> list[str]:
    return [wolf for wolf in _wolves(state) if wolf in state["alive"]]


def _start_day(state: dict) -> None:
    state.update(round=1, candidates=list(state["alive"]))
    _phase(state, "day_discussion", state["alive"])
    _event(state, "day_started")
    _checkpoint(state, "before_discussion")


def _start_night(state: dict) -> None:
    state.update(round=0, candidates=[])
    _phase(state, "wolf_discussion", _living_wolves(state))
    _event(state, "night_started")


def _check(state: dict, seat: str, target: str) -> None:
    _event(state, "alignment_check", audience=[seat], target=target, faction=_faction(state, target))


def _eliminate(state: dict, target: str, cause: str) -> None:
    state["alive"].remove(target)
    _event(state, "elimination", target=target, faction=_faction(state, target), cause=cause)
    # Remove action options and hide the underlying night subphase in the reveal view.
    state.update(round=0, candidates=[])
    _phase(state, "reveal", [])
    wolves = sum(_faction(state, seat) == "wolf" for seat in state["alive"])
    if wolves == 0:
        state["winner"] = "village"
    elif 2 * wolves >= len(state["alive"]):
        state["winner"] = "wolf"
    _checkpoint(state, "after_reveal")
    if state["winner"]:
        _phase(state, "finished", [])
        _event(state, "game_finished", winner=state["winner"])


def _finish_night(state: dict) -> None:
    _eliminate(state, state["night_target"], "night")
    state["night_target"] = None
    if not state["winner"]:
        state["day"] += 1
        _start_day(state)


def _advance_speech(state: dict) -> None:
    phase = state["phase"]
    if phase == "day_discussion" and state["round"] == 1:
        state.update(round=2, pending=_order(state, state["alive"]))
    elif phase == "wolf_discussion":
        state["candidates"] = [seat for seat in state["alive"] if _faction(state, seat) == "village"]
        _phase(state, "wolf_vote", _living_wolves(state))
    else:
        ballot_phase = "day_vote" if phase == "day_discussion" else "runoff_vote"
        _phase(state, ballot_phase, state["alive"])
        _checkpoint(state, "after_discussion")


def _advance_ballot(state: dict) -> None:
    phase = state["phase"]
    ballot = {seat: state["submissions"][seat] for seat in state["pending"]}
    counts = Counter(ballot.values())
    high_count = max(counts.values())
    leaders = [seat for seat in state["candidates"] if counts[seat] == high_count]
    if phase == "wolf_vote":
        audience = _living_wolves(state)
        target = leaders[0]
        if len(leaders) > 1:
            seed = f"{RULES_VERSION}:night-tie:{state['seed']}:{state['day']}"
            target = Random(seed).choice(leaders)
            state["random_outcomes"].append({
                "kind": "night_tie_break", "day": state["day"], "seed": seed, "target": target,
            })
        _event(state, "wolf_ballot", audience=audience, votes=ballot, target=target)
        state.update(night_target=target, candidates=[])
        seer = _seer(state["roles"])
        if seer in state["alive"]:
            _phase(state, "seer_check", [seer])
        else:
            _finish_night(state)
        return

    _event(
        state, "ballot", decision_id=_decision_id(state), votes=ballot,
        candidates=list(state["candidates"]), leaders=leaders,
    )
    if len(leaders) == 1:
        _eliminate(state, leaders[0], "day")
        if not state["winner"]:
            _start_night(state)
    elif phase == "day_vote":
        state.update(round=1, candidates=leaders)
        _phase(state, "runoff_defense", leaders)
        _checkpoint(state, "before_discussion")
    else:
        _event(state, "no_elimination", cause="runoff_tie")
        _start_night(state)


def validate_action(state: dict, seat: str, action: dict) -> None:
    """Raise a seat-safe error when the action is unavailable or malformed."""
    options = legal_actions(state, seat)
    if not isinstance(action, dict):
        raise ValueError("Action must be an object.")
    if action.get("type") == "speak":
        text = action.get("text")
        if {"type": "speak", "word_limit": state["word_limit"]} in options and (
            set(action) == {"type", "text"}
            and isinstance(text, str)
            and 0 < len(text.split()) <= state["word_limit"]
        ):
            return
        raise ValueError(f"Speech must contain 1 to {state['word_limit']} words on your speaking turn.")
    if action not in options:
        raise ValueError("Choose one of your available actions.")


def apply_action(state: dict, seat: str, action: dict) -> dict:
    """Return the next state without mutating the previous state."""
    validate_action(state, seat, action)
    state = deepcopy(state)
    phase = state["phase"]
    if phase in _SPEECH_PHASES:
        audience = _living_wolves(state) if phase == "wolf_discussion" else None
        kind = "wolf_speech" if phase == "wolf_discussion" else "speech"
        _event(
            state, kind, audience=audience, seat=seat, text=action.get("text"),
            round=state["round"], phase=phase,
        )
        state["pending"].remove(seat)
        if not state["pending"]:
            _advance_speech(state)
    elif phase in _BALLOT_PHASES:
        state["submissions"][seat] = action["target"]
        if len(state["submissions"]) == len(state["pending"]):
            _advance_ballot(state)
    else:
        if action["type"] == "check":
            _check(state, seat, action["target"])
        if phase == "initial_check":
            _start_day(state)
        else:
            _finish_night(state)
    return state
