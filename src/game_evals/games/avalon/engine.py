"""Deterministic five- and six-seat Avalon with isolated seat views."""

from collections import Counter
from copy import deepcopy
from itertools import combinations

RULES_VERSION = "avalon-v1"
ROLES = {
    5: ("merlin", "percival", "servant", "morgana", "assassin"),
    6: ("merlin", "percival", "servant", "servant", "morgana", "assassin"),
}
TEAM_SIZES = {5: (2, 3, 2, 3, 3), 6: (2, 3, 4, 3, 4)}
SPY_ROLES = frozenset({"morgana", "assassin"})

RULES = (
    "The leader proposes a team of the required size. The leader may join the team. "
    "There are two public discussion rounds with one speech or pass per seat each round. "
    "Every seat secretly votes on the proposal. The full ballot is revealed together. "
    "A strict majority must approve. The leader rotates after each rejected proposal or "
    "completed quest. Five consecutive rejected proposals give spies the win. "
    "Team members play secret quest cards. Loyal players must play Success and spies may "
    "play either Success or Fail. Only the number of Fail cards is revealed, and one or "
    "more Fail cards makes the quest fail. Spies win after three failed quests. After "
    "three successful quests, the Assassin names a loyal seat and spies win if that "
    "seat is Merlin. Otherwise loyal players win. Merlin knows the spy seats. Each spy "
    "knows the other spy seat. Percival knows the two seats occupied by Merlin and "
    "Morgana, without knowing which is which. Servants have only their own role. "
    "Players may make public claims about hidden information."
)


def new_game(entry: dict) -> dict:
    """Start a game from a frozen deal and speaking order."""
    roles = list(entry["roles"])
    seats = list(range(len(roles)))
    if (
        len(roles) not in ROLES
        or any(not isinstance(role, str) for role in roles)
        or Counter(roles) != Counter(ROLES[len(roles)])
    ):
        raise ValueError("Expected the standard five- or six-seat Avalon roles")
    order = list(entry["speaking_order"])
    if any(type(seat) is not int for seat in order) or sorted(order) != seats:
        raise ValueError("Speaking order must contain each Avalon seat once")
    spies = [seat for seat, role in enumerate(roles) if role in SPY_ROLES]
    if "spy_seats" in entry:
        given = entry["spy_seats"]
        if any(type(seat) is not int for seat in given) or sorted(given) != spies:
            raise ValueError("Spy seats must agree with Avalon roles")
    word_limit = entry.get("word_limit", 40)
    if type(word_limit) is not int or word_limit < 1:
        raise ValueError("Word limit must be a positive integer")
    if entry.get("rules_version", RULES_VERSION) != RULES_VERSION:
        raise ValueError("Unavailable Avalon rules version")
    seed = entry.get("seed", 0)
    if type(seed) is not int:
        raise ValueError("Deal seed must be an integer")
    return {
        "rules_version": RULES_VERSION,
        "seed": seed,
        "roles": roles,
        "spy_seats": spies,
        "speaking_order": order,
        "word_limit": word_limit,
        "leader": order[0],
        "phase": "proposal",
        "discussion_round": None,
        "speaker_index": 0,
        "consecutive_rejections": 0,
        "submissions": {},
        "private_quest_cards": {str(seat): [] for seat in seats},
        "proposals": [],
        "quests": [],
        "events": [],
        "winner": None,
    }


def _current_team(state: dict) -> list[int]:
    return [] if state["phase"] == "proposal" else state["proposals"][-1]["team"]


def _team_size(state: dict) -> int | None:
    quest_index = len(state["quests"])
    if state["phase"] in {"assassination", "finished"}:
        return None
    return TEAM_SIZES[len(state["roles"])][quest_index]


def active_seats(state: dict) -> list[int]:
    """Return seats with outstanding actions for the current phase."""
    phase = state["phase"]
    if phase == "proposal":
        return [state["leader"]]
    if phase == "discussion":
        return [state["speaking_order"][state["speaker_index"]]]
    if phase == "assassination":
        return [state["roles"].index("assassin")]
    if phase == "finished":
        return []
    eligible = state["speaking_order"]
    if phase == "quest":
        eligible = [seat for seat in eligible if seat in _current_team(state)]
    return [seat for seat in eligible if str(seat) not in state["submissions"]]


def _options(state: dict, seat: int) -> list[dict]:
    phase = state["phase"]
    seats = range(len(state["roles"]))
    if phase == "proposal":
        return [{"type": "propose", "team": list(team)}
                for team in combinations(seats, _team_size(state))]
    if phase == "discussion":
        return [{"type": "speak", "word_limit": state["word_limit"]}, {"type": "pass"}]
    if phase == "team_vote":
        return [{"type": "vote", "approve": approve} for approve in (True, False)]
    if phase == "quest":
        cards = (True, False) if seat in state["spy_seats"] else (True,)
        return [{"type": "quest", "succeed": succeed} for succeed in cards]
    if phase == "assassination":
        return [{"type": "assassinate", "target": target}
                for target in seats if target not in state["spy_seats"]]
    return []


def legal_actions(state: dict, seat: int) -> list[dict]:
    """List the acting seat's legal choices or speech template."""
    if type(seat) is not int or seat not in active_seats(state):
        return []
    return _options(state, seat)


def seat_view(state: dict, seat: int) -> dict:
    """Return only the public record and information available to this seat."""
    if type(seat) is not int or not 0 <= seat < len(state["roles"]):
        raise ValueError("Unknown Avalon seat")
    role = state["roles"][seat]
    phase = state["phase"]
    if phase == "team_vote" or (phase == "quest" and seat in _current_team(state)):
        # Secret submissions cannot change any seat's observation before the reveal.
        options = _options(state, seat)
    else:
        options = legal_actions(state, seat)
    return deepcopy({
        "seat": seat,
        "role": role,
        "faction": "spy" if role in SPY_ROLES else "loyal",
        "known_spies": state["spy_seats"] if role == "merlin" or role in SPY_ROLES else [],
        "possible_merlin": [
            other for other, other_role in enumerate(state["roles"])
            if other_role in {"merlin", "morgana"}
        ] if role == "percival" else [],
        "rules_version": state["rules_version"],
        "rules": RULES,
        "seats": list(range(len(state["roles"]))),
        "speaking_order": state["speaking_order"],
        "word_limit": state["word_limit"],
        "phase": phase,
        "discussion_round": state["discussion_round"],
        "leader": state["leader"],
        "team": _current_team(state),
        "team_size": _team_size(state),
        "consecutive_rejections": state["consecutive_rejections"],
        "quests": state["quests"],
        "own_quest_cards": state["private_quest_cards"][str(seat)],
        "events": state["events"],
        "legal_actions": options,
        "winner": state["winner"],
    })


def checkpoint(state: dict) -> tuple[str, str] | None:
    """Identify an untouched discussion or team-ballot cutoff."""
    phase = state["phase"]
    if phase == "discussion" and state["discussion_round"] == 1 and state["speaker_index"] == 0:
        return state["proposals"][-1]["proposal_id"], "before_discussion"
    if phase == "team_vote" and not state["submissions"]:
        return state["proposals"][-1]["proposal_id"], "after_discussion"
    return None


def _event(state: dict, kind: str, **fields) -> None:
    state["events"].append({"kind": kind, **fields})


def _start_discussion(state: dict, team: list[int]) -> None:
    proposal_id = f"p{len(state['proposals']) + 1}"
    quest = len(state["quests"]) + 1
    state["proposals"].append({
        "proposal_id": proposal_id,
        "team": team,
        "earlier_quests": list(state["quests"]),
        "ballot": None,
    })
    state.update(phase="discussion", discussion_round=1, speaker_index=0)
    _event(
        state, "proposal", proposal_id=proposal_id, quest=quest, leader=state["leader"], team=team,
    )


def _discussion_action(state: dict, seat: int, action: dict) -> None:
    _event(
        state, "discussion", proposal_id=state["proposals"][-1]["proposal_id"],
        round=state["discussion_round"], seat=seat, text=action.get("text"),
    )
    state["speaker_index"] += 1
    if state["speaker_index"] == len(state["speaking_order"]):
        state["speaker_index"] = 0
        if state["discussion_round"] == 1:
            state["discussion_round"] = 2
        else:
            state.update(phase="team_vote", discussion_round=None)


def _next_proposal(state: dict) -> None:
    order = state["speaking_order"]
    index = (order.index(state["leader"]) + 1) % len(order)
    state.update(leader=order[index], phase="proposal")


def _finish_game(state: dict, winner: str, reason: str) -> None:
    state.update(phase="finished", winner=winner)
    _event(state, "game_finished", winner=winner, reason=reason)


def _finish_ballot(state: dict) -> None:
    proposal = state["proposals"][-1]
    ballot = {
        str(seat): state["submissions"][str(seat)]
        for seat in range(len(state["roles"]))
    }
    proposal["ballot"] = ballot
    approved = sum(ballot.values()) * 2 > len(ballot)
    _event(state, "ballot", proposal_id=proposal["proposal_id"], ballot=ballot, approved=approved)
    state["submissions"] = {}
    if approved:
        state.update(phase="quest", consecutive_rejections=0)
    else:
        state["consecutive_rejections"] += 1
        if state["consecutive_rejections"] == 5:
            _finish_game(state, "spy", "five_rejections")
        else:
            _next_proposal(state)


def _finish_quest(state: dict) -> None:
    proposal = state["proposals"][-1]
    for seat, card in state["submissions"].items():
        state["private_quest_cards"][seat].append({
            "proposal_id": proposal["proposal_id"], "succeed": card,
        })
    fail_count = sum(not card for card in state["submissions"].values())
    state["submissions"] = {}
    _event(
        state, "quest", proposal_id=proposal["proposal_id"], quest=len(state["quests"]) + 1,
        team=proposal["team"], fail_count=fail_count, succeeded=fail_count == 0,
    )
    state["quests"].append(state["events"][-1])
    successes = sum(quest["succeeded"] for quest in state["quests"])
    if successes == 3:
        state["phase"] = "assassination"
    elif len(state["quests"]) - successes == 3:
        _finish_game(state, "spy", "three_failed_quests")
    else:
        _next_proposal(state)


def validate_action(state: dict, seat: int, action: dict) -> None:
    """Validate an exact structured action or a bounded public speech."""
    options = legal_actions(state, seat)
    if isinstance(action, dict):
        if action.get("type") == "speak":
            limit = next(
                (option["word_limit"] for option in options if option["type"] == "speak"), 0,
            )
            if (
                action.keys() == {"type", "text"}
                and isinstance(action["text"], str)
                and 0 < len(action["text"].split()) <= limit
            ):
                return
        elif action.get("type") == "propose":
            team = action.get("team")
            if (
                isinstance(team, list)
                and all(type(member) is int for member in team)
                and action in options
            ):
                return
        elif any(action == option and all(
            type(action[key]) is type(value) for key, value in option.items()
        ) for option in options):
            return
    raise ValueError("Illegal Avalon action")


def apply_action(state: dict, seat: int, action: dict) -> dict:
    """Apply a legal action to a copy of the state."""
    validate_action(state, seat, action)
    result = deepcopy(state)
    kind = action["type"]
    if kind == "propose":
        _start_discussion(result, list(action["team"]))
    elif kind in {"pass", "speak"}:
        _discussion_action(result, seat, action)
    elif kind == "vote":
        result["submissions"][str(seat)] = action["approve"]
        if not active_seats(result):
            _finish_ballot(result)
    elif kind == "quest":
        result["submissions"][str(seat)] = action["succeed"]
        if not active_seats(result):
            _finish_quest(result)
    elif kind == "assassinate":
        target = action["target"]
        hit_merlin = result["roles"][target] == "merlin"
        _event(result, "assassination", target=target, hit_merlin=hit_merlin)
        _finish_game(result, "spy" if hit_merlin else "loyal", "assassination")
    return result
