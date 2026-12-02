"""Serializable, deterministic two-player Hanabi transitions."""

from collections import Counter
from copy import deepcopy
from random import Random
from typing import Any

RULES_VERSION = "hanabi-two-player-v1"
COLORS = ("white", "red", "blue", "yellow", "green")
RANKS = (1, 2, 3, 4, 5)
COPIES = dict(zip(RANKS, (3, 2, 2, 2, 1)))
MAX_HINTS = 8
MAX_FUSES = 3
SEATS = (0, 1)
HAND_SIZE = 5
MAX_SCORE = len(COLORS) * max(RANKS)

RULES = (
    "Build one firework per color from 1 through 5 in order. You see your partner's "
    "cards and the clues on both hands. Your own cards are hidden. Use the current "
    "zero-based slot numbers. After removing a card, later cards shift left and a "
    "draw is appended on the right. Take exactly one listed action each turn. A "
    "hint spends a token and identifies all partner slots of one color or rank. "
    "Use only hints to communicate. A discard regains a hint token and is legal "
    "with fewer than eight tokens. A successful 5 also regains a token up to eight. "
    "A failed play discards the card and costs a fuse. Losing all three fuses ends "
    "the game with zero team points. Building all five fireworks ends the game "
    "with 25 points. After the last draw, both seats take one more turn and the "
    "team scores the sum of its firework heights."
)

State = dict[str, Any]
Action = dict[str, Any]
SeatView = dict[str, Any]
Card = tuple[str, int]


def _validate_seat(seat: int) -> None:
    if type(seat) is not int or seat not in SEATS:
        raise ValueError("Hanabi seats are 0 and 1")


def _card(color: str, rank: int) -> dict:
    return {"color": color, "rank": rank}


def _deck() -> list[dict]:
    return [_card(color, rank) for color in COLORS for rank in RANKS for _ in range(COPIES[rank])]


def _new_slot(card: dict) -> dict:
    return {"card": card, "colors": list(COLORS), "ranks": list(RANKS)}


def make_deal(seed: int, starting_seat: int = 0) -> dict:
    """Return the private initial deck in draw order for the run snapshot."""
    _validate_seat(starting_seat)
    if type(seed) is not int:
        raise ValueError("deal seed must be an integer")
    deck = _deck()
    Random(f"{RULES_VERSION}:deal:{seed}").shuffle(deck)
    return {"seed": seed, "starting_seat": starting_seat, "deck": deck}


def new_game(
    seed: int | None = None,
    *,
    starting_seat: int = 0,
    deal: dict | None = None,
) -> State:
    """Start from an explicit frozen deal or generate one from a seed."""
    if deal is None:
        if seed is None:
            raise ValueError("a deal or seed is required")
        deal = make_deal(seed, starting_seat)
    elif seed is not None:
        raise ValueError("supply either a deal or a seed")

    starting_seat = deal["starting_seat"]
    _validate_seat(starting_seat)
    deck = deepcopy(deal["deck"])
    expected = Counter((card["color"], card["rank"]) for card in _deck())
    if any(
        not isinstance(card, dict)
        or card.keys() != {"color", "rank"}
        or not isinstance(card["color"], str)
        or type(card["rank"]) is not int
        for card in deck
    ) or Counter((card["color"], card["rank"]) for card in deck) != expected:
        raise ValueError("initial deck must contain exactly the standard card multiplicities")
    hands: list[list[dict]] = [[], []]
    for i, card in enumerate(deck[: 2 * HAND_SIZE]):
        hands[(starting_seat + i) % 2].append(_new_slot(card))
    return {
        "rules_version": RULES_VERSION,
        "current_seat": starting_seat,
        "hands": hands,
        "deck": deck[2 * HAND_SIZE :],
        "fireworks": dict.fromkeys(COLORS, 0),
        "discard_pile": [],
        "hint_tokens": MAX_HINTS,
        "fuses": MAX_FUSES,
        "final_turns": None,
        "turn": 0,
        "events": [],
        "terminal": False,
        "end_reason": None,
        "team_score": None,
    }


def legal_actions(state: State, seat: int | None = None) -> list[Action]:
    """Enumerate in canonical order using only the acting seat's evidence."""
    if seat is not None:
        _validate_seat(seat)
    actor = state["current_seat"]
    if state["terminal"] or (seat is not None and seat != actor):
        return []
    slots = range(len(state["hands"][actor]))
    actions = [{"type": "play", "slot": slot} for slot in slots]
    if state["hint_tokens"] < MAX_HINTS:
        actions.extend({"type": "discard", "slot": slot} for slot in slots)
    if state["hint_tokens"] > 0:
        partner_cards = [slot["card"] for slot in state["hands"][1 - actor]]
        for field, values in (("color", COLORS), ("rank", RANKS)):
            present = {card[field] for card in partner_cards}
            actions.extend(
                {"type": "hint", "field": field, "value": value}
                for value in values
                if value in present
            )
    return actions


def seat_view(state: State, seat: int) -> SeatView:
    """Return an independent snapshot containing only the seat's observation."""
    _validate_seat(seat)
    own = [
        {"colors": slot["colors"], "ranks": slot["ranks"]} for slot in state["hands"][seat]
    ]
    return deepcopy(
        {
            "rules_version": state["rules_version"],
            "rules": RULES,
            "seat": seat,
            "current_seat": state["current_seat"],
            "own_hand": own,
            "partner_hand": state["hands"][1 - seat],
            "deck_size": len(state["deck"]),
            "fireworks": state["fireworks"],
            "discard_pile": state["discard_pile"],
            "hint_tokens": state["hint_tokens"],
            "fuses": state["fuses"],
            "turn": state["turn"],
            "events": state["events"],
            "final_turns": state["final_turns"],
            "terminal": state["terminal"],
            "team_score": state["team_score"],
            "legal_actions": legal_actions(state, seat),
        }
    )


def is_playable(card: dict, fireworks: dict[str, int]) -> bool:
    return card["rank"] == fireworks[card["color"]] + 1


def _apply_hint(state: State, actor: int, action: Action, event: dict) -> None:
    field, value = action["field"], action["value"]
    options = {"color": "colors", "rank": "ranks"}[field]
    target = 1 - actor
    matches = []
    for i, slot in enumerate(state["hands"][target]):
        if slot["card"][field] == value:
            slot[options] = [value]
            matches.append(i)
        else:
            slot[options] = [candidate for candidate in slot[options] if candidate != value]
    state["hint_tokens"] -= 1
    event.update(target=target, matched_slots=matches)


def _reveal(state: State, actor: int, action: Action, event: dict) -> None:
    card = state["hands"][actor].pop(action["slot"])["card"]
    event["card"] = card
    if action["type"] == "discard":
        state["discard_pile"].append(card)
        state["hint_tokens"] += 1
    elif is_playable(card, state["fireworks"]):
        event["successful"] = True
        state["fireworks"][card["color"]] += 1
        if card["rank"] == 5:
            state["hint_tokens"] = min(MAX_HINTS, state["hint_tokens"] + 1)
    else:
        event["successful"] = False
        state["discard_pile"].append(card)
        state["fuses"] -= 1


def validate_action(state: State, seat: int, action: Action) -> None:
    """Reject actions containing anything outside the listed structured options."""
    _validate_seat(seat)
    if not isinstance(action, dict) or not any(
        action == legal
        and all(type(action[key]) is type(value) for key, value in legal.items())
        for legal in legal_actions(state, seat)
    ):
        raise ValueError("illegal Hanabi action")


def apply_action(state: State, seat: int, action: Action) -> State:
    """Return the next state after one legal action, preserving the input."""
    validate_action(state, seat, action)
    actor = state["current_seat"]
    result = deepcopy(state)
    event = {"turn": state["turn"], "seat": actor, "action": deepcopy(action)}
    if action["type"] == "hint":
        _apply_hint(result, actor, action, event)
    else:
        _reveal(result, actor, action, event)

    score = sum(result["fireworks"].values())
    if result["fuses"] == 0:
        result["end_reason"] = "fuse_out"
    elif score == MAX_SCORE:
        result["end_reason"] = "perfect"
    else:
        if state["final_turns"] is not None:
            result["final_turns"] -= 1
        if action["type"] != "hint":
            event["drew"] = bool(result["deck"])
            if event["drew"]:
                result["hands"][actor].append(_new_slot(result["deck"].pop(0)))
                if not result["deck"]:
                    result["final_turns"] = 2
        if result["final_turns"] == 0:
            result["end_reason"] = "deck_exhausted"

    result["terminal"] = result["end_reason"] is not None
    if result["terminal"]:
        result["team_score"] = score if result["fuses"] else 0
    result["turn"] += 1
    result["current_seat"] = 1 - actor
    result["events"].append(event)
    return result
