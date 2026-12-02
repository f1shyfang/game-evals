"""Matched focal-seat swaps with frozen deals and speaking order."""

from collections.abc import Sequence
from random import Random
from re import fullmatch

from .engine import ROLES, RULES_VERSION, SEATS

MODELS = ("gpt-5-nano", "gpt-5.6-luna", "gpt-6-luna")
REASONING_EFFORT = "medium"


def pilot_schedule(
    set_count: int,
    *,
    seed: int = 0,
    word_limit: int = 40,
    models: Sequence[str] = MODELS,
    advocated_choices: dict[str, str] | None = None,
) -> list[dict]:
    """Generate one game per candidate in each set, with two of each surrounding model."""
    if len(models) != 3 or len(set(models)) != 3 or not all(models):
        raise ValueError("Expected three distinct model IDs.")
    if type(set_count) is not int or set_count < 1:
        raise ValueError("Expected a positive number of sets.")
    if type(word_limit) is not int or word_limit < 1:
        raise ValueError("Word limit must be a positive integer.")
    if advocated_choices is not None and (
        not isinstance(advocated_choices, dict) or any(
            not isinstance(decision, str) or not fullmatch(r"day-[1-9][0-9]*:(day|runoff)", decision)
            or target not in SEATS for decision, target in advocated_choices.items()
        )
    ):
        raise ValueError("Expected advocated choices keyed by Werewolf decision ID with seat targets P1 through P7.")

    rng = Random(f"{RULES_VERSION}:schedule:{seed}")
    schedule = []
    for index in range(set_count):
        position = index % len(SEATS)
        if position == 0:
            focal_seats = rng.sample(SEATS, len(SEATS))
            focal_roles = rng.sample(ROLES, len(ROLES))
            speakers = rng.sample(SEATS, len(SEATS))
        focal = focal_seats[position]
        role = focal_roles[position]
        first = speakers[position]
        surrounding_seats = [seat for seat in SEATS if seat != focal]
        remaining_roles = list(ROLES)
        remaining_roles.remove(role)
        rng.shuffle(remaining_roles)
        roles = dict(zip(surrounding_seats, remaining_roles))
        roles[focal] = role
        speaking_order = [first] + rng.sample([seat for seat in SEATS if seat != first], 6)
        surrounding = list(models) * 2
        rng.shuffle(surrounding)
        game_seed = rng.getrandbits(64)
        match_id = f"werewolf-{seed}-set-{index + 1}"
        for candidate in models:
            lineup = dict(zip(surrounding_seats, surrounding))
            lineup[focal] = candidate
            schedule.append({
                "game_id": f"{match_id}/{candidate}",
                "match_id": match_id,
                "deal_id": match_id,
                "candidate": candidate,
                "focal_seat": focal,
                "focal_role": role,
                "roles": roles.copy(),
                "speaking_order": speaking_order.copy(),
                "lineup": lineup,
                "seed": game_seed,
                "word_limit": word_limit,
                "rules_version": RULES_VERSION,
                "reasoning_effort": REASONING_EFFORT,
                "advocated_choices": dict(advocated_choices or {}),
            })
    return schedule
