"""Matched schedules for externally supplied Avalon deal manifests."""

from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import combinations, product
from typing import Any

MODELS = ("gpt-5-nano", "gpt-5.6-luna", "gpt-6-luna")
REASONING_EFFORT = "medium"


def _deals(
    manifests: Iterable[dict[str, Any]], seat_count: int
) -> Iterable[tuple[str, dict[str, Any]]]:
    seen = set()
    for manifest in manifests:
        deal_id = manifest["deal_id"]
        if not isinstance(deal_id, str) or not deal_id or deal_id in seen:
            raise ValueError("Expected a unique nonempty deal ID")
        roles = manifest["roles"]
        if len(roles) != seat_count or any(not isinstance(role, str) or not role for role in roles):
            raise ValueError(f"Expected {seat_count} named roles for {deal_id}")
        spies = manifest["spy_seats"]
        if len(spies) != 2 or len(set(spies)) != 2 or any(
            type(seat) is not int or not 0 <= seat < seat_count for seat in spies
        ):
            raise ValueError(f"Expected two spy seats for {deal_id}")
        if sorted(manifest["speaking_order"]) != list(range(seat_count)):
            raise ValueError(f"Expected a permutation of seats for {deal_id}")
        seen.add(deal_id)
        yield deal_id, manifest


def _models(models: Sequence[str]) -> tuple[str, str, str]:
    if len(models) != 3 or len(set(models)) != 3 or not all(models):
        raise ValueError("Expected three distinct model IDs")
    first, second, third = models
    return first, second, third


def _entry(
    deal_id: str, deal: dict[str, Any], match_id: str, variant: str, lineup: list[str]
) -> dict[str, Any]:
    return {
        **{field: deal[field] for field in ("rules_version", "settings_id") if field in deal},
        "game": "avalon",
        "spy_seats": sorted(deal["spy_seats"]),
        "game_id": f"{match_id}/{variant}",
        "deal_id": deal_id,
        "match_id": match_id,
        "roles": list(deal["roles"]),
        "speaking_order": list(deal["speaking_order"]),
        "lineup": lineup,
        "reasoning_effort": REASONING_EFFORT,
    }


def pilot_schedule(
    manifests: Iterable[dict[str, Any]], models: Sequence[str] = MODELS
) -> list[dict[str, Any]]:
    """Swap each of the three candidates into each focal seat on each input deal.

    Seat numbers and speaking order come from the input deals and stay fixed
    within a match. Supply varied deal manifests to rotate the physical seats
    occupied by each private role and the opening speaker.
    """
    models = _models(models)
    games = []
    role_offsets = {}
    for index, (deal_id, deal) in enumerate(_deals(manifests, 6)):
        occurrences = Counter()
        for focal, role in enumerate(deal["roles"]):
            match_id = f"{deal_id}/focal-{focal}"
            role_offset = role_offsets.setdefault(role, len(role_offsets))
            singleton = models[(index + role_offset + occurrences[role]) % len(models)]
            occurrences[role] += 1
            others = [model for model in models if model != singleton]
            surrounding = [singleton, others[0], others[0], others[1], others[1]]
            offset = (index + focal) % len(surrounding)
            surrounding = surrounding[offset:] + surrounding[:offset]
            for candidate in models:
                lineup = surrounding.copy()
                lineup.insert(focal, candidate)
                games.append({
                    **_entry(deal_id, deal, match_id, candidate, lineup),
                    "candidate": candidate,
                    "focal_seat": focal,
                    "focal_role": role,
                    "faction": "spy" if focal in deal["spy_seats"] else "loyal",
                })
    return games


def tournament_schedule(
    manifests: Iterable[dict[str, Any]], models: Sequence[str] = MODELS
) -> list[dict[str, Any]]:
    """Schedule both factions separately and balance every mixed team's seats."""
    models = _models(models)
    games = []
    for index, (deal_id, deal) in enumerate(_deals(manifests, 5)):
        spies = tuple(sorted(deal["spy_seats"]))
        loyal = tuple(seat for seat in range(5) if seat not in spies)
        for faction, seats, opposing_seats in (("loyal", loyal, spies), ("spy", spies, loyal)):
            offsets = list(product(range(len(models)), repeat=len(opposing_seats) - 1))
            for pair_idx, pair in enumerate(combinations(models, 2)):
                cycle, start = divmod(index + pair_idx, len(models))
                seat_offsets = (0, *offsets[cycle % len(offsets)])
                opposition = tuple(models[(start + offset) % len(models)] for offset in seat_offsets)
                match_id = f"{deal_id}/{faction}/pair-{pair_idx}"
                for letters in product("AB", repeat=len(seats)):
                    lineup = [""] * 5
                    for seat, model in zip(opposing_seats, opposition):
                        lineup[seat] = model
                    for seat, letter in zip(seats, letters):
                        lineup[seat] = pair[int(letter == "B")]
                    games.append({
                        **_entry(deal_id, deal, match_id, "".join(letters), lineup),
                        "faction": faction,
                        "model_pair": list(pair),
                        "opposition": list(opposition),
                        "opposing_roles": [deal["roles"][seat] for seat in opposing_seats],
                        "compared_seats": list(seats),
                        "composition": "".join(sorted(letters)),
                    })
    return games
