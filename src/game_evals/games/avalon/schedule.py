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
    manifests: Iterable[dict[str, Any]], models: Sequence[str] = MODELS, *,
    fixed_field: Sequence[str] = MODELS, current_field: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Schedule both factions separately and balance every mixed team's seats."""
    if len(models) < 2 or len(set(models)) != len(models) or not all(models):
        raise ValueError("Expected at least two distinct model IDs")
    reference = tuple(fixed_field)
    roster = set(models)
    current = tuple(models if current_field is None else current_field)
    fields = {"fixed_reference": reference,
              "current": reference if set(current) == set(reference) else current}
    reference_pairs = list(combinations(reference, 2))
    reference_models = set(reference)
    available_reference = [model for model in reference if model in roster]
    ordered_models = tuple(dict.fromkeys((*available_reference, *models)))
    extra_pairs = [pair for pair in combinations(ordered_models, 2) if not set(pair) <= reference_models]
    pairs = [(index, pair) for index, pair in enumerate((*reference_pairs, *extra_pairs))
             if set(pair) <= roster]
    games = []
    for index, (deal_id, deal) in enumerate(_deals(manifests, 5)):
        spies = tuple(sorted(deal["spy_seats"]))
        loyal = tuple(seat for seat in range(5) if seat not in spies)
        for faction, seats, opposing_seats in (("loyal", loyal, spies), ("spy", spies, loyal)):
            for pair_idx, pair in pairs:
                oppositions = {}
                for field_name, field in fields.items():
                    if set(pair).intersection(field):
                        opposition = _opposition(index, pair, field, len(opposing_seats))
                        if set(opposition) <= roster:
                            oppositions.setdefault(opposition, []).append(field_name)
                for rotation, (opposition, field_names) in enumerate(oppositions.items()):
                    match_id = f"{deal_id}/{faction}/pair-{pair_idx}"
                    if rotation:
                        match_id += f"/opposition-{rotation}"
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
                            "scheduled_fields": field_names,
                        })
    return games


def _opposition(index, pair, field, seat_count):
    pair_indices = sorted(field.index(model) for model in pair if model in field)
    if len(pair_indices) == 2:
        offset = list(combinations(range(len(field)), 2)).index(tuple(pair_indices))
    else:
        # Every entrant faces the same rotation against a given reference teammate.
        offset = pair_indices[0]
    cycle, start = divmod(index + offset, len(field))
    offsets = list(product(range(len(field)), repeat=seat_count - 1))
    return tuple(field[(start + shift) % len(field)] for shift in (0, *offsets[cycle % len(offsets)]))


def tournament_fields(config):
    """Keep the benchmark reference membership even if a run lacks some members."""
    roster = config["models"]
    fixed = config.get("fixed_field", MODELS)
    if not isinstance(fixed, (list, tuple)) or tuple(fixed) != MODELS:
        raise ValueError("Avalon fixed_field must match the benchmark reference models")
    current = config.get("current_field", roster)
    if not isinstance(current, list) or not current or any(
        not isinstance(model, str) or model not in roster for model in current
    ) or len(set(current)) != len(current):
        raise ValueError("Avalon current_field must list distinct tournament models")
    return {"fixed_field": list(MODELS), "current_field": current}
