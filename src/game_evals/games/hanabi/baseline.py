"""Exact own-hand playability given the visible cards and literal clues."""

from collections import Counter
from collections.abc import Mapping, Sequence
from functools import lru_cache

from .engine import COLORS, COPIES, RANKS, Card, SeatView


def slot_domain(slot: dict) -> set[Card]:
    return {(color, rank) for color in slot["colors"] for rank in slot["ranks"]}


def weighted_playability(
    remaining: Mapping[Card, int],
    domains: Sequence[set[Card]],
    playable: set[Card],
) -> list[float]:
    """Marginalize over ordered assignments of physical copies to occupied slots."""
    if any(count < 0 for count in remaining.values()):
        raise ValueError("visible cards exceed deck multiplicities")

    # Copies with identical eligibility and playability are interchangeable in
    # this calculation, even when they have different colors or ranks.
    groups: Counter[tuple[int, bool]] = Counter()
    for card, count in remaining.items():
        mask = sum(1 << slot for slot, domain in enumerate(domains) if card in domain)
        if count and mask:
            groups[mask, card in playable] += count
    group_keys = list(groups)
    eligible = [
        [i for i, (mask, _) in enumerate(group_keys) if mask & (1 << slot)]
        for slot in range(len(domains))
    ]
    order = sorted(range(len(domains)), key=lambda slot: len(eligible[slot]))

    @lru_cache(maxsize=None)
    def count_hands(depth: int, counts: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
        if depth == len(order):
            return 1, ()
        total = 0
        numerators = [0] * (len(order) - depth)
        for group in eligible[order[depth]]:
            copies = counts[group]
            if not copies:
                continue
            next_counts = counts[:group] + (copies - 1,) + counts[group + 1 :]
            branches, later = count_hands(depth + 1, next_counts)
            weight = copies * branches
            total += weight
            if group_keys[group][1]:
                numerators[0] += weight
            for i, numerator in enumerate(later, start=1):
                numerators[i] += copies * numerator
        return total, tuple(numerators)

    total, numerators = count_hands(0, tuple(groups.values()))
    if not total:
        raise ValueError("no feasible hand satisfies the hints and remaining copies")
    probabilities = [0.0] * len(domains)
    for slot, numerator in zip(order, numerators):
        probabilities[slot] = numerator / total
    return probabilities


def card_playability(view: SeatView) -> list[float]:
    """Return exact baseline probabilities in the observed own-slot order."""
    remaining = Counter({(color, rank): COPIES[rank] for color in COLORS for rank in RANKS})
    fireworks = view["fireworks"]
    visible = [slot["card"] for slot in view["partner_hand"]] + view["discard_pile"]
    for card in visible:
        remaining[card["color"], card["rank"]] -= 1
    for color, height in fireworks.items():
        for rank in range(1, height + 1):
            remaining[color, rank] -= 1
    playable = {(color, height + 1) for color, height in fireworks.items() if height < 5}
    return weighted_playability(remaining, [slot_domain(slot) for slot in view["own_hand"]], playable)
