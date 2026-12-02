"""Matched pilot and controlled-bot schedules on shared, frozen deals."""

from collections.abc import Sequence
from copy import deepcopy
from itertools import product
from urllib.parse import quote

from .bot import BOT_VERSION
from .checkpoints import PARTNER_CHECKPOINT_RULE, PROMPT_VERSION
from .engine import MAX_HINTS, RULES_VERSION, SEATS, make_deal

MODELS = ("gpt-5-nano", "gpt-5.6-luna", "gpt-6-luna")
REASONING_EFFORT = "medium"


def _schedule(
    deal_seeds: Sequence[int],
    models: Sequence[str],
    *,
    playability_every: int,
    include_bot: bool,
) -> list[dict]:
    if len(models) != 3 or any(not isinstance(model, str) or not model for model in models):
        raise ValueError("expected three distinct model IDs")
    if len(set(models)) != 3 or BOT_VERSION in models:
        raise ValueError("expected three distinct model IDs")
    if not deal_seeds or any(type(seed) is not int for seed in deal_seeds):
        raise ValueError("supply a nonempty sequence of integer deal seeds")
    if len(set(deal_seeds)) != len(deal_seeds):
        raise ValueError("deal seeds must be distinct")
    if type(playability_every) is not int or playability_every < 1:
        raise ValueError("playability_every must be a positive integer")

    lineups = list(product(models, repeat=2))
    if include_bot:
        for model in models:
            lineups.extend(((model, BOT_VERSION), (BOT_VERSION, model)))

    schedule = []
    for i, seed in enumerate(deal_seeds):
        deal = make_deal(seed, starting_seat=SEATS[i % len(SEATS)])
        deal_id = f"hanabi-{seed}"
        for first, second in lineups:
            schedule.append(
                {
                    "game": "hanabi",
                    "game_id": f"{deal_id}/{quote(first, safe='')}/{quote(second, safe='')}",
                    "deal_id": deal_id,
                    "match_id": deal_id,
                    "seed": seed,
                    "starting_seat": deal["starting_seat"],
                    "deal": deepcopy(deal),
                    "lineup": [first, second],
                    "models": list(models),
                    "rules_version": RULES_VERSION,
                    "hint_budget": MAX_HINTS,
                    "bot_version": BOT_VERSION if BOT_VERSION in (first, second) else None,
                    "reasoning_effort": REASONING_EFFORT,
                    "prompt_version": PROMPT_VERSION,
                    "playability_every": playability_every,
                }
            )
    return schedule


def pilot_schedule(
    deal_seeds: Sequence[int],
    *,
    playability_every: int,
    models: Sequence[str] = MODELS,
) -> list[dict]:
    """Run all nine ordered model pairings on every supplied deal."""
    return _schedule(deal_seeds, models, playability_every=playability_every, include_bot=False)


def tournament_schedule(
    deal_seeds: Sequence[int],
    *,
    playability_every: int,
    models: Sequence[str] = MODELS,
) -> list[dict]:
    """Reuse compatible pilot game IDs and add six ordered model-bot pairings."""
    return _schedule(deal_seeds, models, playability_every=playability_every, include_bot=True)


def resolve_schedule(snapshot: dict) -> list[dict]:
    """Validate the versioned Hanabi settings and materialize the frozen games."""
    if snapshot.get("rules_version") != RULES_VERSION:
        raise ValueError(f"Hanabi requires rules_version {RULES_VERSION}")
    if snapshot.get("prompt_version") != PROMPT_VERSION:
        raise ValueError(f"Hanabi requires prompt_version {PROMPT_VERSION}")
    settings = snapshot.get("checkpoints", {})
    if settings.get("partner_action") != PARTNER_CHECKPOINT_RULE:
        raise ValueError(f"Hanabi requires partner_action checkpoint rule {PARTNER_CHECKPOINT_RULE}")
    format_name = snapshot.get("format")
    if format_name == "pilot":
        schedule = pilot_schedule
    elif format_name == "tournament":
        if snapshot.get("bot_version") != BOT_VERSION:
            raise ValueError(f"Hanabi tournament requires bot_version {BOT_VERSION}")
        schedule = tournament_schedule
    else:
        raise ValueError("Hanabi format must be pilot or tournament")
    return schedule(
        snapshot.get("deal_seeds", []),
        playability_every=settings.get("playability_every"),
        models=snapshot.get("models", MODELS),
    )
