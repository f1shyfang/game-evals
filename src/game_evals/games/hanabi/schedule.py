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
FIRST_ENCOUNTER_FIELDS = ("development_field", "held_out_partners")


def _schedule(
    deal_seeds: Sequence[int],
    models: Sequence[str],
    *,
    playability_every: int,
    include_bot: bool,
    include_model_pairs: bool = True,
) -> list[dict]:
    if not include_bot and len(models) != 3:
        raise ValueError("The Hanabi pilot requires three distinct model IDs")
    if not models or isinstance(models, str) or any(
        not isinstance(model, str) or not model.strip() for model in models
    ) or len(set(models)) != len(models) or BOT_VERSION in models:
        raise ValueError("Expected distinct, nonempty model IDs separate from the reference bot")
    if not deal_seeds or any(type(seed) is not int for seed in deal_seeds):
        raise ValueError("supply a nonempty sequence of integer deal seeds")
    if len(set(deal_seeds)) != len(deal_seeds):
        raise ValueError("deal seeds must be distinct")
    if type(playability_every) is not int or playability_every < 1:
        raise ValueError("playability_every must be a positive integer")

    lineups = list(product(models, repeat=2)) if include_model_pairs else []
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
    pairing_scope: str = "all",
) -> list[dict]:
    """Schedule both bot seats for each model, with model pairs included by default."""
    if pairing_scope not in ("all", "bot_only"):
        raise ValueError("Hanabi tournament pairing_scope must be 'all' or 'bot_only'")
    return _schedule(
        deal_seeds, models, playability_every=playability_every, include_bot=True,
        include_model_pairs=pairing_scope == "all",
    )


def tournament_pairing_options(config):
    if config.get("format") == "tournament":
        return {"pairing_scope": config.get("pairing_scope", "all")}
    if "pairing_scope" in config:
        raise ValueError("pairing_scope requires a Hanabi tournament")
    return {}


def tournament_fields(config):
    """Resolve which scheduled partners contribute to each cross-play headline."""
    roster = config.get("models", MODELS)
    reference = MODELS if set(MODELS) <= set(roster) else roster
    fields = {}
    for name, default in (("fixed_field", reference), ("current_field", roster)):
        members = config.get(name, default)
        if not isinstance(members, (list, tuple)) or not members or any(
            not isinstance(model, str) or model not in roster for model in members
        ) or len(members) != len(set(members)):
            raise ValueError(f"{name} must be a nonempty list of distinct models in the tournament roster")
        fields[name] = list(members)
    return fields


def first_encounter_fields(config):
    """Validate the preregistered partner split, including provider model IDs."""
    if not any(name in config for name in FIRST_ENCOUNTER_FIELDS):
        return {}
    if config.get("format", "pilot") != "tournament":
        raise ValueError("First-encounter fields require a Hanabi tournament")

    roster = config.get("models", MODELS)
    fields = {}
    for name in FIRST_ENCOUNTER_FIELDS:
        members = config.get(name)
        if not isinstance(members, (list, tuple)) or not members or any(
            not isinstance(model, str) or model not in roster or model == BOT_VERSION
            for model in members
        ) or len(members) != len(set(members)):
            raise ValueError(f"{name} must be a nonempty list of distinct tournament models")
        fields[name] = list(members)

    held_out = set(fields["held_out_partners"])
    if held_out.intersection(fields["development_field"]):
        raise ValueError("development_field and held_out_partners must be disjoint")
    requested = config.get("requested_models", {})
    held_out_ids = {requested.get(model, model) for model in held_out}
    candidate_ids = {requested.get(model, model) for model in roster if model not in held_out}
    if len(held_out_ids) != len(held_out) or held_out_ids & candidate_ids:
        raise ValueError("held_out_partners must have distinct requested model IDs outside the candidate roster")
    return fields


def validate_history_setting(config):
    if type(config.get("partner_history_probe", False)) is not bool:
        raise ValueError("partner_history_probe must be a boolean")


def resolve_schedule(snapshot: dict) -> list[dict]:
    """Validate the versioned Hanabi settings and materialize the frozen games."""
    if snapshot.get("rules_version") != RULES_VERSION:
        raise ValueError(f"Hanabi requires rules_version {RULES_VERSION}")
    if snapshot.get("prompt_version") != PROMPT_VERSION:
        raise ValueError(f"Hanabi requires prompt_version {PROMPT_VERSION}")
    validate_history_setting(snapshot)
    settings = snapshot.get("checkpoints", {})
    if settings.get("partner_action") != PARTNER_CHECKPOINT_RULE:
        raise ValueError(f"Hanabi requires partner_action checkpoint rule {PARTNER_CHECKPOINT_RULE}")
    format_name = snapshot.get("format")
    pairing_options = tournament_pairing_options(snapshot)
    first_encounter_fields(snapshot)
    if format_name == "pilot":
        schedule = pilot_schedule
    elif format_name == "tournament":
        if snapshot.get("bot_version") != BOT_VERSION:
            raise ValueError(f"Hanabi tournament requires bot_version {BOT_VERSION}")
        tournament_fields(snapshot)
        schedule = tournament_schedule
    else:
        raise ValueError("Hanabi format must be pilot or tournament")
    return schedule(
        snapshot.get("deal_seeds", []),
        playability_every=settings.get("playability_every"),
        models=snapshot.get("models", MODELS),
        **pairing_options,
    )
