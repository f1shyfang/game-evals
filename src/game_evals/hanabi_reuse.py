"""Score saved Hanabi pilot and tournament games as one matched field."""

import json
from itertools import product

from .games.hanabi.bot import BOT_VERSION
from .games.hanabi.checkpoints import PARTNER_CHECKPOINT_RULE
from .games.hanabi.engine import MAX_HINTS
from .games.hanabi.schedule import first_encounter_fields
from .live_games import binding, rules_version
from .live_reporting import build_hanabi_tournament_report, read_live_game
from .runner import get_snapshot

SCORER_VERSION = "hanabi-tournament-reuse-scorer-v2"


def _validate_runs(pilot, tournament, engine):
    for name, snapshot in (("pilot", pilot), ("tournament", tournament)):
        if (
            snapshot.get("mode") != "live" or snapshot.get("game") != "hanabi"
            or snapshot.get("format", "pilot") != name
        ):
            raise ValueError(f"Expected a saved live Hanabi {name} run")
        if not isinstance(snapshot.get("requested_models"), dict) or any(
            not snapshot["requested_models"].get(model) for model in snapshot["models"]
        ):
            raise ValueError(f"Cannot verify requested model IDs for the saved Hanabi {name}")
    for field in (
        "schema_version", "provider", "rules_version", "prompt_version",
        "reasoning_effort", "checkpoints", "max_actions", "service",
    ):
        if pilot.get(field) != tournament.get(field):
            raise ValueError(f"Hanabi runs have incompatible {field}")
    if pilot.get("partner_history_probe", False) != tournament.get("partner_history_probe", False):
        raise ValueError("Hanabi runs have incompatible partner_history_probe settings")
    rules_version(engine, tournament)
    if tournament["checkpoints"].get("partner_action") != PARTNER_CHECKPOINT_RULE:
        raise ValueError("Unavailable Hanabi partner_action checkpoint rule")
    if tournament.get("bot_version", BOT_VERSION) != BOT_VERSION:
        raise ValueError("Unavailable Hanabi bot version")
    if set(pilot["models"]) - set(tournament["models"]):
        raise ValueError("The Hanabi tournament roster must include every pilot model")
    if any(
        pilot["requested_models"][model] != tournament["requested_models"][model]
        for model in pilot["models"]
    ):
        raise ValueError("Hanabi runs have incompatible requested_models aliases")
    split = first_encounter_fields(tournament)
    held_out_aliases = {
        tournament["requested_models"][model] for model in split.get("held_out_partners", ())
    }
    if held_out_aliases.intersection(pilot["requested_models"].values()):
        raise ValueError(
            "The pilot includes a held-out partner from the tournament's first-encounter split. "
            "Use a pilot without those partners or score the tournament on its own."
        )


def _source_schedule(db, run_id, snapshot, engine):
    initial_states = {
        row["game"]: row["initial_state"]
        for row in db.execute("SELECT game, initial_state FROM live_games WHERE run_id=?", (run_id,))
    }
    games, deals, game_ids = {}, {}, set()
    freezes = {
        **{field: snapshot[field] for field in ("rules_version", "prompt_version", "reasoning_effort")},
        "hint_budget": MAX_HINTS,
        "playability_every": snapshot["checkpoints"]["playability_every"],
    }
    models = snapshot["models"]
    scope = snapshot.get("pairing_scope", "all")
    if scope not in ("all", "bot_only"):
        raise ValueError(f"Invalid Hanabi pairing_scope {scope!r}")
    pairs = set(product(models, repeat=2)) if scope == "all" else set()
    if snapshot.get("format") == "tournament":
        pairs.update((model, BOT_VERSION) for model in models)
        pairs.update((BOT_VERSION, model) for model in models)

    for entry in snapshot["schedule"]:
        deal_id, deal = entry["deal_id"], entry["deal"]
        repeat, lineup = entry.get("repeat", 1), tuple(entry["lineup"])
        game_id = entry["game_id"]
        slot = (deal_id, repeat, lineup)
        if slot in games or game_id in game_ids:
            raise ValueError(f"Duplicate Hanabi game or repeat in run {run_id}: {game_id}")
        if any(entry.get(field) != value for field, value in freezes.items()):
            raise ValueError(f"Frozen Hanabi game settings disagree with run {run_id}: {game_id}")
        if entry.get("bot_version") != (BOT_VERSION if BOT_VERSION in lineup else None):
            raise ValueError(f"Frozen Hanabi bot version disagrees with lineup: {game_id}")
        if any(entry.get(field) != deal.get(field) for field in ("seed", "starting_seat")):
            raise ValueError(f"Frozen Hanabi deal metadata disagrees with game {game_id}")
        if deals.setdefault(deal_id, deal) != deal:
            raise ValueError(f"Frozen Hanabi deal {deal_id!r} differs within run {run_id}")
        if game_id not in initial_states:
            raise ValueError(f"No saved Hanabi initial state for {game_id} in run {run_id}")
        if json.loads(initial_states[game_id]) != engine.new_game(entry):
            raise ValueError(f"Saved Hanabi initial state disagrees with the frozen deal: {game_id}")
        games[slot] = entry
        game_ids.add(game_id)

    expected = set(product(deals, range(1, snapshot["repeats"] + 1), pairs))
    if not games or games.keys() != expected or game_ids != initial_states.keys():
        raise ValueError(f"Run {run_id} has inconsistent saved Hanabi schedule coverage")
    if sorted(deal["seed"] for deal in deals.values()) != sorted(snapshot["deal_seeds"]):
        raise ValueError(f"Run {run_id} has inconsistent frozen Hanabi deal seeds")
    return games, deals


def _collect_games(db, sources, engine):
    schedules, coverage = {}, {}
    shared_deals = None
    for name, (run_id, snapshot) in sources.items():
        schedule, deals = _source_schedule(db, run_id, snapshot, engine)
        if shared_deals is not None and shared_deals != deals:
            raise ValueError("Hanabi runs must use the same frozen deals, decks, and starting seats")
        shared_deals = deals
        schedules[name] = schedule
        coverage[name] = {
            "run_id": run_id, "scheduled_games": len(schedule), "completed_games": 0,
            "selected_games": 0, "selected_completed_games": 0,
            "experiment_status": snapshot.get("status"),
            "provider": snapshot["provider"], "pricing_basis": snapshot.get("pricing", {}).get("basis"),
        }
    coverage["tournament"]["pairing_scope"] = sources["tournament"][1].get("pairing_scope", "all")

    games, records, timings, provenance = [], [], {}, []
    slots = {slot for schedule in schedules.values() for slot in schedule}
    for slot in sorted(slots):
        candidates = []
        available = []
        for name, (run_id, snapshot) in sources.items():
            entry = schedules[name].get(slot)
            if entry is None:
                continue
            game, ops, timing = read_live_game(db, run_id, entry, engine, snapshot)
            if any(
                row["requested_model"] != snapshot["requested_models"].get(row["model"], row["model"])
                for row in ops
            ):
                raise ValueError(f"Saved Hanabi requests disagree with requested_models: {entry['game_id']}")
            complete = game["status"] == "complete"
            coverage[name]["completed_games"] += complete
            candidates.append((complete, name, game, ops, timing))
            available.append({"run_id": run_id, "game_id": entry["game_id"], "status": game["status"]})

        complete, name, game, ops, timing = max(candidates, key=lambda item: item[0])
        deal_id, repeat, lineup = slot
        # A single-repeat run leaves the suffix off its matched ID.
        game.update(match_id=f"{deal_id}/repeat-{repeat}", repeat=repeat)
        game_id = game["game_id"]
        games.append(game)
        records.extend(ops)
        timings[game_id] = timing
        coverage[name]["selected_games"] += 1
        coverage[name]["selected_completed_games"] += complete
        provenance.append({
            "game_id": game_id, "deal_id": deal_id, "repeat": repeat, "lineup": list(lineup),
            "source_run_id": sources[name][0], "status": game["status"], "available_sources": available,
            "returned_models": {
                model: sorted({
                    attempt["returned_model"] for row in ops if row["model"] == model
                    for attempt in row["attempts"] if attempt.get("returned_model")
                })
                for model in dict.fromkeys(lineup)
            },
        })
    return games, records, timings, coverage, provenance


def score_hanabi_tournament(db, pilot_run_id, tournament_run_id, settings):
    """Score the union of saved games without changing either source run."""
    # A savepoint also keeps the read snapshot consistent when called outside the CLI.
    db.execute("SAVEPOINT hanabi_tournament_reuse")
    try:
        pilot = get_snapshot(db, pilot_run_id)
        tournament = get_snapshot(db, tournament_run_id)
        engine = binding({"game": "hanabi"})
        _validate_runs(pilot, tournament, engine)
        sources = {"pilot": (pilot_run_id, pilot), "tournament": (tournament_run_id, tournament)}
        games, records, timings, coverage, provenance = _collect_games(db, sources, engine)
    finally:
        db.execute("RELEASE SAVEPOINT hanabi_tournament_reuse")
    report = build_hanabi_tournament_report(
        tournament, games, records, samples=settings["bootstrap_samples"], seed=settings["bootstrap_seed"],
    )
    report.update(
        provider=tournament["provider"], requested_models=tournament["requested_models"],
        timing={"evaluator_execution": "serial", "games": timings},
        provenance={
            "selection": "One game per deal, ordered lineup and repeat. "
                         "Prefer a complete game, then prefer the pilot.",
            "coverage": coverage, "games": provenance,
            "overlapping_games": sum(len(row["available_sources"]) > 1 for row in provenance),
        },
    )
    return {
        "pilot_run_id": pilot_run_id, "tournament_run_id": tournament_run_id,
        "scorer_version": ("hanabi-tournament-reuse-scorer-v3" if tournament.get("partner_history_probe")
                           else SCORER_VERSION),
        "settings": settings, "report": report,
    }
