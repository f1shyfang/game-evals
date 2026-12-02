"""Project stored live records into each offline scoring protocol."""

import json

from .games.hanabi.checkpoints import OWN_PLAYABILITY, forecast_truth
from .games.hanabi.schedule import MODELS as HANABI_REFERENCE_MODELS, first_encounter_fields
from .games.werewolf.report import pilot_report as werewolf_report, score_game as score_werewolf
from .live_games import binding, rules_version
from .live_runner import restore_game
from .runner import attempt_metrics
from .scoring.pilot import pilot_report
from .scoring.tournament import hanabi_tournament_report


def operations_for(db, entry, snapshot, log, rows):
    accepted = {item["request_id"]: item for item in log}
    records = []
    for row in rows:
        action = row["task"] == "action" and row["condition"] == "live"
        summary = {
            "game_id": row["game"], "deal_id": entry["deal_id"], "model": row["model"],
            "seat": int(row["seat"]) if snapshot["game"] == "hanabi" else row["seat"],
            "checkpoint_id": row["checkpoint"], "repeat": row["repeat"],
            "kind": "action" if action else "forecast",
            **attempt_metrics(db, row, snapshot, action=action,
                              reference_bot=action and row["model"] == entry.get("bot_version")),
        }
        if action:
            observed = [
                attempt for attempt in summary["attempts"]
                if attempt["attempt_disposition"] in {"completed", "invalid"}
            ]
            legal = [item["validation"] is None for item in observed]
            summary.update(
                first_attempt_legal=legal[0] if legal else None,
                retry_legal=legal[1] if len(legal) > 1 else None,
                fallback=row["id"] in accepted and accepted[row["id"]]["author"] == "engine",
            )
        records.append(summary)
    return records


def score_hanabi(entry, state, log, rows, records, *, partner_history_probe=False):
    game = {
        **entry, "game": "hanabi", "team_score": state["team_score"],
        "status": "complete" if state["terminal"] else "incomplete",
        "hints_used": sum(event["action"]["type"] == "hint" for event in state["events"]),
    }
    if partner_history_probe:
        game["partner_history_probe"] = True
    for row, record in zip(rows, records, strict=True):
        record["partner"] = entry["lineup"][1 - record["seat"]]
        if record["kind"] != "forecast":
            continue
        key = json.loads(row["scoring_key"])
        view = json.loads(row["view"])
        targets = key["targets"]
        checkpoint = {
            "task": row["task"], "categories": targets, "scoring_key": key,
            "event_cutoff": view["event_cutoff"],
        }
        labels = forecast_truth(checkpoint, state)
        record.update(
            metric=row["task"], probabilities=json.loads(row["response"] or "null"),
            truth=dict(zip(targets, labels, strict=True)) if labels is not None else None,
        )
        if row["task"] == OWN_PLAYABILITY:
            record["baselines"] = {"card_counting": dict(zip(targets, key["baseline"], strict=True))}
        else:
            turn = key["target_turn"]
            record["fallback_target"] = turn < len(log) and log[turn]["author"] == "engine"
            if "history_evidence" in key:
                evidence = key["history_evidence"]
                record.update(
                    target_turn=turn, history_evidence=evidence,
                    fallback_hint=log[turn - 1]["author"] == "engine",
                    history_fallback=any(
                        log[pair[index]]["author"] == "engine"
                        for pair in evidence for index in ("hint_turn", "response_turn")
                    ),
                )
    return game


def read_live_game(db, run_id, entry, engine, snapshot):
    game_id = entry["game_id"]
    state, log = restore_game(db, run_id, entry, engine)
    rows = db.execute(
        "SELECT * FROM requests WHERE run_id=? AND game=? ORDER BY id", (run_id, game_id)
    ).fetchall()
    ops = operations_for(db, entry, snapshot, log, rows)
    timing = db.execute(
        """SELECT SUM(wall_seconds) AS wall_seconds,
           SUM(evaluator_seconds) AS evaluator_seconds
           FROM live_sessions WHERE run_id=? AND game=?""",
        (run_id, game_id),
    ).fetchone()
    if snapshot["game"] == "hanabi":
        game = score_hanabi(
            entry, state, log, rows, ops, partner_history_probe=snapshot.get("partner_history_probe", False),
        )
    else:
        responses = {
            row["checkpoint"]: json.loads(row["response"])
            for row in rows if row["condition"] == "probe" and row["status"] == "completed"
        }
        fallback_votes = []
        for action in log:
            key = json.loads(action["scoring_key"])
            if action["author"] == "engine" and "decision_id" in key:
                fallback_votes.append((key["decision_id"], action["seat"]))
        game = score_werewolf(entry, state, responses, fallback_votes=fallback_votes)
        for record in ops:
            record["role"] = state["roles"][record["seat"]]
    game["wall_seconds"] = timing["wall_seconds"]
    return game, ops, dict(timing)


def build_hanabi_tournament_report(snapshot, games, records, *, samples, seed):
    versions = {
        model: sorted({
            attempt["returned_model"]
            for row in records if row["model"] == model
            for attempt in row["attempts"] if attempt["returned_model"]
        })
        for model in snapshot["models"]
    }
    return hanabi_tournament_report(
        games, requests=records, candidates=snapshot["models"],
        fixed_field=snapshot.get("fixed_field", HANABI_REFERENCE_MODELS),
        current_field=snapshot.get("current_field"),
        first_encounter=first_encounter_fields(snapshot),
        bot=snapshot.get("bot_version"), model_versions=versions, samples=samples, seed=seed,
    )


def build_live_report(db, run_id, snapshot, settings):
    engine = binding(snapshot)
    rules_version(engine, snapshot)
    if snapshot["game"] == "avalon":
        return engine.score(db, run_id, snapshot, settings)
    samples, seed = settings["bootstrap_samples"], settings["bootstrap_seed"]
    records = []
    games = []
    timings = {}
    for entry in snapshot["schedule"]:
        game, ops, timing = read_live_game(db, run_id, entry, engine, snapshot)
        timings[entry["game_id"]] = timing
        games.append(game)
        records.extend(ops)

    if snapshot["game"] == "werewolf":
        report = werewolf_report(
            games, operations=records, checkpoints=snapshot.get("checkpoints"),
            bootstrap_samples=samples, seed=seed,
        )
    elif snapshot.get("format") == "tournament":
        report = build_hanabi_tournament_report(
            snapshot, games, records, samples=samples, seed=seed,
        )
        report["pairing_scope"] = snapshot.get("pairing_scope", "all")
    else:
        report = pilot_report(games, requests=records, models=snapshot["models"], samples=samples, seed=seed)
    report["timing"] = {"evaluator_execution": "serial", "games": timings}
    report["provider"] = snapshot["provider"]
    report["requested_models"] = snapshot["requested_models"]
    version = {"werewolf": 7, "hanabi": 7}[snapshot["game"]]
    if snapshot["game"] == "hanabi" and snapshot.get("format") == "tournament":
        version = 8
    if snapshot["game"] == "hanabi" and snapshot.get("partner_history_probe"):
        version += 2
    return f"{snapshot['game']}-live-scorer-v{version}", report
