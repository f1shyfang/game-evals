"""Integration between the Avalon replay reader, run store, and offline scorer."""

import json
from collections import defaultdict

from .providers import model_request
from .replay import forecast, resolve_schedule
from .replay.schedule import choose_held_out_repeats
from .runner import attempt_metrics, execute_request
from .scoring.replay import replay_report as aggregate
from .scoring.replay_budget import cap_mismatch
from .store import add_request, encode

SCORER_VERSION = "avalon-replay-scorer-v7"
CLUE_SCORER_VERSION = "avalon-replay-scorer-v8"
BUDGET_SCORER_VERSION = "avalon-replay-scorer-v9"


def freeze_replay(snapshot, directory):
    resolved, rows, event_streams = resolve_schedule(snapshot, directory)

    def persist(db, run_id):
        db.executemany(
            "INSERT INTO replay_games(run_id, game, events) VALUES (?, ?, ?)",
            ((run_id, game, encode(events)) for game, events in event_streams.items()),
        )
        for row in rows:
            model = resolved["requested_models"][row["model"]]
            request = model_request(
                model, row["payload"],
                reasoning_effort=resolved["reasoning_effort"], provider=resolved["provider"],
                max_output_tokens=resolved.get("max_output_tokens"),
            )
            fields = {key: value for key, value in row.items() if key != "payload"}
            add_request(db, run_id, request=request, **fields)

    return resolved, persist


def run_replay(db, run_id, snapshot, adapter, stop_after):
    pending = db.execute(
        "SELECT * FROM requests WHERE run_id=? AND status='pending' ORDER BY id", (run_id,)
    ).fetchall()
    completed = 0
    paused = 0
    for row in pending:
        targets = json.loads(row["view"])["targets"]
        status = execute_request(
            db, row, snapshot, adapter, lambda response: forecast.validate_forecast(response, targets)
        )
        if status == "paused":
            paused += 1
        else:
            completed += 1
        if stop_after is not None and completed >= stop_after:
            break
    remaining = len(pending) - completed
    status = "paused" if paused else "interrupted" if remaining else "completed"
    return {"status": status, "processed": completed, "pending": remaining}


def replay_report(db, run_id, snapshot, settings):
    records = []
    rows = db.execute("SELECT * FROM requests WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
    cap = snapshot.get("max_output_tokens")
    attempt_mismatches = defaultdict(list)
    for attempt in db.execute(
        """SELECT attempts.request_id, attempts.number, attempts.request FROM attempts
           JOIN requests ON requests.id = attempts.request_id
           WHERE requests.run_id=? ORDER BY attempts.request_id, attempts.number""", (run_id,),
    ):
        mismatch = cap_mismatch(attempt["request"], cap)
        if mismatch is not None:
            attempt_mismatches[attempt["request_id"]].append({
                "attempt_number": attempt["number"], **mismatch,
            })
    for row in rows:
        key = json.loads(row["scoring_key"])
        targets = json.loads(row["view"])["targets"]
        records.append({
            "game_id": row["game"], "seat": row["seat"], "checkpoint_id": row["checkpoint"],
            "model": row["model"], "repeat": row["repeat"], "condition": row["condition"],
            "request_status": row["status"],
            "frozen_cap_mismatch": cap_mismatch(row["request"], cap),
            "attempt_cap_mismatches": attempt_mismatches.get(row["id"], []),
            "split": snapshot["split"], "probabilities": json.loads(row["response"] or "null"),
            "truth": {seat: int(seat in key["spies"]) for seat in targets},
            "quest_probabilities": key["baselines"]["quest_constraints"],
            **attempt_metrics(db, row, snapshot),
        })
    report = aggregate(
        records, models=snapshot["active_models"], split=snapshot["split"],
        samples=settings["bootstrap_samples"], seed=settings["bootstrap_seed"], snapshot=snapshot,
    )
    report["requested_models"] = snapshot["requested_models"]
    report["provider"] = snapshot["provider"]
    if snapshot.get("clue_pairs"):
        report["clue_pairs"] = snapshot["clue_pairs"]
        report["dataset_revision"] = snapshot["dataset_revision"]
        report["manifest_sha256"] = snapshot["manifest_sha256"]
    verification = report["budget"]["cap_verification"]
    if (
        snapshot["split"] == "development" and snapshot["provider"] == "openai"
        and not snapshot.get("fixture") and not snapshot.get("clue_pairs")
        and not verification["frozen_request_mismatches"] and not verification["attempt_mismatches"]
        and (cap is None or (
            not verification["requests_without_attempts"]
            and not report["budget"]["unexpected_saved_predictions"]
        ))
        and len(rows) == snapshot["request_count"]
        and all(row["status"] in {"completed", "missing"} for row in rows)
    ):
        evidence = [
            {**dict(row), "view": json.loads(row["view"]), "scoring_key": json.loads(row["scoring_key"])}
            for row in rows if row["condition"] == "with_dialogue"
        ]
        responses = {
            (row["game"], row["seat"], row["checkpoint"], row["model"], row["repeat"]):
                json.loads(row["response"])
            for row in evidence if row["status"] == "completed"
        }
        report["held_out_repeat_selection"] = choose_held_out_repeats(
            snapshot, evidence, responses, development_run_id=run_id,
        )
    if cap is not None:
        return BUDGET_SCORER_VERSION, report
    return CLUE_SCORER_VERSION if snapshot.get("clue_pairs") else SCORER_VERSION, report
