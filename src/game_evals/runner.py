"""Freeze model work, dispatch with recovery, and append offline score reports."""

import fcntl
import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .providers import adapter_for, corrective_request, prices_for, token_cost, usage_cost
from .store import decoded, encode, finish_attempt, recover_attempts, start_attempt


@contextmanager
def run_lock(database, run_id):
    # The OS releases the lock if the runner exits while a provider call is in flight.
    if str(database) == ":memory:":
        yield
        return
    lock_dir = Path(str(Path(database).resolve()) + ".locks")
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"{uuid.UUID(run_id).hex}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Run {run_id} already has an active writer") from error
        yield


def get_snapshot(db, run_id):
    row = db.execute("SELECT snapshot FROM runs WHERE id=?", (run_id,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown run {run_id}")
    return json.loads(row["snapshot"])


def execute_request(db, row, snapshot, adapter, validate, *, action=False, no_charge=False):
    # Service failures and interruptions do not consume the corrective retry.
    invalid_count = db.execute(
        "SELECT COUNT(*) FROM attempts WHERE request_id=? AND status='invalid'", (row["id"],)
    ).fetchone()[0]
    latest = db.execute(
        """SELECT result FROM attempts WHERE request_id=? AND status='invalid'
           ORDER BY number DESC LIMIT 1""",
        (row["id"],),
    ).fetchone()
    payload = json.loads(row["request"])
    if latest:
        payload = corrective_request(payload, json.loads(latest["result"])["feedback"])
    service = snapshot["service"]
    service_failures = 0
    while True:
        attempt_id = start_attempt(db, row["id"], payload)
        result = adapter.dispatch(payload)
        record = result.as_record()
        pricing = prices_for(snapshot, row["model"])
        record["cost_usd"] = (
            0.0 if no_charge or snapshot["provider"] == "offline" else usage_cost(result, pricing)
        )
        if result.status != "completed":
            service_failures += 1
            exhausted = result.status != "service_error" or service_failures > service["retries"]
            disposition = None
            if exhausted and not action and row["condition"] == "probe":
                disposition = "missing"
            if not exhausted:
                record["scheduled_backoff_seconds"] = service["backoff_seconds"] * 2 ** (service_failures - 1)
            finish_attempt(db, attempt_id, result.status, record, disposition)
            if exhausted:
                return "paused" if disposition is None else disposition
            time.sleep(record["scheduled_backoff_seconds"])
            continue

        try:
            parsed = validate(result.response)
        except ValueError as error:
            invalid_count += 1
            record["feedback"] = str(error)
            disposition = ("fallback" if action else "missing") if invalid_count == 2 else None
            finish_attempt(db, attempt_id, "invalid", record, disposition)
            if disposition is not None:
                return disposition
            payload = corrective_request(json.loads(row["request"]), str(error))
        else:
            finish_attempt(db, attempt_id, "completed", record, "completed", parsed)
            return "completed"


def execute_run(db, run_id, *, adapter=None, stop_after=None):
    snapshot = get_snapshot(db, run_id)
    recover_attempts(db, run_id)
    if adapter is None:
        adapter = adapter_for(snapshot)
    if snapshot["mode"] == "replay":
        from .replay_runner import run_replay
        return run_replay(db, run_id, snapshot, adapter, stop_after)
    from .live_runner import run_live
    return run_live(db, run_id, snapshot, adapter, stop_after)


def inspect_run(db, run_id, *, game=None, seat=None, checkpoint=None):
    snapshot = get_snapshot(db, run_id)
    query = "SELECT * FROM requests WHERE run_id=?"
    params = [run_id]
    for name, value in (("game", game), ("seat", seat), ("checkpoint", checkpoint)):
        if value is not None:
            query += f" AND {name}=?"
            params.append(value)
    groups = {}
    for row in db.execute(query + " ORDER BY id", params):
        request = decoded(row, "view", "request", "response")
        del request["scoring_key"]
        accepted = db.execute(
            "SELECT position, author, action FROM live_actions WHERE request_id=?", (row["id"],)
        ).fetchone()
        if accepted is not None:
            request["accepted_action"] = decoded(accepted, "action")
        request["attempts"] = [
            decoded(attempt, "request", "result")
            for attempt in db.execute(
                "SELECT * FROM attempts WHERE request_id=? ORDER BY number", (row["id"],)
            )
        ]
        key = tuple(row[field] for field in ("game", "seat", "checkpoint", "task", "model", "repeat"))
        group = groups.setdefault(key, dict(zip(
            ("game", "seat", "checkpoint", "task", "model", "repeat"), key
        ), conditions={}))
        group["conditions"][row["condition"]] = request
    reports = [
        decoded(row, "settings", "report")
        for row in db.execute("SELECT * FROM reports WHERE run_id=? ORDER BY id", (run_id,))
    ]
    live_games = [
        dict(row)
        for row in db.execute("SELECT game, status FROM live_games WHERE run_id=?", (run_id,))
        if game is None or row["game"] == game
    ]
    return {
        "run_id": run_id, "snapshot": snapshot, "checkpoints": list(groups.values()),
        "live_games": live_games, "reports": reports,
    }


def score_run(db, run_id, settings):
    snapshot = get_snapshot(db, run_id)
    if snapshot["mode"] == "replay":
        from .replay_runner import replay_report
        version, report = replay_report(db, run_id, snapshot, settings)
    else:
        from .live_runner import live_report
        version, report = live_report(db, run_id, snapshot, settings)
    return save_report(db, run_id, version, settings, report)


def save_report(db, run_id, version, settings, report):
    with db:
        report_id = db.execute(
            "INSERT INTO reports(run_id, scorer_version, settings, report) VALUES(?, ?, ?, ?)",
            (run_id, version, encode(settings), encode(report)),
        ).lastrowid
    return {
        "run_id": run_id, "report_id": report_id, "scorer_version": version,
        "settings": settings, "report": report,
    }


def attempt_metrics(db, row, snapshot, *, action=False, reference_bot=False):
    attempts = []
    elapsed = 0
    if reference_bot:
        pricing_basis = "reference bot (no charge)"
    elif snapshot["provider"] == "offline":
        pricing_basis = "offline stub (no charge)"
    else:
        pricing_basis = snapshot.get("pricing", {}).get("basis")
    for attempt in db.execute(
        "SELECT status, result FROM attempts WHERE request_id=? ORDER BY number", (row["id"],)
    ):
        status = attempt["status"]
        result = json.loads(attempt["result"]) if attempt["result"] else {}
        usage = result.get("usage") or {}
        cost = result.get("cost_usd")
        if not reference_bot and snapshot["provider"] == "openai":
            # Historical estimates could treat missing token counts as zero.
            cost = token_cost(usage, prices_for(snapshot, row["model"]))
        validation = None
        if status == "invalid":
            validation = "illegal_action" if action else "invalid_forecast"
        attempts.append({
            "provider_status": result.get("provider_status") or result.get("status", status),
            "attempt_disposition": status,
            "validation": validation,
            "input_tokens": usage.get("input_tokens"),
            "output_tokens": usage.get("output_tokens"),
            "cost_usd": cost,
            "returned_model": result.get("returned_model"),
            "pricing_basis": pricing_basis,
        })
        elapsed += result.get("elapsed_seconds", 0) + result.get("scheduled_backoff_seconds", 0)
    return {
        "requested_model": json.loads(row["request"]).get("model"),
        "attempts": attempts,
        "elapsed_seconds": elapsed if attempts else None,
    }
