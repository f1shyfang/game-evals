"""Audit the output-token condition against frozen replay request bodies."""

import json
from collections import Counter

from ..replay.reader import CLUE_CONDITIONS, CONDITIONS


CAP_FIELD = "max_output_tokens"


def cap_mismatch(body, expected):
    request = json.loads(body)
    present = CAP_FIELD in request
    cap = request.get(CAP_FIELD)
    matches = not present if expected is None else type(cap) is int and cap == expected
    if matches:
        return None
    return {"cap_present": present, "saved_max_output_tokens": cap}


def frozen_schedule(snapshot, models):
    """Recover scheduled predictions without accessing the original replay files."""
    clue_cases = {(row["game"], row["seat"], row["checkpoint"])
                  for row in snapshot.get("clue_pairs", ())}
    schedule = {(row["game"], row["seat"], row["checkpoint"]) for row in snapshot["schedule"]}
    return {
        (model, condition, *case, repeat)
        for case in schedule
        for condition in (CONDITIONS + CLUE_CONDITIONS if case in clue_cases else CONDITIONS)
        for model in models
        for repeat in range(1, snapshot["repeats"] + 1)
    }


def _identity(key):
    return dict(zip(("model", "condition", "game_id", "seat", "checkpoint_id", "repeat"), key))


def cap_audit(rows, *, expected_requests):
    frozen_mismatches = []
    attempt_mismatches = []
    attempts = sum(len(row["attempts"]) for row in rows.values())
    requests_with_attempts = sum(bool(row["attempts"]) for row in rows.values())
    for key, row in rows.items():
        if row["frozen_cap_mismatch"] is not None:
            frozen_mismatches.append({**_identity(key), **row["frozen_cap_mismatch"]})
        attempt_mismatches.extend({**_identity(key), **attempt} for attempt in row["attempt_cap_mismatches"])
    return {
        "expected_frozen_requests": expected_requests,
        "frozen_requests_checked": len(rows),
        "frozen_requests_matching": len(rows) - len(frozen_mismatches),
        "frozen_request_mismatches": frozen_mismatches,
        "requests_without_attempts": len(rows) - requests_with_attempts,
        "attempts_checked": attempts,
        "attempts_matching": attempts - len(attempt_mismatches),
        "attempt_mismatches": attempt_mismatches,
    }


def cap_matches(row):
    return row["frozen_cap_mismatch"] is None and not row["attempt_cap_mismatches"]


def budget_coverage(scheduled, rows, scores):
    missing = []
    for case in sorted(scheduled - scores.keys()):
        row = rows.get(case)
        if row is None:
            reason = "missing_request"
        elif not cap_matches(row):
            reason = "cap_mismatch"
        elif row["request_status"] != "completed":
            reason = row["request_status"]
        elif not row["attempts"]:
            reason = "missing_attempt"
        else:
            reason = "invalid_or_missing_forecast"
        attempts = row["attempts"] if row is not None else []
        missing.append({
            **dict(zip(("game_id", "seat", "checkpoint_id", "repeat"), case)),
            "reason": reason,
            "request_status": row["request_status"] if row is not None else None,
            "attempts": len(attempts),
            "last_attempt_status": attempts[-1]["attempt_disposition"] if attempts else None,
            "last_provider_status": attempts[-1]["provider_status"] if attempts else None,
        })
    return {
        "scheduled_predictions": len(scheduled),
        "saved_predictions": len(scheduled & rows.keys()),
        "scored_predictions": len(scores),
        "unscored_predictions": len(missing),
        "unscored_reason_counts": dict(Counter(row["reason"] for row in missing)),
        "unscored": missing,
    }
