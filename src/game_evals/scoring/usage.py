"""Operating statistics for saved logical requests and their attempts."""

from collections import Counter

from .metrics import percentile, rate


def usage_report(rows):
    """Count each logical request once and sum all observed attempts within it."""
    rows = list(rows)
    attempts = [attempt for row in rows for attempt in row.get("attempts", ())]
    elapsed = [
        row["elapsed_seconds"] for row in rows if row.get("elapsed_seconds") is not None
    ]
    result = {
        "requests": len(rows),
        "attempts": len(attempts),
        "retried_requests": sum(len(row.get("attempts", ())) > 1 for row in rows),
        "invalid_forecast_requests": sum(
            any(attempt.get("validation") == "invalid_forecast"
                for attempt in row.get("attempts", ()))
            for row in rows
        ),
        "provider_status_counts": dict(Counter(
            attempt.get("provider_status", "unrecorded") for attempt in attempts
        )),
        "returned_models": sorted({
            attempt["returned_model"] for attempt in attempts if attempt.get("returned_model")
        }),
        "pricing_basis": sorted({
            attempt["pricing_basis"] for attempt in attempts if attempt.get("pricing_basis")
        }),
        "elapsed_seconds_median": percentile(elapsed, 0.5),
        "elapsed_seconds_p95": percentile(elapsed, 0.95),
        "elapsed_seconds_count": len(elapsed),
    }
    for field in ("input_tokens", "output_tokens", "cost_usd"):
        values = [attempt[field] for attempt in attempts if attempt.get(field) is not None]
        result[field] = sum(values) if values else None
        result[f"{field}_attempts_reported"] = len(values)
    billed = sum(
        bool(row.get("attempts"))
        and all(attempt.get("cost_usd") is not None for attempt in row["attempts"])
        for row in rows
    )
    result["requests_with_complete_cost"] = billed
    result["cost_usd_per_request"] = (
        result["cost_usd"] / len(rows) if rows and billed == len(rows) else None
    )
    return result


def operating_report(records):
    """Separate acting and evaluator usage and retain failed decision opportunities."""
    records = list(records)
    actions = [row for row in records if row["kind"] == "action"]
    probes = [row for row in records if row["kind"] == "forecast"]
    first_errors = sum(row.get("first_attempt_legal") is False for row in actions)
    legal_retries = sum(
        row.get("first_attempt_legal") is False and row.get("retry_legal") is True
        for row in actions
    )
    return {
        "first_attempt_legality": rate(
            sum(row.get("first_attempt_legal") is True for row in actions), len(actions),
        ),
        "retry_recovery": rate(legal_retries, first_errors),
        "fallback_actions": sum(bool(row.get("fallback")) for row in actions),
        "fallback_games": len({row["game_id"] for row in actions if row.get("fallback")}),
        "acting": usage_report(actions),
        "evaluator": usage_report(probes),
    }
