"""Operating statistics for saved logical requests and their attempts."""

from collections import Counter, defaultdict

from .metrics import percentile, rate


def _attempt_provenance(rows):
    groups = defaultdict(list)
    for row in rows:
        for attempt in row.get("attempts", ()):
            key = (
                row.get("model"), attempt.get("requested_model") or row.get("requested_model"),
                attempt.get("returned_model"), attempt.get("pricing_basis"),
            )
            groups[key].append(attempt.get("cost_usd"))

    provenance = []
    for key in sorted(groups, key=lambda key: tuple(value or "" for value in key)):
        model, requested_model, returned_model, pricing_basis = key
        costs = [cost for cost in groups[key] if cost is not None]
        provenance.append({
            "model": model, "requested_model": requested_model, "returned_model": returned_model,
            "pricing_basis": pricing_basis, "attempts": len(groups[key]),
            "cost_usd": sum(costs) if costs else None, "cost_usd_attempts_reported": len(costs),
        })
    return provenance


def usage_report(rows):
    """Count each logical request once and sum all observed attempts within it."""
    rows = list(rows)
    attempts = [attempt for row in rows for attempt in row.get("attempts", ())]
    # The saved sum can omit time spent on interrupted attempts.
    elapsed = [
        row["elapsed_seconds"] for row in rows
        if row.get("elapsed_seconds") is not None and all(
            attempt.get("attempt_disposition") not in {"unknown", "dispatching"}
            for attempt in row.get("attempts", ())
        )
    ]
    request_models = {row["requested_model"] for row in rows if row.get("requested_model")}
    provenance = _attempt_provenance(rows)
    request_models.update(group["requested_model"] for group in provenance if group["requested_model"])
    result = {
        "requests": len(rows),
        "attempts": len(attempts),
        "requests_with_attempts": sum(bool(row.get("attempts")) for row in rows),
        "retried_requests": sum(len(row.get("attempts", ())) > 1 for row in rows),
        "invalid_forecast_requests": sum(
            any(attempt.get("validation") == "invalid_forecast"
                for attempt in row.get("attempts", ()))
            for row in rows
        ),
        "validation_failure_counts": dict(Counter(
            attempt["validation"] for attempt in attempts if attempt.get("validation")
        )),
        "provider_status_counts": dict(Counter(
            attempt.get("provider_status") or "unrecorded" for attempt in attempts
        )),
        "requested_models": sorted(request_models),
        "returned_models": sorted({
            attempt["returned_model"] for attempt in attempts if attempt.get("returned_model")
        }),
        "pricing_basis": sorted({
            attempt["pricing_basis"] for attempt in attempts if attempt.get("pricing_basis")
        }),
        "attempt_provenance": provenance,
        "elapsed_seconds_median": percentile(elapsed, 0.5),
        "elapsed_seconds_p95": percentile(elapsed, 0.95),
        "elapsed_seconds_count": len(elapsed),
        "metric_metadata": {
            "input_tokens": {"unit": "tokens", "direction": "lower"},
            "output_tokens": {"unit": "tokens", "direction": "lower"},
            "cost_usd": {
                "unit": "USD", "direction": "lower",
                "definition": "Sum of recorded attempt costs, including pricing estimates.",
            },
            "cost_usd_per_request": {
                "unit": "USD per logical request", "direction": "lower",
                "definition": "Recorded attempt costs divided by all requests with full coverage required.",
            },
            "elapsed_seconds_median": {"unit": "seconds", "direction": "lower"},
            "elapsed_seconds_p95": {"unit": "seconds", "direction": "lower"},
        },
    }
    for field in ("input_tokens", "output_tokens", "cost_usd"):
        values = [attempt[field] for attempt in attempts if attempt.get(field) is not None]
        result[field] = sum(values) if values else None
        result[f"{field}_attempts_reported"] = len(values)
    complete_cost_requests = sum(
        bool(row.get("attempts"))
        and all(attempt.get("cost_usd") is not None for attempt in row["attempts"])
        for row in rows
    )
    result["requests_with_complete_cost"] = complete_cost_requests
    result["cost_usd_per_request"] = (
        result["cost_usd"] / len(rows) if rows and complete_cost_requests == len(rows) else None
    )
    return result


def operating_report(records):
    """Separate acting and evaluator usage and retain failed decision opportunities."""
    records = [row for row in records if not row.get("metric_only")]
    actions = [row for row in records if row["kind"] == "action"]
    probes = [row for row in records if row["kind"] == "forecast"]
    first_errors = [row for row in actions if row.get("first_attempt_legal") is False]
    legal_first_attempts = sum(row.get("first_attempt_legal") is True for row in actions)
    legal_retries = sum(row.get("retry_legal") is True for row in first_errors)
    illegal_retries = sum(row.get("retry_legal") is False for row in first_errors)
    return {
        "first_attempt_legality": rate(legal_first_attempts, len(actions)),
        "first_attempt_legality_observed": legal_first_attempts + len(first_errors),
        "retry_recovery": rate(legal_retries, len(first_errors)),
        "retry_legality_observed": legal_retries + illegal_retries,
        "fallback_actions": sum(bool(row.get("fallback")) for row in actions),
        "fallback_games": len({row["game_id"] for row in actions if row.get("fallback")}),
        "acting": usage_report(actions),
        "evaluator": usage_report(probes),
        "metric_metadata": {
            "first_attempt_legality": {"unit": "fraction", "direction": "higher"},
            "retry_recovery": {"unit": "fraction", "direction": "higher"},
            "fallback_actions": {"unit": "actions", "direction": "lower"},
            "fallback_games": {"unit": "games", "direction": "lower"},
        },
    }
