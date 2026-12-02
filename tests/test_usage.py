import pytest

from game_evals.scoring.usage import operating_report, usage_report


def test_operating_rates_count_opportunities_and_show_observed_legality():
    action = {"kind": "action", "game_id": "one"}
    forecast = {"kind": "forecast", "game_id": "one"}
    report = operating_report([
        {**action, "first_attempt_legal": True, "retry_legal": True},
        {**action, "first_attempt_legal": False, "retry_legal": True},
        {**action, "first_attempt_legal": False, "retry_legal": False, "fallback": True,
         "attempts": [{"validation": "illegal_action"}, {"validation": "illegal_action"}]},
        {**action, "first_attempt_legal": False, "fallback": True},
        {**action, "first_attempt_legal": None, "retry_legal": True},
        {**forecast, "attempts": [{"validation": "invalid_forecast"},
                                  {"validation": "invalid_forecast"}]},
        {**forecast, "metric_only": True},
    ])

    assert report["first_attempt_legality"] == {"numerator": 1, "denominator": 5, "rate": .2}
    assert report["first_attempt_legality_observed"] == 4
    assert report["retry_recovery"] == {"numerator": 1, "denominator": 3, "rate": 1 / 3}
    assert report["retry_legality_observed"] == 2
    assert report["fallback_actions"] == 2
    assert report["fallback_games"] == 1
    assert report["metric_metadata"]["retry_recovery"] == {"unit": "fraction", "direction": "higher"}
    assert report["acting"]["invalid_forecast_requests"] == 0
    assert report["acting"]["validation_failure_counts"] == {"illegal_action": 2}
    assert report["evaluator"]["requests"] == 1
    assert report["evaluator"]["invalid_forecast_requests"] == 1
    assert report["evaluator"]["validation_failure_counts"] == {"invalid_forecast": 2}


def test_empty_groups_have_no_rates_cost_or_latency():
    report = operating_report([{"kind": "forecast"}])

    empty_rate = {"numerator": 0, "denominator": 0, "rate": None}
    assert report["first_attempt_legality"] == report["retry_recovery"] == empty_rate
    assert report["acting"]["cost_usd"] is None
    assert report["evaluator"]["cost_usd_per_request"] is None
    assert report["evaluator"]["elapsed_seconds_median"] is None
    assert report["evaluator"]["elapsed_seconds_p95"] is None


def test_attempt_cost_coverage_preserves_zero_and_links_pricing_to_model_versions():
    retry = {
        "model": "candidate", "requested_model": "alias", "elapsed_seconds": 5,
        "attempts": [
            {"input_tokens": 0, "output_tokens": 3, "cost_usd": .01, "pricing_basis": "rate card",
             "returned_model": "version-1", "provider_status": "completed"},
            {"input_tokens": 4, "cost_usd": .03, "pricing_basis": "rate card",
             "requested_model": "alias-2", "returned_model": "version-2"},
        ],
    }
    free = {"elapsed_seconds": 0, "attempts": [{"output_tokens": 0, "cost_usd": 0}]}
    complete = usage_report([retry, free])
    assert complete["cost_usd_per_request"] == pytest.approx(.02)
    assert complete["elapsed_seconds_median"] == 2.5
    assert complete["elapsed_seconds_p95"] == 4.75

    recovered = {"attempts": [{"attempt_disposition": "unknown", "cost_usd": None},
                              {"attempt_disposition": "completed", "input_tokens": 6}],
                 "elapsed_seconds": 2}
    report = usage_report(iter([retry, free, recovered, {"model": "candidate"}]))
    assert report["requests"] == 4
    assert report["requests_with_attempts"] == 3
    assert report["retried_requests"] == 2
    assert report["input_tokens"] == 10
    assert report["input_tokens_attempts_reported"] == 3
    assert report["output_tokens"] == 3
    assert report["output_tokens_attempts_reported"] == 2
    assert report["cost_usd"] == pytest.approx(.04)
    assert report["cost_usd_attempts_reported"] == 3
    assert report["requests_with_complete_cost"] == 2
    assert report["cost_usd_per_request"] is None
    assert report["elapsed_seconds_count"] == 2
    assert report["elapsed_seconds_median"] == 2.5
    assert report["provider_status_counts"] == {"completed": 1, "unrecorded": 4}
    assert report["requested_models"] == ["alias", "alias-2"]
    assert report["returned_models"] == ["version-1", "version-2"]
    assert report["pricing_basis"] == ["rate card"]
    anonymous, first, second = report["attempt_provenance"]
    assert anonymous == {
        "model": None, "requested_model": None, "returned_model": None, "pricing_basis": None,
        "attempts": 3, "cost_usd": 0, "cost_usd_attempts_reported": 1,
    }
    assert first == {
        "model": "candidate", "requested_model": "alias", "returned_model": "version-1",
        "pricing_basis": "rate card", "attempts": 1, "cost_usd": .01,
        "cost_usd_attempts_reported": 1,
    }
    assert second["requested_model"] == "alias-2"
    assert second["returned_model"] == "version-2"
    assert second["cost_usd"] == .03
    assert report["metric_metadata"]["cost_usd_per_request"]["unit"] == "USD per logical request"
