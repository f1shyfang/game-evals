from game_evals.markdown_operating import render_operating


def test_operating_preserves_denominators_and_partial_price_coverage():
    stats = {
        "first_attempt_legality": {"denominator": 4, "numerator": 2, "rate": 0.5},
        "first_attempt_legality_observed": 3, "retry_legality_observed": 0,
        "retry_recovery": {"denominator": 1, "numerator": 0, "rate": 0.0},
        "fallback_actions": 1, "fallback_games": 1,
        "acting": {
            "requests": 4, "requests_with_attempts": 3, "attempts": 4, "retried_requests": 1,
            "requests_with_complete_cost": 2, "cost_usd_attempts_reported": 2, "cost_usd": 0.05,
            "cost_usd_per_request": None, "pricing_basis": ["frozen"], "returned_models": ["returned"],
        },
        "evaluator": {"requests": 2, "attempts": 3, "retried_requests": 1, "invalid_forecast_requests": 1},
    }
    report = {"shared": {"games": [{
        "game": "hanabi", "operating": stats,
        "operating_by_model": [{"model": "A", "partner": "B", **stats}],
    }]}}
    text = render_operating(report, "hanabi")
    assert "| All seats | — | — | 4 | 3 | 2 | 0.500 | 1 | 0 | 0 | 0.000 | 1 | 1 |" in text
    assert "| A | — | B | acting | 4 | 3 | 4 | 1 | — | returned |" in text
    assert "| A | — | B | evaluator | 2 | — | 3 | 1 | 1 | — |" in text
    assert "| A | — | B | acting | 2 | 2 | 0.050000 | — | frozen |" in text


def test_operating_sparse_legacy_report():
    assert "unavailable" in render_operating({}, "avalon")
    text = render_operating({"operating": {"fallback_actions": 0}}, "avalon")
    assert "| 0 | — |" in text
    assert "Inference cost" not in text
