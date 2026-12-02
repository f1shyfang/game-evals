"""Render saved Hanabi pilot results and preserve missing measures."""

import json

from game_evals.markdown_pilot_hanabi import render
from game_evals.scoring.pilot import pilot_report


def _game(deal, lineup, score, hints):
    return {
        "game": "hanabi", "game_id": f"{deal}/{'/'.join(lineup)}", "deal_id": deal,
        "match_id": deal, "lineup": lineup, "status": "complete" if score is not None else "incomplete",
        "team_score": score, "hints_used": hints, "hint_budget": 8,
    }


def _forecast(game, task, probabilities, truth, **extra):
    model, partner = game["lineup"]
    return {
        "game_id": game["game_id"], "deal_id": game["deal_id"], "seat": 0, "model": model,
        "partner": partner, "checkpoint_id": task, "kind": "forecast", "metric": task,
        "probabilities": probabilities, "truth": truth, **extra,
    }


def test_hanabi_pilot_outcomes_and_forecasts_from_scorer():
    games = [
        _game(deal, lineup, score, hints)
        for deal in ("one", "two")
        for lineup, score, hints in (
            (("a", "x"), 10, 7), (("x", "a"), 15, 5), (("b", "x"), 9, 5), (("x", "b"), 11, 7),
        )
    ]
    games.extend((_game("three", ("a", "x"), None, None), _game("one", ("a", "a"), 0, 0)))
    requests = [
        _forecast(
            game, "slot_playability", {"slot0": 1}, {"slot0": 1},
            baselines={"card_counting": {"slot0": 0.5}},
        )
        for game in (games[0], games[4])
    ]
    requests.extend([
        _forecast(games[0], "partner_action", {"slot0": 0.5, "other": 0.5}, {"slot0": 1, "other": 0}),
        _forecast(
            games[4], "partner_action", {"slot0": 0, "other": 1}, {"slot0": 1, "other": 0},
            fallback_target=True,
        ),
    ])
    saved = pilot_report(games, requests=requests, models=("a", "b", "x"), samples=40)
    result = render(json.loads(json.dumps(saved)))

    assert "| 10 | 9 | 1 |" in result
    assert r"| a | x | 3 | 2 | 1 | 10.000 | \[10.000, 10.000\] | 2 | 2 | 7.000 | \[7.000, 7.000\] | 2 | 2 |" in result
    assert "| a | a | 1 | 1 | 0 | 0.000 | — | 1 | 1 | 0.000 | — | 1 | 1 |" in result
    assert "| x | a | 2 | 2 | 0 | 15.000 |" in result
    assert r"| a | b | x | x (4) | 2.500 | \[2.500, 2.500\] | 2 | 4 | Left higher |" in result
    assert r"| a | b | x | 0 | 8 | 2 | 2 | 1.000 | \[1.000, 1.000\] | 2.000 | \[2.000, 2.000\] |" in result
    assert r"| a | b | x | 1 | 8 | 2 | 2 | 4.000 | \[4.000, 4.000\] | -2.000 | \[-2.000, -2.000\] |" in result
    assert "| a | b | x | 0 | 8 | 3 | 2 | 2 | 1 | 0 | 0 | 0 | 0 |" in result
    assert "### Partner-action forecasts" in result
    assert "| a | x | 0.500 | — | 1 | 1 | 2 | 1 | 2 | 0 | 1 |" in result
    assert "| a | x | 2.000 | — | 1 | 1 |" in result
    assert "### Own-slot playability forecasts" in result
    assert r"| a | x | Card counting | 0.250 | \[0.250, 0.250\] | 2 | 2 | 0.250 | \[0.250, 0.250\] | 2 | 2 |" in result
    assert "Partner history probe" not in result


def test_history_forecasts_display_each_condition_and_their_saved_gain():
    paired = {
        "model": "a", "partner": "b", "mean_brier_present": 0.125, "mean_brier_omitted": 0.375,
        "brier_gain": {"estimate": 0.25, "interval_95": [0.125, 0.375], "clusters": 2, "cases": 3},
        "paired_cases": 3, "paired_games": 2, "observed_pairs": 6,
        "missing_forecasts": {"partner_action_history_present": 1, "partner_action_history_omitted": 0},
        "missing_target_pairs": 1, "fallback_hint_pairs": 0, "fallback_target_pairs": 1,
        "history_fallback_pairs": 2, "no_history_evidence_pairs": 1,
    }
    older = {
        "model": "b", "partner": "a", "paired_cases": 1,
        "brier_gain": {"estimate": 0.0, "interval_95": None, "clusters": 1, "cases": 1},
    }
    result = render({
        "games": [{"game": "hanabi", "partner_history": {"by_model_partner": [paired, older]}}],
    })

    assert "### Partner history probe" in result
    assert r"| a | b | 0.125 | 0.375 | 0.250 | \[0.125, 0.375\] | 2 | 3 | 2 |" in result
    assert "| a | b | 6 | 1 | 0 | 1 | 0 | 1 | 2 | 1 |" in result
    assert "| b | a | — | — | 0.000 | — | 1 | 1 | — |" in result


def test_legacy_hanabi_report_with_unordered_outcomes_and_own_playability_alias():
    result = render({"games": [{
        "game": "hanabi",
        "outcomes": [{"partner": "b", "candidates": {"a": {"outcome": {"estimate": 0}}}}],
        "forecasts": [{"metric": "own_playability", "model": "a", "partner": "b", "brier": {"estimate": 0}}],
    }]})

    assert "Ordered pairing estimates are unavailable" in result
    assert "Saved outcomes by candidate and partner" in result
    assert "| a | b | — | — | — | 0.000 | — | — | — | — | — | — | — |" in result
    assert "### Own-slot playability forecasts" in result
    assert "| a | b | 0.000 | — | — | — | — | — | — | — | — |" in result
    assert "Forecast baselines" not in result
