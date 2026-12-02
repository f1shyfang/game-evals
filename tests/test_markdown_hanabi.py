"""Render saved Hanabi tournament results without filling in missing metrics."""

import json

from game_evals.markdown_hanabi import render
from game_evals.scoring.tournament import hanabi_tournament_report


def _game(deal, first, second, score, *, repeat=1):
    return {
        "game": "hanabi",
        "game_id": f"{deal}/{first}/{second}/{repeat}",
        "deal_id": f"deal-{deal}",
        "match_id": f"deal-{deal}",
        "seed": deal,
        "starting_seat": deal % 2,
        "rules_version": "hanabi-v1",
        "hint_budget": 8,
        "hints_used": 0,
        "lineup": [first, second],
        "repeat": repeat,
        "status": "complete" if score is not None else "incomplete",
        "team_score": score,
        "bot_version": "bot-v1" if "bot-v1" in (first, second) else None,
    }


def test_renders_real_tournament_scores_with_matching_and_controls():
    games = [
        _game(deal, first, second, score)
        for deal in (1, 2)
        for first, second, score in (
            ("a", "x", 10 + deal), ("x", "a", 12 + deal),
            ("b", "x", 8 + deal), ("x", "b", 10 + deal),
            ("a", "bot-v1", 7 + deal), ("bot-v1", "a", 9 + deal),
            ("b", "bot-v1", 5 + deal), ("bot-v1", "b", 7 + deal),
        )
    ]
    games.extend((_game(3, "a", "x", None), _game(3, "x", "a", 25), _game(1, "a", "a", 0)))
    report = hanabi_tournament_report(
        games, candidates=("a", "b", "x"), fixed_field=("a", "b", "x"), current_field=("a", "x"),
        first_encounter={"development_field": ["a", "b"], "held_out_partners": ["x"]},
        model_versions={"a": ["a-snapshot"], "b": []}, samples=100, seed=11,
    )
    report["pairing_scope"] = "all"

    result = render(json.loads(json.dumps(report)))

    assert "| a | x | 3 | 2 | 1 | 11.500 | \\[11.000, 12.000\\] | 2 | 2 | 0.000 |" in result
    assert "| a | a | 1 | 1 | 0 | 0.000 | — | 1 | 1 | 0.000 | — |" in result
    assert "| a | b | 0 | 0 | 0 | — | — | 0 | 0 | — | — |" in result
    assert "| a | x | Cross-play | a → x / x → a | 3 / 3 | 2 / 3 | 14.417 | 12.500 |" in result
    assert "| a | a | Self-play | a → a | 1 | 1 | 0.000 | 0.000 | — |" in result
    assert "| a | bot-v1 | Bot control | a → bot-v1 / bot-v1 → a | 2 / 2 | 2 / 2 | 9.500 |" in result

    assert "| fixed\\_reference | a, b, x |" in result
    assert "| current | a, x |" in result
    assert "| current | a | 14.417 | 12.500 | \\[12.000, 13.000\\] | 2 | 2 | x | None | x (0) |" in result
    assert "| a | b | x | 2.000 | \\[2.000, 2.000\\] | 2 | 2 | 2 | 2 | 0 | 0 | Left higher |" in result
    assert "| a | b | x | 1 | 2.000 | \\[2.000, 2.000\\] | 2 | 2 | 3 | 2 | 1 | 0 | Left higher |" in result
    assert "| a | b | bot-v1 | x | Bot | Same direction | 2.000 |" in result
    assert "| a | b | bot-v1 | x | Model partner | Same direction | 2.000 |" in result
    assert "#### Field comparisons" in result
    assert "#### First-encounter differences by candidate seat" in result
    assert "| a, b | x |" in result
    assert "| a | x | 12.500 | \\[12.000, 13.000\\] | 2 | 2 | 0 / 1 |" in result
    assert "| Pairing scope | all |" in result
    assert "| Bootstrap seed | 11 |" in result
    assert "| deal-1 | 1 | 1 | hanabi-v1 | 8 |" in result
    assert "| a | a-snapshot |" in result


def test_sparse_saved_reports_preserve_missing_metrics_and_source_provenance():
    report = {
        "ordered_pairings": [{"lineup": ["a|dev", "b"], "outcome": {"estimate": 0, "interval_95": None}}],
        "paired_differences": [{"left": "a|dev", "right": "b", "partner": "x", "estimate": 0}],
        "deal_schedule": [{"deal_id": "deal-1", "starting_seat": 0}],
        "provenance": {
            "selection": "Prefer a completed game.",
            "overlapping_games": 1,
            "coverage": {
                "tournament": {"run_id": 8, "completed_games": 0, "pairing_scope": "bot_only"},
            },
            "games": [{
                "game_id": "fixture-1", "deal_id": "deal-1", "repeat": 1, "lineup": ["a|dev", "b"],
                "source_run_id": 6, "status": "complete",
                "available_sources": [
                    {"run_id": 6, "game_id": "fixture-1", "status": "complete"},
                    {"run_id": 8, "game_id": "fixture-2", "status": "incomplete"},
                ],
            }],
        },
    }

    result = render(report)

    assert "| a\\|dev | b | — | — | — | 0.000 | — | — | — | — | — |" in result
    assert "| a\\|dev | b | x | 0.000 | — | — | — | — | — | — | — | — |" in result
    assert "| deal-1 | — | 0 | — | — |" in result
    assert "| Selection rule | Prefer a completed game. |" in result
    assert "| Overlapping games | 1 |" in result
    assert "| tournament | 8 | — | — | bot\\_only | — | — | 0 | — | — |" in result
    assert (
        "| fixture-1 | deal-1 | 1 | a\\|dev | b | 6 | complete | "
        "Run 6, fixture-1 (complete), Run 8, fixture-2 (incomplete) |"
    ) in result
