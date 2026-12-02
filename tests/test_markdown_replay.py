"""Exercise the Markdown renderer with current and sparse saved replay payloads."""

import json
from pathlib import Path

from game_evals.experiment import create_run
from game_evals.markdown_replay import render
from game_evals.runner import execute_run, score_run
from game_evals.scoring.replay import replay_report
from game_evals.store import open_store


FIXTURE = Path(__file__).resolve().parents[1] / "experiments" / "avalon_replay.toml"


def test_development_body_uses_stored_report_and_preserves_zero_cost():
    with open_store(":memory:") as db:
        run_id = create_run(db, FIXTURE)
        execute_run(db, run_id)
        score_run(db, run_id, {"bootstrap_samples": 20, "bootstrap_seed": 0})
        saved = db.execute("SELECT report FROM reports").fetchone()["report"]
    markdown = render(json.loads(saved))

    assert "Development split" in markdown
    assert "| gpt-5-nano | Actions only | 0.240 | — | 1 | 1 | 0 | 1 | 1 |" in markdown
    assert "| gpt-5-nano | With dialogue | Uniform | 0.240 | — | 0.000 | — | 1 | 1 | 1 |" in markdown
    assert "| gpt-5-nano | 0.000 | — | 1 | 1 | 1 |" in markdown
    assert "| gpt-5-nano | With dialogue | 1 | 1 | 0 | 1 | 1 | 0.000000 | 0.000000 |" in markdown


def test_held_out_gain_and_cost_coverage_use_saved_pairs_and_attempts():
    truth = {"A": 1, "B": 1, "C": 0, "D": 0, "E": 0}
    template = {
        "seat": "observer", "checkpoint_id": "vote", "repeat": 1, "model": "candidate",
        "split": "held_out", "truth": truth, "quest_probabilities": dict.fromkeys(truth, 0.4),
    }
    records = [
        {
            **template, "game_id": game, "condition": condition, "probabilities": probabilities,
            "attempts": attempts,
        }
        for game, condition, probabilities, attempts in (
            ("one", "actions_only", dict.fromkeys(truth, 40), ({"cost_usd": .02}, {"cost_usd": .03})),
            ("two", "actions_only", dict.fromkeys(truth, 40), ({"cost_usd": .05},)),
            ("three", "actions_only", None, ({"cost_usd": .02},)),
            ("one", "with_dialogue", {seat: value * 100 for seat, value in truth.items()}, ({},)),
            ("two", "with_dialogue", {seat: value * 100 for seat, value in truth.items()}, ()),
        )
    ]

    markdown = render(replay_report(records, models=("candidate",), samples=20))

    assert "Held-out split" in markdown
    assert r"| candidate | Actions only | 0.240 | \[0.240, 0.240\] | 2 | 3 | 1 | 2 | 2 |" in markdown
    assert "| candidate | With dialogue | Quest constraints |" in markdown
    assert r"| candidate | 0.240 | \[0.240, 0.240\] | 2 | 2 | 2 |" in markdown
    assert "| candidate | Actions only | 3 | 4 | 1 | 4 | 3 | 0.120000 | 0.060000 |" in markdown
    assert "| candidate | With dialogue | 2 | 1 | 0 | 0 | 0 | — | — |" in markdown


def test_sparse_saved_report_preserves_unknown_scores_coverage_and_intervals():
    markdown = render({
        "models": {
            "old": {
                "actions_only": {"brier": {"estimate": 0.2}, "scored_predictions": 0},
                "with_dialogue": {"brier": None, "usage": None},
            },
        },
    })

    assert "Split unavailable" in markdown
    assert "| old | Actions only | 0.200 | — | 0 | — | — | — | — |" in markdown
    score_section, usage_section = markdown.split("### Retries and cost")
    assert "| old | With dialogue | — | — | — | — | — | — | — |" in score_section
    assert "| old | — | — | — | — | — |" in markdown
    assert "| old | With dialogue | — | — | — | — | — | — | — |" in usage_section


def test_capped_report_uses_scheduled_and_shared_coverage_from_budget():
    markdown = render({
        "split": "development",
        "budget": {
            "condition": "per_attempt_output_token_cap",
            "max_output_tokens": 2048,
            "coverage_by_model": {
                "candidate": {
                    "with_dialogue": {
                        "scheduled_predictions": 5, "saved_predictions": 3, "scored_predictions": 2,
                        "unscored_predictions": 3,
                        "unscored_reason_counts": {"missing_request": 2, "cap_mismatch": 1},
                    },
                },
            },
            "matched_cases": {
                "with_dialogue": {
                    "matched_predictions": 1, "matched_cases": 1, "matched_games": 1,
                    "brier_by_model": {"candidate": {"estimate": 0.25, "interval_95": None}},
                },
            },
        },
    })

    assert "2048 per attempt" in markdown
    assert "| candidate | With dialogue | 5 | 3 | 2 | 3 | cap mismatch (1), missing request (2) |" in markdown
    assert "| candidate | With dialogue | 0.250 | — | 1 | 1 | 1 |" in markdown
