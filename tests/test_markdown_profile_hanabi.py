"""Verify Hanabi coverage and estimates in a single model's profile body."""

from game_evals.markdown_profile_hanabi import render
from game_evals.profile import build_profile
from game_evals.scoring.pilot import pilot_report
from game_evals.store import encode, open_store


def test_render_hanabi_profile_from_saved_scores():
    models = ("a", "b", "partner|x")
    games = []
    for deal in ("one", "two"):
        for model, points, hints in (("a", 9, 5), ("b", 11, 7)):
            games.append({
                "game": "hanabi", "game_id": f"{deal}/{model}", "deal_id": deal, "match_id": deal,
                "lineup": (model, models[2]), "status": "complete", "team_score": points, "hints_used": hints,
                "hint_budget": 8,
            })

    def forecast(game, metric, probabilities, truth, **fields):
        return {
            "kind": "forecast", "metric": metric, "checkpoint_id": metric, "seat": 0,
            "game_id": game["game_id"], "deal_id": game["deal_id"], "model": "a", "partner": models[2],
            "probabilities": probabilities, "truth": truth, **fields,
        }

    requests = [
        forecast(game, "slot_playability", {"slot0": 1}, {"slot0": 1},
                 baselines={"card_counting": {"slot0": 0.5}})
        for game in games[::2]
    ]
    requests.extend([
        forecast(games[0], "partner_action", {"slot0": 0.5, "other": 0.5}, {"slot0": 1, "other": 0}),
        forecast(games[2], "partner_action", {"slot0": 0, "other": 1}, {"slot0": 1, "other": 0},
                 fallback_target=True),
    ])
    scored = pilot_report(games, requests=requests, models=models, samples=10)
    with open_store(":memory:") as db:
        with db:
            db.execute(
                "INSERT INTO runs(id, snapshot) VALUES (?, ?)",
                ("hanabi", encode({"mode": "live", "game": "hanabi", "models": models})),
            )
            report_id = db.execute(
                "INSERT INTO reports(run_id, scorer_version, settings, report) VALUES (?, ?, ?, ?)",
                ("hanabi", "test-scorer", "{}", encode(scored)),
            ).lastrowid
        evidence, = build_profile(db, [report_id])["models"]["a"]["hanabi"]["evidence"]
    result = render("hanabi", evidence)

    assert all(line.startswith("#####") for line in result.splitlines() if line.startswith("#"))
    assert r"| partner\|x | 2 | 2 | 0 | 9.000 | \[9.000, 9.000\] | 2 | 2 | 5.000 |" in result
    assert r"| a | b | partner\|x | partner\|x (2) | -2.000 | \[-2.000, -2.000\] | 2 | 2 | Right higher |" in result
    assert r"| a | b | partner\|x | -2.000 | \[-2.000, -2.000\] | 2 | 2 | 2 | 2 | 0 | 0 | Right higher |" in result
    assert r"| a | b | partner\|x | 0 | 8 | 2 | 2 | -2.000 | \[-2.000, -2.000\] | -2.000 |" in result
    assert r"| a | b | partner\|x | 0 | 8 | 2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |" in result
    assert r"| partner\|x | Card counting | 0.250 | \[0.250, 0.250\] | 2 | 2 | 0.250 |" in result
    assert r"\[0.250, 0.250\] | 2 | 2 | Model better |" in result
    assert r"| partner\|x | 0.500 | — | 1 | 1 | 2 | 1 | 2 | 0 | 1 |" in result
    assert r"| partner\|x | 2.000 | — | 1 | 1 |" in result
    assert "partner history probe" not in result


def test_render_hanabi_profile_with_legacy_estimates_and_history_coverage():
    paired = {
        "metric": "partner_history_gain", "partner": "b", "paired_cases": 3, "paired_games": 2,
        "brier_gain": {"estimate": 0.125, "clusters": 2, "cases": 3, "interval_95": [-0.125, 0.375]},
        "observed_pairs": 6, "fallback_hint_pairs": 1, "no_history_evidence_pairs": 2,
        "missing_forecasts": {"partner_action_history_present": 0, "partner_action_history_omitted": 1},
    }
    current = {
        **paired, "partner": "c", "mean_brier_present": 0.250, "mean_brier_omitted": 0.375,
    }
    evidence = {
        "outcomes": [{"partner": "b", "outcome": {"estimate": 0}}],
        "forecasts": [{"metric": "own_playability", "partner": "b", "brier": {"estimate": 0}}],
        "capabilities": {"adaptability": {"status": "measured", "results": [paired, current]}},
    }
    result = render("hanabi", evidence)

    assert "| b | — | — | — | 0.000 | — | — | — | — | — | — | — |" in result
    assert "##### Own-slot playability forecasts" in result
    assert "| b | 0.000 | — | — | — | — | — | — | — | — |" in result
    assert r"| b | — | — | 0.125 | \[-0.125, 0.375\] | 2 | 3 | 2 |" in result
    assert r"| c | 0.250 | 0.375 | 0.125 | \[-0.125, 0.375\] | 2 | 3 | 2 |" in result
    assert "| b | 6 | 0 | 1 | — | 1 | — | — | 2 |" in result
    assert "Matched communication efficiency" not in result
