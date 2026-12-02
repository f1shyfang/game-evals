"""Paired team scores and observed hint use in Hanabi reports."""

from game_evals.scoring import hanabi_tournament_report, pilot_report


def hanabi(deal, candidate, score, hints, *, partner="partner", seat=0, repeat=1, budget=8):
    lineup = (candidate, partner) if seat == 0 else (partner, candidate)
    return {
        "game": "hanabi", "game_id": f"{deal}/{'/'.join(lineup)}/repeat-{repeat}",
        "deal_id": deal, "match_id": f"{deal}/repeat-{repeat}", "repeat": repeat,
        "lineup": lineup, "team_score": score, "hints_used": hints, "hint_budget": budget,
        "status": "complete" if score is not None else "incomplete",
    }


def test_paired_estimates_use_the_same_complete_cases_and_resample_whole_deals():
    games = [
        hanabi("one", "a", 16, 13), hanabi("one", "b", 12, 9),
        hanabi("one", "a", 10, 9, repeat=2), hanabi("one", "b", 12, 11, repeat=2),
        hanabi("two", "a", 4, 0), hanabi("two", "b", 0, 3),
        hanabi("missing-hints", "a", 25, None), hanabi("missing-hints", "b", 0, 6),
        hanabi("unfinished", "a", 25, 12), hanabi("unfinished", "b", None, 9),
        hanabi("left-only", "a", 21, 17), hanabi("right-only", "b", 21, 17),
    ]
    report = pilot_report(games, models=("a", "b"), samples=200, seed=5)
    comparison, = report["games"][0]["communication_efficiency"]
    assert (comparison["left"], comparison["right"], comparison["partner"]) == ("a", "b", "partner")
    assert comparison["left_scheduled"] == comparison["right_scheduled"] == 6
    assert comparison["left_unmatched_cases"] == comparison["right_unmatched_cases"] == 1
    assert comparison["matched_scheduled_cases"] == 5
    assert comparison["incomplete_cases"] == comparison["missing_hints_cases"] == 1
    assert comparison["paired_cases"] == 3
    assert comparison["team_score_difference"] == {
        "cases": 3, "clusters": 2, "estimate": 2.5, "interval_95": [1, 4],
    }
    assert comparison["hints_used_difference"] == {
        "cases": 3, "clusters": 2, "estimate": -1, "interval_95": [-3, 1],
    }
    assert comparison["hints_direction"] == "descriptive"
    for model_profile in report["capability_profile"]:
        assert model_profile["capabilities"]["communication efficiency"] == {
            "status": "measured", "results": [comparison],
        }


def test_mismatched_controls_and_unknown_budgets_have_no_paired_estimate():
    games = [
        hanabi("budget", "a", 12, 2), hanabi("budget", "b", 10, 4, budget=5),
        hanabi("seat", "a", 12, 2), hanabi("seat", "b", 10, 4, seat=1),
        hanabi("repeat", "a", 12, 2), hanabi("repeat", "b", 10, 4, repeat=2),
        hanabi("partner", "a", 12, 2), hanabi("partner", "b", 10, 4, partner="other"),
        hanabi("legacy", "a", 12, 2, budget=None), hanabi("legacy", "b", 10, 4, budget=None),
    ]
    report = pilot_report(games, models=("a", "b"), samples=20)
    comparisons = {
        (row["partner"], row["hint_budget"], row["candidate_seat"]): row
        for row in report["games"][0]["communication_efficiency"]
    }
    assert comparisons.keys() == {
        ("partner", 8, 0), ("partner", 5, 0), ("partner", 8, 1), ("other", 8, 0),
        ("partner", None, 0),
    }
    legacy = comparisons["partner", None, 0]
    assert legacy["matched_scheduled_cases"] == legacy["unknown_hint_budget_cases"] == 1
    main = comparisons["partner", 8, 0]
    assert main["left_unmatched_cases"] == 4
    assert main["right_unmatched_cases"] == 1
    for comparison in comparisons.values():
        assert comparison["paired_cases"] == 0
        assert comparison["team_score_difference"]["estimate"] is None
        assert comparison["hints_used_difference"]["estimate"] is None
    for model_profile in report["capability_profile"]:
        assert model_profile["capabilities"]["communication efficiency"]["status"] == "unmeasured"


def test_tournament_reports_both_seats_with_a_fixed_bot_partner():
    games = [
        hanabi("one", "a", 18, 14, partner="bot"), hanabi("one", "b", 15, 12, partner="bot"),
        hanabi("one", "a", 14, 8, partner="bot", seat=1),
        hanabi("one", "b", 15, 10, partner="bot", seat=1),
    ]
    report = hanabi_tournament_report(
        games, candidates=("a", "b"), fixed_field=("a", "b"), bot="bot", samples=20,
    )
    comparisons = report["measurements"]["games"][0]["communication_efficiency"]
    assert [(row["partner"], row["candidate_seat"]) for row in comparisons] == [("bot", 0), ("bot", 1)]
    assert [row["team_score_difference"]["estimate"] for row in comparisons] == [3, -1]
    assert [row["hints_used_difference"]["estimate"] for row in comparisons] == [2, -2]
    assert all(row["paired_cases"] == 1 and row["hints_used_difference"]["interval_95"] is None
               for row in comparisons)
