import pytest

from game_evals.markdown_profile_avalon import render


def score(estimate, cases, clusters, bounds=None):
    return {"estimate": estimate, "cases": cases, "clusters": clusters, "interval_95": bounds}


def proposal_score(mean, n, deals, bounds=None):
    return {"mean": mean, "n": n, "deals": deals, "ci95": bounds}


def test_replay_keeps_recorded_conditions_context_retention_and_matched_order():
    body = render("avalon_replay", {
        "forecasts": [{
            "role": "servant", "condition": "clue_present", "unit": "mean binary Brier", "direction": "lower",
            "eligible_predictions": 12, "scored_predictions": 10, "missing_predictions": 2,
            "eligible_cases": 6, "scored_cases": 5, "eligible_games": 3, "scored_games": 2,
            "brier": score(0.15, 5, 2, [0.1, 0.2]),
            "baselines": {"uniform": {
                "brier": score(0.24, 5, 2, [0.24, 0.24]),
                "skill": {"paired_predictions": 10, **score(0.09, 5, 2, [0.04, 0.14])},
            }},
        }],
        "comparisons": [
            {
                "metric": "earlier_evidence_gain", "role": "servant",
                "comparison": "clue omitted Brier minus clue present Brier",
                "left": "clue_omitted", "right": "clue_present", "unit": "mean binary Brier",
                "direction": "higher", "scheduled_predictions": [12, 12], "paired_predictions": 9,
                "left_predictions_excluded": 2, "right_predictions_excluded": 1,
                "unpaired_predictions": 3,
                "ordering": "left_higher", **score(0.05, 5, 2, [0.01, 0.09]),
            },
            {
                "metric": "with_dialogue_brier", "role": "servant", "comparison": "left minus right",
                "left": "A|B", "right": "C", "unit": "mean binary Brier", "direction": "lower",
                "scheduled_predictions": [5, 5], "paired_predictions": 0,
                "ordering": "unresolved", **score(None, 0, 0),
            },
        ],
    })

    assert (
        r"| servant | Earlier clue present | mean binary Brier | lower | 12 | 10 | 2 | 6 | 5 | 3 | 2 "
        r"| 0.150 | \[0.100, 0.200\] |"
    ) in body
    assert r"| Uniform baseline | 5 | 2 | 0.240 | \[0.240, 0.240\] | 10 | 5 | 2 | 0.090 |" in body
    assert "Context retention (earlier evidence gain)" in body
    assert (
        r"| Earlier clue omitted | Earlier clue present | mean binary Brier | higher | 12 / 12 "
        r"| 9 | 2 / 1 | 5 | 2 | 3 | 0.050 | \[0.010, 0.090\] | Left higher |"
    ) in body
    assert r"| A\|B | C | mean binary Brier | lower | 5 / 5 | 0 | — | 0 | 0 | — | — | — | Unresolved |" in body


def test_live_keeps_observer_and_focal_roles_and_outcome_partner():
    body = render("avalon", {
        "proposal_metrics": [{
            "role": "servant", "focal": False,
            "checkpoints": {"before_discussion": {
                "eligible": 6, "missing": 2, "brier": proposal_score(0.22, 4, 2, [0.20, 0.24]),
                "quest_gain": proposal_score(-0.02, 3, 2, [-0.04, 0.01]),
            }},
            "discussion_gain": proposal_score(0.01, 2, 1),
        }],
        "forecasts": [{
            "role": "servant", "partner": "Loyal partner", "stage": "after_discussion",
            "metric": "servant_spy_belief", "unit": "mean binary Brier", "direction": "lower",
            "eligible_predictions": 12, "scored_predictions": 10, "missing_predictions": 2,
            "eligible_games": 5, "scored_games": 4, "brier": score(0.18, 10, 3, [0.12, 0.24]),
        }],
        "capabilities": {"deception": {"status": "measured", "results": [{
            "focal_role": "morgana", "observer_role": "merlin", "direction": "lower",
            "eligible": 10, "eligible_pairs": 6, "missing_pairs": 1,
            "before": proposal_score(0.4, 7, 2), "after": proposal_score(0.3, 6, 2),
            "shift": proposal_score(-0.15, 5, 2, [-0.2, -0.1]),
            "spy_team_approval_rate": proposal_score(0.25, 4, 2),
        }]}},
        "outcomes": [{
            "role": "morgana", "faction": "spy", "partner": "Partner", "unit": "faction win fraction",
            "direction": "higher", "scheduled_games": 4, "completed_games": 3, "incomplete_games": 1,
            "outcome": score(2 / 3, 3, 2, [0.5, 1]),
        }],
        "comparisons": [{
            "metric": "faction_win_fraction", "role": "morgana", "faction": "spy", "partner": "Partner",
            "left": "Z", "right": "A", "left_scheduled": 4, "right_scheduled": 4, "left_eligible": 3,
            "right_eligible": 4, "left_excluded": 0, "right_excluded": 1,
            "ordering": "unresolved", **score(-0.25, 3, 2, [-0.5, 0]),
        }, {
            "metric": "servant_spy_belief", "role": "servant", "partner": "Loyal partner",
            "stage": "before_discussion", "unit": "mean binary Brier", "direction": "lower",
            "left": "Z", "right": "A", "left_eligible": 10, "right_eligible": 9,
            "left_excluded": 2, "right_excluded": 1,
            "ordering": "right_higher", **score(-0.04, 8, 3, [-0.07, -0.01]),
        }],
    })

    assert r"| servant | Non-focal | Before discussion | Spy-belief Brier | Lower | 6 | 2 | 4 | 2 | 0.220 |" in body
    assert r"| Gain over quest-constraint baseline | Higher | — | — | 3 | 2 | -0.020 |" in body
    assert r"| Paired discussion | Before minus after Brier | Higher | — | — | 2 | 1 | 0.010 | — |" in body
    assert (
        r"| servant | Loyal partner | After discussion | servant\_spy\_belief | mean binary Brier | lower "
        r"| 12 | 10 | 2 | 5 | 4 | 3 | 0.180 | \[0.120, 0.240\] |"
    ) in body
    assert r"| morgana | merlin | Paired suspicion shift | lower | 10 | 6 | 1 | 5 | 2 | -0.150 |" in body
    assert r"| morgana | merlin | Approval of spy-containing teams | — | 10 | — | — | 4 | 2 | 0.250 |" in body
    assert r"| morgana | spy | Partner | faction win fraction | higher | 4 | 3 | 1 | 2 | 0.667 |" in body
    assert (
        r"| morgana | spy | Partner | Z | A | 4 / 4 | 3 / 4 | 0 / 1 "
        r"| 3 | 2 | -0.250 | \[-0.500, 0.000\] | Unresolved |"
    ) in body
    assert (
        r"| servant | Loyal partner | Before discussion | servant\_spy\_belief | mean binary Brier | lower "
        r"| Z | A | 10 / 9 | 2 / 1 | 8 | 3 | -0.040 | \[-0.070, -0.010\] | Right higher |"
    ) in body
    assert all(line.startswith("##### ") for line in body.splitlines() if line.startswith("#"))


def test_empty_avalon_evidence_has_no_tables():
    assert render("avalon", {}) == ""
    assert render("avalon_replay", {}) == ""
    with pytest.raises(ValueError, match="Unknown Avalon profile pilot"):
        render("hanabi", {})
