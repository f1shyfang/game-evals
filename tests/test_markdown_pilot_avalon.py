from game_evals.markdown_pilot_avalon import render


def metric(mean, n, deals=1, ci95=None):
    return {"mean": mean, "n": n, "deals": deals, "ci95": ci95}


def test_pilot_keeps_forecast_roles_suspicion_and_ballot_metrics_identifiable():
    report = {
        "proposal_metrics": [
            {
                "model": "A|B", "role": "servant", "faction": "loyal", "focal": False,
                "checkpoints": {
                    "before_discussion": {
                        "eligible": 5, "missing": 2, "brier": metric(0.12, 3, 2, [0.1, 0.14]),
                        "uniform_brier": metric(0.24, 3, 2, [0.24, 0.24]),
                        "quest_brier": metric(0.21, 3, 2),
                        "calibration": [{
                            "range": [0.1, 0.2], "targets": 4, "mean_prediction": 0.18,
                            "observed_frequency": 0.25,
                        }],
                    },
                },
                "discussion_gain": metric(0.05, 2),
                "eligible": 5, "eligible_intentions": 5, "missing_intentions": 1,
                "missing_votes": 1, "fallback_votes": 1, "vote_switch_rate": metric(0.5, 2),
                "switch_to_approve_rate": metric(0, 1), "switch_to_reject_rate": metric(1, 1),
                "spy_team_approval_rate": metric(0.75, 4),
            },
            {
                "model": "B", "role": "merlin", "faction": "loyal", "focal": True,
                "checkpoints": {
                    "after_discussion": {"eligible": 1, "missing": 0, "brier": metric(0, 1)},
                },
            },
        ],
        "focal_spy_suspicion": [{
            "model": "B", "focal_role": "morgana", "observer_role": "servant",
            "eligible": 5, "eligible_pairs": 4, "missing_pairs": 2, "before": metric(0.4, 3),
            "after": metric(0.3, 2), "shift": metric(-0.15, 2), "spy_team_approval_rate": metric(0.5, 4),
        }],
    }

    body = render(report)
    servant, privileged = body.split("### Forecasts from roles with privileged information", 1)
    servant_row = r"| A\|B | servant | loyal | False | Before discussion | 5 | 2 | 3 | 2"
    assert servant_row in servant
    assert r"| 0.120 | \[0.100, 0.140\] | 0.240 / \[0.240, 0.240\] / 3 / 2 | 0.210 / — / 3 / 2 |" in servant
    assert "| B | merlin" not in servant
    assert "| B | merlin | loyal | True | After discussion | 1 | 0 | 1 | 1 | 0.000 | — |" in privileged
    assert r"\[0.100, 0.200\] | 4 | 0.180 | 0.250 |" in body
    assert r"| A\|B | servant | loyal | False | 2 | 1 | 0.050 | — |" in body
    assert (
        "| B | morgana | servant | 5 | 4 | 2 | 0.400 / — / 3 / 1 | 0.300 / — / 2 / 1 "
        "| -0.150 / — / 2 / 1 | 0.500 / — / 4 / 1 |"
    ) in body
    assert (
        r"| A\|B | servant | loyal | False | 5 | 5 | 1 | 1 | 1 | 0.500 / — / 2 / 1 "
        "| 0.000 / — / 1 / 1 | 1.000 / — / 1 / 1 | 0.750 / — / 4 / 1 |"
    ) in body


def test_pilot_outcomes_preserve_match_direction_and_missing_values():
    body = render({
        "win_rates": [
            {"model": "B", "role": "assassin", "faction": "spy",
             "incomplete_games": 1, "win_rate": metric(0, 2)},
            {"model": "A", "role": "servant", "faction": "loyal"},
        ],
        "paired_win_differences": [
            {"models": ["B", "A"], "role": "assassin", "faction": "spy",
             "matched_games": 4, "incomplete_pairs": 1, "difference": metric(-0.5, 3, 2, [-1, 0])},
            {"models": ["A"], "role": "servant", "faction": "loyal"},
        ],
        "proposal_metrics": [{"model": "B", "role": "servant", "checkpoints": {"before_discussion": None}}],
    })

    assert "| B | assassin | spy | 1 | 2 | 1 | 0.000 | — |" in body
    assert "| A | servant | loyal | — | — | — | — | — |" in body
    assert r"| B | A | assassin | spy | 4 | 1 | 3 | 2 | -0.500 | \[-1.000, 0.000\] |" in body
    assert "| A | — | servant | loyal | — | — | — | — | — | — |" in body
    assert "No saved ordinary-servant forecast scores." in body
    assert "No saved focal-spy suspicion scores." in body
    assert "No saved ballot scores." in body
