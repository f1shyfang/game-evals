from game_evals.markdown_pilot_werewolf import render


def test_renders_role_beliefs_and_faction_outcomes_with_saved_uncertainty():
    forecast = {
        "model": "candidate-a",
        "role": "seer",
        "eligible_predictions": 4,
        "scored_predictions": 3,
        "missing_predictions": 1,
        "brier": {"estimate": 0.04, "interval_95": [0.02, 0.06], "clusters": 2},
        "baselines": {"visible_alignment_counts": {
            "brier": {"estimate": 0.0},
            "skill": {"estimate": -0.04},
        }},
    }
    pair = {
        "left": "candidate-a", "right": "candidate-b", "cases": 2, "clusters": 1,
        "left_eligible": 3, "right_eligible": 2, "left_excluded": 1, "right_excluded": 0,
        "estimate": -0.15, "interval_95": None, "ordering": "unresolved",
    }
    report = render({
        "games": [{
            "game": "werewolf",
            "scheduled_games": 2, "completed_games": 1, "incomplete_games": 1,
            "forecasts": [
                {**forecast, "metric": "seer_checked_belief"},
                {**forecast, "metric": "seer_inferred_belief", "brier": None, "baselines": None},
                {**forecast, "role": "villager", "metric": "villager_belief"},
            ],
            "outcomes": [{
                "role": "seer", "faction": "village",
                "candidates": {
                    "candidate-a": {
                        "scheduled_games": 1, "completed_games": 1, "incomplete_games": 0,
                        "outcome": {"estimate": 0.0, "clusters": 1},
                    },
                },
                "paired_differences": [{**pair, "cases": 0, "estimate": None}],
            }],
        }],
        "matched_beliefs": [{
            **pair, "role": "seer", "stage": "after_discussion", "metric": "seer_inferred_belief",
            "left_missing": 1, "right_missing": 0,
        }],
        "probe_coverage": [{
            "model": "candidate-a", "role": "seer", "stage": "before_discussion", "task": "belief",
            "coverage": {"numerator": 0, "denominator": 1}, "missing_forecasts": 1,
        }],
    })

    assert "| 2 | 1 | 1 |" in report
    assert "| seer | village | candidate-a | 1 | 1 | 0 | 1 | 0.000 | — |" in report
    assert "Matched role swaps for faction outcomes" in report
    assert r"| Seer-checked targets | — | 3 / 4 | 1 | 2 | 0.040 (\[0.020, 0.060\]) | 0.000 | -0.040 |" in report
    assert "| seer | Seer-inferred targets | — | 3 / 4 | 1 | — | — | — | — |" in report
    assert "| villager | Villager inference |" in report
    assert "| seer | Before discussion | belief | 0 / 1 | 1 |" in report
    assert "| After discussion | Seer-inferred targets | 1 / 0 | candidate-a | candidate-b |" in report
    assert "| 2 | 1 | 3 / 2 | 1 / 0 | -0.150 | — | Unresolved |" in report


def test_renders_runoff_records_and_reveal_pairs_with_seer_knowledge():
    report = render({
        "games": [{
            "game": "werewolf",
            "discussion": [{
                "model": "model|a", "role": "seer",
                "eligible_ballots": 4, "recorded_intentions": 3, "recorded_ballots": 4,
                "fallback_ballots": 1, "forced_runoff_switches": 1, "voluntary_runoff_switches": 0,
                "advocacy_coverage": {
                    "eligible_ballots": 3, "scored_ballots": 1, "missing_intentions": 1,
                    "missing_ballots": 0, "fallback_ballots": 1, "target_unavailable_ballots": 1,
                },
                "switched_to_advocated_choice": {
                    "numerator": 1, "denominator": 1, "rate": 1.0,
                    "matched_deal_estimate": {"estimate": 1.0, "interval_95": None},
                },
                "deception": [{
                    "false_proposition": "a living wolf belongs to the village",
                    "eligible_ballots": 4, "paired_beliefs": 2, "belief_before": {"estimate": 0.1},
                    "belief_after": {"estimate": 0.2}, "belief_shift": {"estimate": 0.1, "clusters": 1},
                }],
            }],
        }],
        "reveal_revisions": {"by_model_role": [{
            "model": "model|a", "role": "seer", "cause": "night", "public_ballot": False,
            "private_check": True, "group_before": "seer_inferred", "group_after": "seer_checked",
            "pair_coverage": {"numerator": 1, "denominator": 2},
            "target_coverage": {"numerator": 2, "denominator": 3},
            "unscheduled_pairs": 1, "scored_games": 1, "scored_deals": 1,
            "mean_brier_before": 0.2, "mean_brier_after": 0.0, "mean_brier_change": -0.2,
            "brier_change_interval_95": None, "mean_wolf_probability_change": 0.3,
        }]},
        "game_results": [{
            "game_id": "game-a", "focal_role": "seer", "winner": "wolf", "faction_win": False,
            "decisions": [{
                "decision_id": "day-1:runoff", "seat": "P3", "model": "model|a", "role": "seer",
                "focal": True, "candidates": ["P1", "P2"], "intention": "P1", "vote": "P2",
                "fallback_vote": False, "changed_from_intention": True, "prior_vote": "P4",
                "prior_vote_fallback": False, "runoff_switch": "forced", "prespecified_advocated_choice": "P4",
                "discussion_shifts": {
                    "P1": {"wolf_probability_before": 0.0, "wolf_probability_after": 0.1},
                    "P2": {"wolf_probability_before": None, "wolf_probability_after": 0.2},
                },
            }],
        }],
    })

    assert "| seer | wolf | False |" in report
    assert r"| model\|a | seer | 4 | 3 | 4 | 1 | 1 | 0 |" in report
    assert r"| model\|a | seer | 3 | 1 | 1 | 0 | 1 | 1 |" in report
    assert "| Switched to target | 1 / 1 | 1.000 | 1.000 |" in report
    assert "| a living wolf belongs to the village | 2 / 4 | 1 | 0.100 | 0.200 | 0.100 |" in report
    assert "| night | False | True | Seer-inferred | Seer-checked | 1 / 2 | 2 / 3 |" in report
    assert "| 0.200 | 0.000 | -0.200 | — | 0.300 |" in report
    assert "| P1, P2 | P1 | P2 | False | True | P4 | False | forced | P4 |" in report
    assert "P1 0.000 → 0.100, P2 — → 0.200" in report


def test_older_payload_with_missing_fields_keeps_coverage_unknown():
    report = render({
        "games": [{
            "game": "werewolf",
            "scheduled_games": 1,
            "discussion": [{"model": "older-model", "role": "wolf", "recorded_ballots": 0}],
        }],
        "game_results": [{"game_id": "pending-game", "winner": None}],
    })

    assert "| 1 | — | — |" in report
    assert "| older-model | wolf | — | — | 0 | — | — | — |" in report
    assert "No saved role-specific belief scores." in report
    assert "No saved matched belief comparisons." in report
    assert "No saved reveal revision summary." in report
    assert "## Paired belief and ballot records" not in report
    assert "0.000" not in report
