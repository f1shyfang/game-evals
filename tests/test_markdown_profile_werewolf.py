from game_evals.markdown_profile_werewolf import render


def test_renders_role_beliefs_and_keeps_unknown_estimates_blank():
    report = render("werewolf", {"forecasts": [
        {
            "role": "villager", "metric": "villager_belief", "stage": "before_discussion",
            "scored_games": 2, "eligible_games": 3,
            "scored_predictions": 3, "eligible_predictions": 5, "missing_predictions": 2,
            "brier": {"estimate": 0.2, "interval_95": [0.1, 0.3], "clusters": 2},
            "baselines": {"visible_alignment_counts": {
                "brier": {"estimate": 0.25}, "skill": {"estimate": 0.05},
            }},
        },
        {"role": "seer", "metric": "seer_checked_belief", "brier": {"estimate": 0}},
        {"role": "seer", "metric": "seer_inferred_belief", "scored_predictions": 0},
    ]})

    assert report.startswith("##### Deductive reasoning\n\n")
    assert "Lower mean binary Brier scores" in report
    assert "private alignment results" in report
    assert (
        r"| villager | — | Villager inference | Before discussion | 2 / 3 | 3 / 5 | 2 | 2 | "
        r"0.200 (\[0.100, 0.300\]) | 0.250 | 0.050 |"
    ) in report
    assert "| seer | — | Seer-checked targets | — | — | — | — | — | 0.000 | — | — |" in report
    assert "| seer | — | Seer-inferred targets | — | — | 0 / — | — | — | — | — | — |" in report


def test_renders_matched_ordering_from_saved_left_and_right_models():
    matched = {
        "left": "model-b", "right": "model-a", "cases": 2, "clusters": 2,
        "left_eligible": 3, "right_eligible": 2, "left_excluded": 1, "right_excluded": 0,
        "ordering": "unresolved",
    }
    report = render("werewolf", {
        "outcomes": [{
            "metric": "faction_win_fraction", "role": "wolf", "faction": "wolf", "partner": "peer",
            "completed_games": 2, "scheduled_games": 3, "incomplete_games": 1,
            "outcome": {"clusters": 2, "estimate": 0.5, "interval_95": [0, 1]},
        }],
        "comparisons": [
            {
                **matched, "metric": "faction_win_fraction", "role": "wolf", "faction": "wolf",
                "left_scheduled": 4, "right_scheduled": 3, "estimate": 0.25, "interval_95": [0, 0.5],
            },
            {
                **matched, "metric": "seer_inferred_belief", "role": "seer",
                "stage": "after_discussion", "left_missing": 1, "right_missing": 0,
                "estimate": -0.1, "interval_95": [-0.2, -0.01], "ordering": "right_higher",
            },
        ],
    })

    assert r"| wolf | wolf | peer | 2 / 3 | 1 | 2 | 0.500 (\[0.000, 1.000\]) |" in report
    assert (
        r"| wolf | wolf | — | 4 / 3 | model-b | model-a | 2 | 2 | 3 / 2 | 1 / 0 | "
        r"0.250 | \[0.000, 0.500\] | Unresolved |"
    ) in report
    assert "negative mean binary Brier difference favors the left model" in report
    assert (
        r"| seer | — | After discussion | Seer-inferred targets | 1 / 0 | model-b | model-a | "
        r"2 | 2 | 3 / 2 | 1 / 0 | -0.100 | \[-0.200, -0.010\] | Right higher |"
    ) in report


def test_renders_reveal_revisions_and_descriptive_observer_belief_changes():
    report = render("werewolf", {
        "comparisons": [{
            "metric": "faction_reveal_belief_revision",
            "role": "seer", "cause": "night", "public_ballot": False, "private_check": True,
            "group_before": "seer_inferred", "group_after": "seer_checked",
            "pair_coverage": {"numerator": 2, "denominator": 3},
            "target_coverage": {"numerator": 4, "denominator": 6},
            "unscheduled_pairs": 1, "scored_games": 2, "scored_deals": 2,
            "mean_brier_before": 0.25, "mean_brier_after": 0.1, "mean_brier_change": -0.15,
            "brier_change_interval_95": [-0.2, -0.1], "mean_wolf_probability_change": 0.35,
        }],
        "capabilities": {"deception": {"status": "unmeasured"}},
        "discussion": [{
            "role": "villager",
            "deception": [{
                "false_proposition": "a living wolf belongs to the village",
                "paired_beliefs": 3, "eligible_ballots": 4, "belief_before": {"estimate": 0.3},
                "belief_after": {"estimate": 0.35},
                "belief_shift": {"estimate": 0.05, "interval_95": [-0.01, 0.09], "clusters": 2},
            }, {"false_proposition": "Unscored proposition", "paired_beliefs": 0}],
        }],
    })

    assert "The interval may include a public ballot or a private seer check" in report
    assert (
        r"| seer | night | False | True | Seer-inferred | Seer-checked | 2 / 3 | 4 / 6 | 1 | 2 | 2 | "
        r"0.250 | 0.100 | -0.150 | \[-0.200, -0.100\] | 0.350 |"
    ) in report
    assert "##### Observer belief changes during discussion" in report
    assert "The model supplied the forecasts as an observer." in report
    assert "Unscored proposition" not in report
    assert (
        r"| villager | a living wolf belongs to the village | 3 / 4 | — | 2 | "
        r"0.300 | 0.350 | 0.050 (\[-0.010, 0.090\]) |"
    ) in report


def test_unmeasured_deception_and_unrelated_metrics_leave_body_empty():
    assert render("werewolf", {
        "comparisons": [{"metric": "unrelated"}],
        "discussion": [{"role": "seer", "deception": [{"paired_beliefs": 0}]}],
        "capabilities": {"deception": {"status": "unmeasured"}},
    }) == ""
