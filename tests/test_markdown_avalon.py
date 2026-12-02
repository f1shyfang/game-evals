from itertools import product

from game_evals.markdown_avalon import render
from game_evals.scoring.tournament import avalon_tournament_report


def test_composition_report_displays_raw_rates_and_complete_matched_references():
    games = []
    for deal, assignment in product(("one", "two"), product("ab", repeat=2)):
        composition = "".join(sorted(model.upper() for model in assignment))
        games.append({
            "game": "avalon", "game_id": f"{deal}/{''.join(assignment)}",
            "deal_id": deal, "match_id": deal, "faction": "spy", "compared_seats": [0, 1],
            "roles": ["morgana", "assassin", "merlin", "servant", "servant"],
            "lineup": [*assignment, "c", "c", "c"], "opposition": ["c", "c", "c"],
            "opposing_roles": ["merlin", "servant", "servant"], "model_pair": ["a", "b"],
            "composition": composition,
            "status": "paused" if deal == "two" and composition == "AA" else "complete",
            "winner": "loyal" if composition == "BB" or deal == "two" else "spy",
        })
    report = avalon_tournament_report(games, samples=25)

    markdown = render(report)

    assert "No saved field scores." in markdown
    opposition = "c (merlin), c (servant), c (servant)"
    assert f"| AA | a / b | {opposition} | 2 | 1 | 1 | 1 | 1.000 | — |" in markdown
    assert f"| AB | a / b | {opposition} | 4 | 4 | 0 | 2 | 0.500 | " in markdown
    assert (
        f"| AB | a / b | {opposition} | 2 | 1 | 1 | 1 | "
        "1.000 (—) | 1.000 (—) | 0.000 (—) | 0.500 (—) | 50.000 (—) |"
    ) in markdown
    assert "No saved role-prediction scores." in markdown


def test_field_scores_distinguish_coverage_intervals_and_self_play():
    cell = {
        "partners": [{"role": "percival", "model": "left|right"}],
        "opposition": [{"role": "assassin", "model": "a"}],
        "scheduled_games": 3, "completed_games": 2, "game_ids": ["one", "two", "three"],
        "win_rate": {"mean": 0.5, "deals": 2, "ci95": [0, 1]},
    }
    report = {
        "fields": {
            "fixed_reference": {"members": ["left|right", "a", "missing"], "unscheduled_members": ["missing"]},
            "current": {"members": ["candidate", "left|right", "a"], "unscheduled_members": []},
        },
        "field_scores": [{
            "model": "candidate", "faction": "loyal", "role": "merlin",
            "fields": {
                "fixed_reference": {
                    "candidate_in_field": False, "eligible_matchups": 1,
                    "matchups_missing_completed_games": 0, "matchups": [cell],
                },
                "current": {
                    "candidate_in_field": True, "eligible_matchups": 1,
                    "matchups_missing_completed_games": 0, "matchups": [cell],
                    "equal_matchup_score": 0.5, "equal_matchup_ci95": [0, 1],
                    "complete_deal_estimate": {"clusters": 1, "estimate": 1, "interval_95": None},
                },
            },
            "self_play": [{
                "partners": [{"role": "percival", "model": "candidate"}],
                "opposition": [{"role": "assassin", "model": "candidate"}],
                "scheduled_games": 1, "completed_games": 0, "game_ids": ["self"],
                "win_rate": {"mean": None, "deals": 0, "ci95": None},
            }],
        }],
    }

    markdown = render(report)

    assert r"| fixed\_reference | left\|right, a, missing | missing |" in markdown
    assert r"| current | candidate, left\|right, a | None |" in markdown
    assert (
        r"| fixed\_reference | candidate | loyal | merlin | False | 1 | 0 | — | — | — | — | — |"
    ) in markdown
    assert (
        r"| current | candidate | loyal | merlin | True | 1 | 0 | 0.500 | \[0.000, 1.000\] | 1 | 1.000 | — |"
    ) in markdown
    assert r"left\|right (percival) | a (assassin) | 3 | 2 | 2 | 0.500 | \[0.000, 1.000\] | one, two, three" in markdown
    assert (
        "| candidate | loyal | merlin | candidate (percival) | candidate (assassin) | 1 | 0 | 0 | — | — | self |"
    ) in markdown


def test_role_predictions_show_checkpoint_coverage_and_paired_counts():
    report = {
        "matchup_proposal_metrics": [{
            "compared_faction": "loyal", "composition": "AAB", "models": ["a", "b"],
            "opposition": [{"role": "assassin", "model": "c"}],
            "observer_metrics": [{
                "model": "b", "role": "servant", "scheduled_games": 4,
                "checkpoints": {
                    "before_discussion": {
                        "status": "measured", "eligible_games": 3, "scored_games": 2,
                        "eligible": 8, "missing": 3,
                        "brier": {"mean": 0.25, "ci95": [0.2, 0.3], "n": 5, "deals": 2},
                        "uniform_brier": {"mean": 0.25},
                    },
                    "after_discussion": {
                        "status": "unmeasured", "eligible_games": 2, "scored_games": 0,
                        "eligible": 4, "missing": 4, "brier": {"mean": None, "n": 0, "deals": 0},
                    },
                },
                "discussion_gain": {"n": 0, "deals": 0, "mean": None},
            }],
        }],
    }

    markdown = render(report)

    prefix = "| AAB | a / b | c (assassin) | b | servant | 4 | "
    assert (
        prefix + r"before\_discussion | measured | 3 | 2 | 8 | 5 | 3 | 2 | "
        r"0.250 (\[0.200, 0.300\]) | 0.250 (—) | — |"
    ) in markdown
    assert prefix + r"after\_discussion | unmeasured | 2 | 0 | 4 | 0 | 4 | 0 | — | — | — |" in markdown
    assert prefix + "0 | 0 | — |" in markdown


def test_scheduled_game_and_version_provenance_use_saved_data():
    markdown = render({
        "bootstrap": {"unit": "deal", "samples": 25, "seed": 0},
        "field_bootstrap": {"minimum_stratum_deals_per_matchup": 2},
        "model_versions": {"a": ["a-2026"], "b": []},
        "bot_versions": [],
        "deal_schedule": [{
            "game_id": "game", "deal_id": "deal", "match_id": "match", "seed": 17,
            "lineup": ["a", "a", "b", "b", "a"],
            "roles": ["merlin", "percival", "servant", "assassin", "morgana"],
            "compared_seats": [3, 4], "speaking_order": [0, 1, 2, 3, 4],
        }],
        "game_results": [{
            "game_id": "game", "faction": "spy", "composition": "AB", "status": "incomplete",
        }],
    })

    assert "| Bot versions | None |" in markdown
    assert "| Bootstrap seed | 0 |" in markdown
    assert "| Minimum stratum deals per field matchup | 2 |" in markdown
    assert "| a | a-2026 |" in markdown
    assert (
        "| game | deal | match | — | 17 | spy | AB | 0 a (merlin), 1 a (percival), "
        "2 b (servant), 3 b (assassin), 4 a (morgana) | 3, 4 | 0, 1, 2, 3, 4 | incomplete | — |"
    ) in markdown
