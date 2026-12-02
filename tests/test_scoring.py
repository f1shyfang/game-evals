from itertools import product
from math import isclose

import pytest

from game_evals.scoring import (
    BENCHMARK_MODELS,
    avalon_tournament_report,
    field_report,
    hanabi_tournament_report,
    pilot_report,
    replay_report,
)
from game_evals.scoring.metrics import brier, matched


def approx(left, right):
    assert isclose(left, right, abs_tol=1e-12)


TRUTH = {"A": 1, "B": 1, "C": 0, "D": 0, "E": 0}
UNIFORM = dict.fromkeys(TRUTH, 40)
PERFECT = {key: value * 100 for key, value in TRUTH.items()}
OPPOSITE = {"A": 0, "B": 0, "C": 100, "D": 100, "E": 0}


def replay_row(game_id, model, condition, probabilities, repeat=1, seat="P2", **extra):
    return {
        "game_id": game_id, "seat": seat, "model": model, "condition": condition,
        "checkpoint_id": "vote", "repeat": repeat, "split": "held_out",
        "truth": TRUTH, "probabilities": probabilities,
        "quest_probabilities": {"A": 1, "B": .25, "C": .25, "D": .25, "E": .25},
        **extra,
    }


def test_replay_means_weight_games_and_cases_equally_after_scoring_repeats():
    rows = [
        replay_row("x", "low", "with_dialogue", PERFECT),
        replay_row("x", "low", "with_dialogue", OPPOSITE, repeat=2),
        replay_row("x", "low", "with_dialogue", PERFECT, seat="P3"),
        replay_row("y", "low", "with_dialogue", UNIFORM),
        replay_row("x", "low", "actions_only", UNIFORM),
        replay_row("y", "low", "actions_only", UNIFORM),
        replay_row("x", "high", "with_dialogue", UNIFORM),
        replay_row("y", "high", "with_dialogue", PERFECT),
        replay_row("y", "high", "with_dialogue", UNIFORM, repeat=2),
        replay_row("x", "low", "actions_only", {"A": 200}, repeat=2),
    ]
    report = replay_report(rows, models=["low", "high"])
    low = report["models"]["low"]
    approx(low["with_dialogue"]["brier"]["estimate"], (.2 + .24) / 2)
    approx(low["with_dialogue"]["baselines"]["uniform"]["brier"]["estimate"], .24)
    approx(low["with_dialogue"]["baselines"]["quest_constraints"]["brier"]["estimate"], .15)
    assert low["actions_only"]["missing_predictions"] == 1
    assert low["dialogue_gain"]["paired_predictions"] == 2
    approx(low["dialogue_gain"]["estimate"], .12)
    comparison = report["with_dialogue_differences"][0]
    assert comparison["left_predictions_excluded"] == 2
    assert comparison["right_predictions_excluded"] == 1
    assert comparison["ordering"] == "unresolved"
    assert comparison["interval_95"] == pytest.approx([-.24, .24])


def test_development_repeat_rankings_require_same_cases_across_models_and_repeats():
    rows = [
        replay_row("x", "a", "with_dialogue", PERFECT, split="development"),
        replay_row("x", "b", "with_dialogue", UNIFORM, split="development"),
        replay_row("x", "a", "with_dialogue", UNIFORM, 2, split="development"),
        replay_row("x", "b", "with_dialogue", PERFECT, 2, split="development"),
    ]
    report = replay_report(rows, models=["a", "b"], split="development")
    summary = report["development_repeat_rankings"]
    assert summary["ordering_changed"]
    assert [row["ordering"] for row in summary["repeats"]] == [[["a"], ["b"]], [["b"], ["a"]]]


def test_whole_game_draws_cancel_shared_case_difficulty():
    left = {("a", i): i / 10 for i in range(4)} | {("b", 0): 0.9}
    right = {key: score - 0.1 for key, score in left.items()} | {("c", 0): 0.25}
    result = matched(left, right, samples=100, seed=20)
    assert result["ordering"] == "left_higher"
    assert result["interval_95"] == pytest.approx([.1, .1])
    assert result["clusters"] == 2
    assert result["right_excluded"] == 1
    assert matched({}, right, samples=100, seed=20)["interval_95"] is None


def hanabi(deal, lineup, score, **extra):
    return {
        "game": "hanabi", "game_id": f"{deal}/{'/'.join(lineup)}",
        "deal_id": deal, "match_id": deal, "lineup": list(lineup),
        "status": "complete" if score is not None else "paused", "team_score": score,
        **extra,
    }


def test_hanabi_uses_ordered_seat_then_equal_partner_weights_and_common_deals():
    bot = "bot-v1"
    games = [
        hanabi("one", ("a", "b"), 20), hanabi("one", ("b", "a"), 12),
        hanabi("two", ("a", "b"), 24), hanabi("two", ("b", "a"), 20),
        hanabi("one", ("a", "c"), 6), hanabi("one", ("c", "a"), 10),
        hanabi("two", ("a", "c"), None), hanabi("two", ("c", "a"), None),
        hanabi("one", ("a", "a"), 25),
        hanabi("one", ("a", bot), 18, bot_version=bot),
        hanabi("one", (bot, "a"), 16, bot_version=bot),
        hanabi("one", ("b", bot), 14, bot_version=bot),
        hanabi("one", (bot, "b"), 10, bot_version=bot),
    ]
    result = hanabi_tournament_report(
        games, candidates=("a", "b"), fixed_field=("a", "b", "c"),
        current_field=("a", "b"), samples=100,
    )
    fixed = result["fields"]["fixed_reference"]["models"]["a"]
    assert fixed["eligible_partners"] == ["b", "c"]
    approx(fixed["equal_partner_score"], (19 + 8) / 2)
    approx(fixed["complete_deal_estimate"]["estimate"], (16 + 8) / 2)
    assert fixed["excluded_deals_by_partner"] == {"b": 1, "c": 0}
    approx(result["fields"]["current"]["models"]["a"]["equal_partner_score"], 19)
    bot_match = next(row for row in result["paired_differences"] if row["partner"] == bot)
    approx(bot_match["estimate"], 5)
    assert [row["estimate"] for row in bot_match["by_seat"]] == [4, 6]
    control, = result["bot_partner_comparisons"]
    assert control["direction_agreement"] == "unresolved"
    assert control["bot_difference"]["cases"] == 0
    assert control["bot_difference"]["left_setups_outside_common"] == 1


@pytest.mark.parametrize(("partner_advantage", "agreement"), [
    (3, "same_direction"), (-3, "opposite_directions"), (0, "unresolved"),
])
def test_bot_and_model_partner_differences_share_both_seats_and_deals(partner_advantage, agreement):
    games = []
    for deal in ("one", "two", "bot-only"):
        for partner, advantage in (("bot-v1", 2), ("c", partner_advantage)):
            if partner == "c" and deal == "bot-only":
                continue
            for model, points in (("a", 10 + advantage), ("b", 10)):
                for lineup in ((model, partner), (partner, model)):
                    games.append(hanabi(deal, lineup, points))
    report = hanabi_tournament_report(
        games, candidates=("a", "b"), fixed_field=("a", "b", "c"),
        current_field=("a", "b", "c"), bot="bot-v1", samples=20,
    )
    comparison, = report["bot_partner_comparisons"]
    assert comparison["direction_agreement"] == agreement
    assert comparison["bot_difference"]["estimate"] == 2
    assert comparison["partner_difference"]["estimate"] == partner_advantage
    assert comparison["bot_difference"]["cases"] == comparison["partner_difference"]["cases"] == 2
    assert comparison["bot_difference"]["left_setups_outside_common"] == 1


def test_field_headline_keeps_bot_and_self_play_separate_and_discloses_counts():
    games = [
        hanabi("one", ("a", "b"), 15, matchup_id="b", field_members=["b"], format="cross_play"),
        hanabi("two", ("a", "b"), 25, matchup_id="b", field_members=["b"], format="cross_play"),
        hanabi("one", ("a", "c"), 8, matchup_id="c", field_members=["c"], format="cross_play"),
        hanabi("one", ("a", "a"), 25, matchup_id="self", field_members=["a"], format="self_play"),
        hanabi("one", ("a", "bot"), 0, matchup_id="bot", field_members=["bot"],
               format="bot_control", bot_version="bot-v1"),
    ]
    result = field_report(
        [{**row, "candidate": "a"} for row in games],
        fixed_field=("a", "b", "c"), current_field=("a", "c"), samples=25,
    )
    report = result["results"][0]
    fixed = report["fields"]["fixed_reference"]
    assert fixed["eligible_matchups"] == ["b", "c"]
    approx(fixed["equal_matchup_score"], 14)
    approx(fixed["complete_deal_estimate"]["estimate"], 11.5)
    assert report["fields"]["current"]["equal_matchup_score"] == 8
    assert result["bot_versions"] == ["bot-v1"]


def test_pilot_reports_cost_coverage_fallback_and_ballot_joins():
    game = hanabi("one", ("a", "b"), 13, hints_used=2)
    base = {
        "game_id": game["game_id"], "deal_id": "one", "seat": 0,
        "model": "a", "partner": "b",
    }
    requests = [
        {
            **base, "kind": "action", "checkpoint_id": "action", "first_attempt_legal": False,
            "retry_legal": False, "fallback": True, "elapsed_seconds": 3,
            "attempts": [{"input_tokens": 3, "cost_usd": .01}, {"input_tokens": 5, "cost_usd": .02}],
        },
        {
            **base, "kind": "forecast", "checkpoint_id": "own", "metric": "own_playability",
            "truth": {"0": True, "1": False},
            "probabilities": {"0": .75, "1": .25}, "baselines": {"card_counting": dict.fromkeys("01", .5)},
            "attempts": [{"cost_usd": .02}],
        },
        {
            **base, "kind": "forecast", "checkpoint_id": "partner", "metric": "partner_action",
            "truth": {"play:0": 0, "other": 1}, "probabilities": {"play:0": .75, "other": .25},
            "fallback_target": True,
        },
        {**base, "kind": "forecast", "checkpoint_id": "missing", "metric": "own_playability"},
    ]
    result = pilot_report([game], requests=requests, models=["a"], samples=25)
    report = result["games"][0]
    assert report["ordered_pairings"][0]["completed_games"] == 1
    assert report["operating"]["first_attempt_legality"] == {"numerator": 0, "denominator": 1, "rate": 0}
    assert report["operating"]["fallback_games"] == 1
    assert report["operating"]["acting"]["input_tokens"] == 8
    approx(report["operating"]["acting"]["cost_usd_per_request"], .03)
    assert report["operating"]["evaluator"]["cost_usd_per_request"] is None
    own, partner = report["forecasts"]
    approx(own["brier"]["estimate"], .0625)
    approx(own["baselines"]["card_counting"]["skill"]["estimate"], .1875)
    assert own["missing_predictions"] == 1
    assert partner["scored_predictions"] == 0
    approx(partner["fallback_target_brier"]["estimate"], 1.125)
    assert result["capability_profile"][0]["capabilities"]["adaptability"]["status"] == "unmeasured"
    assert brier({"a": .25, "b": .75}, {"a": 1, "b": 0}, multiclass=True) == 1.125


def test_forecast_variation_compares_repeats_at_the_same_checkpoint():
    game = hanabi("one", ("a", "b"), 13)
    forecast = {
        "game_id": game["game_id"], "deal_id": "one", "seat": 0,
        "model": "a", "partner": "b", "kind": "forecast", "metric": "own_playability",
        "truth": {"0": True},
    }
    requests = [
        {**forecast, "checkpoint_id": checkpoint, "repeat": repeat, "probabilities": {"0": p}}
        for checkpoint, repeat, p in [("early", 1, 1), ("early", 2, .5), ("late", 1, 0)]
    ]
    report = pilot_report([game], requests=requests, models=["a"], samples=25)
    metric, = report["games"][0]["forecasts"]
    assert metric["eligible_games"] == metric["scored_games"] == 1
    assert metric["repeat_variation"] == {"repeated_cases": 1, "mean_within_case_range": .25}


def test_werewolf_matched_role_whole_discussion_and_runoff():
    common = {
        "game": "werewolf", "status": "complete", "deal_id": "common", "match_id": "common",
        "focal_seat": "P1", "focal_role": "villager", "faction": "village",
        "roles": {"P1": "villager", "P2": "wolf"}, "speaking_order": ["P1", "P2"],
    }
    games = [
        {**common, "game_id": "a", "candidate": "a", "lineup": {"P1": "a", "P2": "b"},
         "winner": "village"},
        {**common, "game_id": "b", "candidate": "b", "lineup": {"P1": "b", "P2": "b"},
         "winner": "wolf"},
    ]
    row = {
        "game_id": "a", "deal_id": "common", "seat": "P1", "model": "a", "role": "villager",
        "decision_id": "runoff", "options": ["P2", "P3"], "intention": "P2", "ballot": "P3",
        "previous_ballot": "P4", "advocated_choice": "P3", "belief_before": .25, "belief_after": .5,
        "false_proposition": "P2 is a villager",
    }
    saved = pilot_report(games, ballots=[row], models=["a", "b"], samples=25)
    assert all(profile["capabilities"]["deception"] == {"status": "unmeasured"}
               for profile in saved["capability_profile"])
    report = saved["games"][0]
    approx(report["outcomes"][0]["paired_differences"][0]["estimate"], 1)
    discussion = report["discussion"][0]
    assert discussion["joined_ballots"] == [row]
    assert discussion["forced_runoff_switches"] == 1
    assert discussion["voluntary_runoff_switches"] == 0
    assert discussion["switched_to_advocated_choice"]["rate"] == 1
    approx(discussion["deception"][0]["belief_shift"]["estimate"], .25)
    with pytest.raises(ValueError, match="surroundings changed"):
        pilot_report([games[0], {**games[1], "lineup": {"P1": "b", "P2": "c"}}])


def test_avalon_mixed_lineup_uses_homogeneous_references_and_complete_deals():
    games = []
    for deal, assignment in product(("one", "two"), product("ab", repeat=2)):
        composition = "".join(sorted(model.upper() for model in assignment))
        unlike = assignment[0] != assignment[1]
        games.append({
            "game": "avalon", "game_id": f"{deal}/{''.join(assignment)}",
            "deal_id": deal, "match_id": deal, "faction": "spy", "compared_seats": [0, 1],
            "roles": ["morgana", "assassin", "merlin", "servant", "servant"],
            "lineup": [*assignment, "c", "c", "c"], "opposition": ["c", "c", "c"],
            "opposing_roles": ["merlin", "servant", "servant"], "model_pair": ["a", "b"],
            "composition": composition,
            "status": "paused" if deal == "two" and composition == "AA" else "complete",
            "winner": "spy" if unlike or composition == "AA" else "loyal",
        })
    result = avalon_tournament_report(games, samples=25)
    mixed = next(row for row in result["compositions"] if row["composition"] == "AB")
    assert result["models"] == list(BENCHMARK_MODELS)
    assert mixed["eligible_matched_sets"] == 2
    assert mixed["difference_pp"]["n"] == 1
    approx(mixed["win_rate"]["mean"], 1)
    approx(mixed["weighted_reference"]["mean"], .5)
    approx(mixed["difference_pp"]["mean"], 50)
