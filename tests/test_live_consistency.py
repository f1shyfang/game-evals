"""Check within-setup outcome variation across normalized and frozen live pilots."""

from pathlib import Path

import pytest

from game_evals.experiment import create_run
from game_evals.runner import execute_run, score_run
from game_evals.scoring.pilot import pilot_report
from game_evals.store import open_store


def hanabi(repeat, *, lineup=("a", "b"), score=14, **overrides):
    return {
        "game": "hanabi", "game_id": f"deal/{repeat}", "deal_id": "deal",
        "match_id": f"deal/repeat-{repeat}", "lineup": lineup, "repeat": repeat,
        "status": "complete" if score is not None else "incomplete",
        "team_score": score, "starting_seat": 0, "reasoning_effort": "medium",
        **overrides,
    }


def test_hanabi_consistency_preserves_ordered_lineups_and_missing_outcomes():
    games = [
        hanabi(1, score=0),
        hanabi(2, score=16),
        hanabi(3, score=None),
        hanabi(4, lineup=("b", "a"), score=24),
        hanabi(5, score=25, reasoning_effort="high"),
        hanabi(6, score=23, match_id="different-set/repeat-6"),
    ]
    game, = pilot_report(games, samples=20)["games"]
    consistency = game["outcome_consistency"]
    assert consistency["unit"] == "team points"
    assert consistency["scheduled_setups"] == 4
    assert consistency["repeated_setups"] == consistency["scored_setups"] == 1
    repeated, *singletons = consistency["setups"]
    assert repeated["match_id"] == "deal"
    assert repeated["lineup"] == ["a", "b"]
    assert repeated["scheduled_repeats"] == 3
    assert repeated["completed_repeats"] == 2
    assert repeated["incomplete_repeats"] == 1
    assert [row["outcome"] for row in repeated["repeats"]] == [0, 16, None]
    assert repeated["within_setup_range"] == 16
    assert all(row["within_setup_range"] is None for row in singletons)
    assert consistency["mean_within_setup_range"] == {
        "estimate": 16, "interval_95": None, "clusters": 1, "cases": 1,
    }


def test_faction_consistency_keeps_role_deal_and_settings_separate_from_matched_swaps():
    base = {
        "game": "werewolf", "deal_id": "deal", "focal_seat": "P1", "candidate": "a",
        "focal_role": "seer", "faction": "village", "winner": "village", "status": "complete",
        "roles": {"P1": "seer", "P2": "wolf"}, "speaking_order": ["P1", "P2"],
        "lineup": {"P1": "a", "P2": "b"}, "settings_id": {"effort": "medium", "word_limit": 40},
    }

    def game(name, repeat, **overrides):
        return {
            **base, "game_id": name, "match_id": f"set/repeat-{repeat}", "repeat": repeat,
            **overrides,
        }

    games = [
        game("left-wins", 1),
        game("left-loses", 2, match_id="set/repeat-2/repeat-2", winner="wolf",
             settings_id={"word_limit": 40, "effort": "medium"}),
        game("right-wins", 1, candidate="b", lineup={"P1": "b", "P2": "b"}),
        game("right-wins-again", 2, match_id="set/repeat-2/repeat-2",
             candidate="b", lineup={"P1": "b", "P2": "b"}),
        game("different-role", 3, focal_role="villager", roles={"P1": "villager", "P2": "wolf"}),
        game("different-deal", 4, deal_id="other-deal"),
        game("different-settings", 5, settings_id={"effort": "high", "word_limit": 40}),
        game("incomplete-other-setup", 6, deal_id="other-deal", status="incomplete", winner=None),
    ]
    report, = pilot_report(games, samples=20)["games"]
    consistency = report["outcome_consistency"]
    assert consistency["unit"] == "faction win fraction"
    assert consistency["scheduled_setups"] == 5
    assert consistency["repeated_setups"] == 3
    assert consistency["scored_setups"] == 2
    assert [setup["within_setup_range"] for setup in consistency["setups"]] == [1, 0, None, None, None]
    assert consistency["mean_within_setup_range"]["estimate"] == .5
    comparison, = report["outcomes"][0]["paired_differences"]
    assert comparison["estimate"] == -.5
    assert comparison["cases"] == 2


def test_incomplete_repeats_do_not_establish_a_range():
    report, = pilot_report([hanabi(1), hanabi(2, score=None)], samples=20)["games"]
    consistency = report["outcome_consistency"]
    assert consistency["repeated_setups"] == 1
    assert consistency["scored_setups"] == 0
    assert consistency["setups"][0]["within_setup_range"] is None
    assert consistency["mean_within_setup_range"]["estimate"] is None


@pytest.mark.parametrize(("game", "fixture", "replace", "setups"), [
    ("hanabi", "hanabi", ("deal_seeds = [11, 12]", "deal_seeds = [11]"), 9),
    ("werewolf", "werewolf", ("set_count = 7", "set_count = 1"), 3),
    ("avalon", "live_avalon", ("deal_seeds = [31, 32, 33, 34, 35, 36]", "deal_seeds = [31]"), 18),
])
def test_consistency_with_frozen_live_schedule(tmp_path, game, fixture, replace, setups):
    original = Path(__file__).resolve().parents[1] / "experiments" / f"{fixture}.toml"
    config = tmp_path / original.name
    config.write_text(original.read_text().replace(*replace).replace("repeats = 1", "repeats = 2"))
    with open_store(":memory:") as db:
        run = create_run(db, config)
        execute_run(db, run)
        report = score_run(db, run, {"bootstrap_samples": 20, "bootstrap_seed": 0})["report"]

    live, = report["games"]
    assert live["game"] == game
    consistency = live["outcome_consistency"]
    assert consistency["scheduled_setups"] == setups
    assert consistency["repeated_setups"] == consistency["scored_setups"] == setups
    assert live["scheduled_games"] == live["completed_games"] == 2 * setups
    for setup in consistency["setups"]:
        assert "/repeat-" not in setup["match_id"]
        assert [row["repeat"] for row in setup["repeats"]] == [1, 2]
        assert setup["completed_repeats"] == 2
