import pytest

from game_evals.scoring.hanabi_history import (
    PARTNER_ACTION_HISTORY_OMITTED as OMITTED,
    PARTNER_ACTION_HISTORY_PRESENT as PRESENT,
    hanabi_history_report,
)


PERFECT = {"play:0": 1, "other": 0}
WRONG = {"play:0": 0, "other": 1}


def forecast(metric, *, game_id="game-1", seat=0, target_turn=4, repeat=1, **fields):
    return {
        "game_id": game_id,
        "seat": seat,
        "target_turn": target_turn,
        "repeat": repeat,
        "model": "observer",
        "partner": "partner",
        "checkpoint_id": f"turn:{target_turn}:{metric}",
        "metric": metric,
        "history_evidence": [{"hint_turn": 1, "response_turn": 2}],
        "truth": PERFECT,
        "probabilities": PERFECT if metric == PRESENT else WRONG,
        **fields,
    }


def report(records, games=()):
    rows = hanabi_history_report(games, records, samples=100, seed=1)["by_model_partner"]
    return {(row["model"], row["partner"]): row for row in rows}


def test_brier_gain_uses_matched_pairs_and_bootstraps_whole_deals():
    games = [
        {"game_id": "game-1", "deal_id": "deal-1"},
        {"game_id": "game-2", "deal_id": "deal-1"},
        {"game_id": "game-3", "deal_id": "deal-2"},
    ]
    records = [
        forecast(PRESENT), forecast(OMITTED),
        forecast(PRESENT, repeat=2), forecast(OMITTED, repeat=2),
        forecast(PRESENT, game_id="game-2"), forecast(OMITTED, game_id="game-2"),
        forecast(PRESENT, game_id="game-3", probabilities=WRONG),
        forecast(OMITTED, game_id="game-3", probabilities=PERFECT),
        forecast(PRESENT, game_id="game-3", seat=1, partner="another-partner"),
        forecast(OMITTED, game_id="game-3", seat=1, partner="another-partner"),
        forecast(PRESENT, game_id="game-2", seat=1, model="another-observer"),
        forecast(OMITTED, game_id="game-2", seat=1, model="another-observer"),
    ]
    results = report(records, games)
    row = results["observer", "partner"]
    assert row["paired_games"] == 3
    assert row["paired_cases"] == 4
    assert row["brier_gain"] == {
        "estimate": 1.0, "interval_95": [-2.0, 2.0], "clusters": 2, "cases": 4,
    }
    assert results["observer", "another-partner"]["brier_gain"]["estimate"] == 2.0
    assert results["another-observer", "partner"]["paired_cases"] == 1


@pytest.mark.parametrize("different", [
    {"game_id": "game-2"}, {"seat": 1}, {"target_turn": 6}, {"repeat": 2},
])
def test_incomplete_arms_do_not_pair_across_game_seat_turn_or_repeat(different):
    row = report([
        forecast(PRESENT), forecast(OMITTED, **different),
        forecast("partner_action", **different),
    ])["observer", "partner"]
    assert row["observed_pairs"] == 2
    assert row["paired_cases"] == 0
    assert row["missing_forecasts"] == {PRESENT: 1, OMITTED: 1}
    assert row["brier_gain"]["estimate"] is None


def test_exclusions_preserve_coverage_for_missing_and_engine_authored_evidence():
    records = [
        forecast(PRESENT), forecast(OMITTED),
        forecast(PRESENT, target_turn=6, probabilities=None), forecast(OMITTED, target_turn=6),
        forecast(PRESENT, target_turn=8, truth=None), forecast(OMITTED, target_turn=8, truth=None),
        forecast(PRESENT, target_turn=10), forecast(OMITTED, target_turn=10, fallback_target=True),
        forecast(PRESENT, target_turn=12, history_fallback=True), forecast(OMITTED, target_turn=12),
        forecast(PRESENT, target_turn=14), forecast(OMITTED, target_turn=14, fallback_hint=True),
        forecast(PRESENT, target_turn=16, history_evidence=[]),
        forecast(OMITTED, target_turn=16, history_evidence=[]),
    ]
    row = report(records)["observer", "partner"]
    assert row["observed_pairs"] == 7
    assert row["paired_cases"] == 1
    assert row["missing_forecasts"] == {PRESENT: 1, OMITTED: 0}
    assert row["missing_target_pairs"] == 1
    assert row["fallback_target_pairs"] == 1
    assert row["history_fallback_pairs"] == 1
    assert row["fallback_hint_pairs"] == 1
    assert row["no_history_evidence_pairs"] == 1
    assert row["mean_brier_present"] == 0
    assert row["mean_brier_omitted"] == 2
    assert row["brier_gain"] == {"estimate": 2.0, "interval_95": None, "clusters": 1, "cases": 1}


@pytest.mark.parametrize(("fields", "message"), [
    ({"truth": WRONG}, "targets or ground truth"),
    ({"truth": {"play:1": 1, "other": 0}}, "targets or ground truth"),
    ({"probabilities": {"play:1": 1, "other": 0}}, "same nonempty targets"),
    ({"history_evidence": [{"hint_turn": 0, "response_turn": 1}]}, "earlier evidence"),
])
def test_rejects_inconsistent_matched_forecasts(fields, message):
    with pytest.raises(ValueError, match=message):
        report([forecast(PRESENT), forecast(OMITTED, **fields)])


def test_rejects_duplicate_arms_and_ignores_ordinary_forecasts():
    ordinary = forecast("partner_action")
    del ordinary["target_turn"]
    assert report([ordinary]) == {}
    with pytest.raises(ValueError, match="duplicate scoring record"):
        report([forecast(PRESENT), forecast(PRESENT, checkpoint_id="different")])
