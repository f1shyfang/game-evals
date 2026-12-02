import pytest

from game_evals.replay.reader import CLUE_OMITTED, CLUE_PRESENT
from game_evals.scoring.replay import PUBLIC_ACTIONS, WITH_DIALOGUE, replay_report

TRUTH = {"A": 1, "B": 1, "C": 0, "D": 0, "E": 0}
VALID = dict.fromkeys(TRUTH, 40)


def prediction(game, repeat, probabilities, attempts=(), *, model="one", condition=PUBLIC_ACTIONS):
    return {
        "game_id": game, "seat": "observer", "checkpoint_id": "vote", "repeat": repeat,
        "model": model, "condition": condition, "split": "held_out",
        "truth": TRUTH, "probabilities": probabilities, "attempts": attempts,
    }


def test_replay_usage_partitions_attempts_by_game_model_and_condition():
    retry = (
        {"input_tokens": 3, "output_tokens": 1, "cost_usd": .01, "validation": "invalid_forecast"},
        {"input_tokens": 5, "output_tokens": 2, "cost_usd": .02},
    )
    failed = ({"input_tokens": 2, "output_tokens": 4, "cost_usd": .03},)
    free = ({"input_tokens": 0, "output_tokens": 0, "cost_usd": 0},)
    records = [
        prediction("later", 1, VALID, free),
        prediction("earlier", 1, VALID, retry),
        prediction("earlier", 2, {}, failed),
        prediction("earlier", 3, VALID, free),
        prediction("earlier", 1, VALID, free, model="two"),
        prediction("earlier", 1, VALID, free, condition=WITH_DIALOGUE),
        prediction("earlier", 1, VALID, free, condition=CLUE_OMITTED),
        prediction("earlier", 1, VALID, retry, condition=CLUE_PRESENT),
        {**prediction("development", 1, VALID, retry), "split": "development"},
        prediction("excluded-model", 1, VALID, retry, model="three"),
    ]
    report = replay_report(records, models=("one", "two"), samples=20)
    model = report["models"]["one"]
    actions = model[PUBLIC_ACTIONS]
    early, late = actions["usage_by_game"]
    assert [early["game_id"], late["game_id"]] == ["earlier", "later"]
    coverage_fields = ("eligible_predictions", "scored_predictions", "missing_predictions")
    assert [early[field] for field in coverage_fields] == [3, 2, 1]
    assert [late[field] for field in coverage_fields] == [1, 1, 0]
    usage = early["usage"]
    assert usage["requests"] == 3
    assert usage["attempts"] == 4
    assert usage["retried_requests"] == usage["invalid_forecast_requests"] == 1
    assert usage["input_tokens"] == 10
    assert usage["output_tokens"] == 7
    assert usage["cost_usd"] == pytest.approx(.06)
    assert usage["cost_usd_per_request"] == pytest.approx(.02)
    assert usage["cost_usd_per_scored_prediction"] == pytest.approx(.03)
    assert usage["cost_usd_per_scored_prediction_denominator"] == 2
    assert late["usage"]["cost_usd_per_scored_prediction"] == 0
    assert late["usage"]["input_tokens"] == late["usage"]["output_tokens"] == 0
    for field in ("requests", "attempts", "input_tokens", "output_tokens", "cost_usd"):
        assert actions["usage"][field] == pytest.approx(usage[field] + late["usage"][field])
    assert actions["usage"]["cost_usd_per_scored_prediction"] == pytest.approx(.02)
    assert actions["usage"]["cost_usd_per_scored_prediction_denominator"] == 3
    for arm in (model[WITH_DIALOGUE], model[CLUE_OMITTED], report["models"]["two"][PUBLIC_ACTIONS]):
        assert arm["usage_by_game"][0]["usage"]["attempts"] == 1
    assert model[CLUE_PRESENT]["usage_by_game"][0]["usage"]["attempts"] == 2
    assert "usage_by_game" not in model["earlier_evidence_gain"]


def test_replay_usage_exposes_unknown_cost_and_requests_without_attempts():
    report = replay_report([
        prediction("partial", 1, VALID, (
            {"attempt_disposition": "unknown"},
            {"input_tokens": 0, "cost_usd": 0},
        )),
        prediction("partial", 2, None),
        prediction("complete", 1, VALID, ({"cost_usd": .04},)),
        prediction("no-score", 1, {}, ({"cost_usd": .02},)),
        prediction("unattempted", 1, None),
    ], models=("one",), samples=20)["models"]["one"]
    actions = report[PUBLIC_ACTIONS]
    complete, no_score, partial, unattempted = actions["usage_by_game"]
    assert complete["usage"]["cost_usd_per_scored_prediction"] == .04
    known = no_score["usage"]
    assert known["requests_with_complete_cost"] == 1
    assert known["cost_usd"] == .02
    assert known["cost_usd_per_scored_prediction_denominator"] == 0
    assert known["cost_usd_per_scored_prediction"] is None
    partial_usage = partial["usage"]
    assert partial_usage["cost_usd"] == 0
    assert partial_usage["attempts_without_recorded_cost"] == 1
    assert partial_usage["requests_without_attempts"] == 1
    assert partial_usage["requests_without_complete_cost"] == 2
    assert partial_usage["cost_usd_per_scored_prediction_denominator"] == 1
    assert partial_usage["cost_usd_per_scored_prediction"] is None
    assert unattempted["usage"]["cost_usd"] is None
    assert unattempted["usage"]["requests_without_attempts"] == 1
    assert actions["usage"]["cost_usd"] == pytest.approx(.06)
    assert actions["usage"]["cost_usd_per_scored_prediction"] is None
    assert report[WITH_DIALOGUE]["usage_by_game"] == []


def test_replay_usage_rejects_duplicate_logical_predictions():
    row = prediction("game", 1, VALID, ({"cost_usd": .01},))
    with pytest.raises(ValueError, match="duplicate scoring record"):
        replay_report([row, dict(row)], models=("one",), samples=20)
