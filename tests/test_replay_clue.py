import json
import tomllib
from pathlib import Path

import pytest

from game_evals.experiment import create_run
from game_evals.replay.schedule import resolve_schedule, validate_development_snapshot
from game_evals.profile import build_profile
from game_evals.runner import execute_run, score_run
from game_evals.scoring.replay import replay_report
from game_evals.store import open_store

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
EXAMPLE = EXPERIMENTS / "avalon_replay_clue_dev.toml"
CLUE_CONDITIONS = ("clue_omitted", "clue_present")


def test_clue_schedule_changes_only_the_selected_message():
    config = tomllib.loads(EXAMPLE.read_text())
    snapshot, rows, streams = resolve_schedule(config, EXPERIMENTS)
    ordinary_config = {key: value for key, value in config.items() if key != "clue_pairs"}
    ordinary, ordinary_rows, ordinary_streams = resolve_schedule(ordinary_config, EXPERIMENTS)
    assert snapshot["schedule"] == ordinary["schedule"]
    assert streams == ordinary_streams
    assert snapshot["request_count"] - ordinary["request_count"] == 54
    assert [row for row in rows if row["condition"] not in CLUE_CONDITIONS] == ordinary_rows

    def identity(row):
        return tuple(row[field] for field in ("game", "seat", "checkpoint", "model", "repeat"))

    by_identity = {(identity(row), row["condition"]): row for row in rows}
    provenance = {
        tuple(pair[field] for field in ("game", "seat", "checkpoint")): pair
        for pair in snapshot["clue_pairs"]
    }
    assert len(provenance) == 3
    for present in (row for row in rows if row["condition"] == "clue_present"):
        key = identity(present)
        original = by_identity[key, "with_dialogue"]
        omitted = by_identity[key, "clue_omitted"]
        pair = provenance[key[:3]]
        assert pair["game_sha256"] == snapshot["dataset"]["sha256"][present["game"]]
        assert pair["clue"] in streams[present["game"]]
        assert present["view"] == original["view"]
        assert omitted["view"] == {
            **present["view"],
            "events": [event for event in present["view"]["events"] if event != pair["clue"]],
        }
        assert len(present["view"]["events"]) - len(omitted["view"]["events"]) == 1
        assert omitted["scoring_key"] == present["scoring_key"] == original["scoring_key"]
        assert omitted["payload"] == {**present["payload"], "view": omitted["view"]}
        assert pair["clue"]["position"] < pair["event_cutoff"] == omitted["view"]["event_cutoff"]
        assert any(event["kind"] == "ballot" and event["position"] > pair["clue"]["position"]
                   for event in omitted["view"]["events"])
        assert "clue" not in omitted["view"] and "clue" not in present["view"]

    # The held-out repeat protocol still requires ordinary development settings.
    paid_ordinary = resolve_schedule({**ordinary_config, "provider": "openai"}, EXPERIMENTS)[0]
    validate_development_snapshot(paid_ordinary)
    paid_paired = resolve_schedule({**config, "provider": "openai"}, EXPERIMENTS)[0]
    with pytest.raises(ValueError, match="frozen Avalon replay protocol"):
        validate_development_snapshot(paid_paired)


@pytest.mark.parametrize(("change", "message"), [
    ({"clue_position": 13}, "public dialogue"),
    ({"clue_position": 45}, "public dialogue"),
    ({"clue_position": 47}, "public dialogue"),
    ({"seat": "player-1"}, "existing servant"),
    ({"checkpoint": "vote-999"}, "existing servant"),
    ({"game": "1aMAaW"}, "selected split"),
    ({"audit": " "}, "require audit"),
])
def test_rejects_unusable_clue_cases(change, message):
    config = tomllib.loads(EXAMPLE.read_text())
    config["clue_pairs"] = [{**config["clue_pairs"][0], **change}]
    with pytest.raises(ValueError, match=message):
        resolve_schedule(config, EXPERIMENTS)


def test_requires_distinct_clue_cases():
    config = tomllib.loads(EXAMPLE.read_text())
    config["clue_pairs"] = config["clue_pairs"][:1] * 2
    with pytest.raises(ValueError, match="Duplicate replay clue pair"):
        resolve_schedule(config, EXPERIMENTS)


def test_offline_clue_run_persists_provenance_and_scores(tmp_path):
    settings = {"bootstrap_samples": 40, "bootstrap_seed": 7}
    with open_store(tmp_path / "replay.sqlite3") as db:
        run_id = create_run(db, EXAMPLE)
        result = execute_run(db, run_id)
        assert result["status"] == "completed"
        assert result["processed"] == 1350
        saved = score_run(db, run_id, settings)
        assert saved["scorer_version"] == "avalon-replay-scorer-v8"
        report = saved["report"]
        profile = build_profile(db, [saved["report_id"]])
        snapshot = json.loads(db.execute("SELECT snapshot FROM runs WHERE id=?", (run_id,)).fetchone()[0])
    assert report["clue_pairs"] == snapshot["clue_pairs"]
    assert report["dataset_revision"] == snapshot["dataset_revision"]
    assert report["manifest_sha256"] == snapshot["manifest_sha256"]
    assert report["earlier_evidence_gain_definition"] == "clue omitted Brier minus clue present Brier"
    assert "held_out_repeat_selection" not in report
    for model in snapshot["models"]:
        results = report["models"][model]
        pilot = profile["models"][model]["avalon_replay"]
        assert pilot["capabilities"]["context retention"]["other_report_ids"] == [saved["report_id"]]
        assert pilot["capabilities"]["context retention"]["candidate_report_ids"] == []
        assert set(pilot["evidence"][0]["operating"]) >= set(CLUE_CONDITIONS)
        assert results["earlier_evidence_gain"]["paired_predictions"] == 9
        assert results["earlier_evidence_gain"]["interval_95"] == [0, 0]
        for condition in CLUE_CONDITIONS:
            arm = results[condition]
            assert arm["scored_predictions"] == 9
            assert arm["scored_games"] == 3
            assert arm["usage"]["attempts"] == 9
            assert len(arm["usage_by_game"]) == 3
            assert sum(game["usage"]["attempts"] for game in arm["usage_by_game"]) == 9
            assert arm["brier"]["estimate"] == pytest.approx(0.24)


def test_clue_gain_uses_complete_repeats_and_resamples_whole_games():
    truth = {"A": 1, "B": 1, "C": 0, "D": 0, "E": 0}
    uniform = dict.fromkeys(truth, 40)
    perfect = {seat: value * 100 for seat, value in truth.items()}
    opposite = {"A": 0, "B": 0, "C": 100, "D": 100, "E": 0}
    rows = []
    for game, seat, repeat, omitted, present in (
        ("first", "one", 1, opposite, perfect),
        ("first", "one", 2, uniform, None),
        ("first", "one", 3, None, uniform),
        ("first", "two", 1, opposite, perfect),
        ("second", "one", 1, perfect, uniform),
        ("third", "one", 1, None, None),
    ):
        for condition, prediction in zip(CLUE_CONDITIONS, (omitted, present)):
            rows.append({
                "game_id": game, "seat": seat, "checkpoint_id": "vote", "repeat": repeat,
                "split": "held_out", "model": "model", "condition": condition,
                "probabilities": prediction, "truth": truth,
                "quest_probabilities": truth,
            })
    result = replay_report(rows, models=["model"], samples=200, seed=7)["models"]["model"]
    gain = result["earlier_evidence_gain"]
    assert gain["direction"] == "higher"
    assert gain["estimate"] == pytest.approx((0.8 - 0.24) / 2)
    assert gain["interval_95"] == pytest.approx([-0.24, 0.8])
    assert gain["paired_brier"] == pytest.approx({"clue_omitted": 0.4, "clue_present": 0.12})
    assert gain["eligible_games"] == 3 and gain["clusters"] == 2
    assert gain["eligible_cases"] == 4 and gain["cases"] == 3
    assert gain["eligible_predictions"] == 6 and gain["paired_predictions"] == 3
    assert gain["scheduled_predictions"] == [6, 6] and gain["unpaired_predictions"] == 3
    assert gain["left_predictions_excluded"] == gain["right_predictions_excluded"] == 1
    for condition in CLUE_CONDITIONS:
        arm = result[condition]
        assert arm["missing_predictions"] == 2
        assert arm["baselines"]["uniform"]["brier"]["estimate"] == pytest.approx(0.24)
        assert arm["baselines"]["quest_constraints"]["brier"]["estimate"] == 0
