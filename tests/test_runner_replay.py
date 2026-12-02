"""Verify the CLI fixture and durable, single-sample attempt behavior."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from game_evals.experiment import create_run
from game_evals.providers import ModelResult, OfflineAdapter
from game_evals.repeat_export import export_repeat_selection
from game_evals.runner import execute_run, score_run
from game_evals.store import open_store

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "experiments" / "avalon_replay.toml"


def cli(database, *arguments):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-m", "game_evals", "--db", str(database), *arguments],
        env=env, cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def test_recorded_acceptance_via_cli(tmp_path):
    database = tmp_path / "run.sqlite3"
    started = cli(database, "run", str(FIXTURE), "--stop-after", "1")
    run_id = started["run_id"]
    assert started["status"] == "interrupted"
    assert started["processed"] == started["pending"] == 1
    selection = [run_id, "--game", "1aKReQ", "--seat", "player-2", "--checkpoint", "vote-9"]
    conditions = cli(database, "inspect", *selection)["checkpoints"][0]["conditions"]
    assert set(conditions) == {"actions_only", "with_dialogue"}
    actions, dialogue = conditions["actions_only"], conditions["with_dialogue"]
    assert actions["view"]["event_cutoff"] == dialogue["view"]["event_cutoff"] == 9
    assert actions["view"]["proposal"] == dialogue["view"]["proposal"]
    assert actions["view"]["proposal"]["position"] == 2
    assert [event["position"] for event in actions["view"]["events"]] == [2]
    assert [event["position"] for event in dialogue["view"]["events"]] == list(range(2, 9))
    assert len(actions["attempts"]) == 1
    assert dialogue["attempts"] == []
    partial = cli(database, "score", run_id, "--bootstrap-samples", "20")
    pending = partial["report"]["models"]["gpt-5-nano"]["with_dialogue"]["usage_by_game"][0]
    assert pending["missing_predictions"] == pending["usage"]["requests_without_attempts"] == 1
    assert pending["usage"]["cost_usd"] is None
    for condition in conditions.values():
        payload = json.loads(condition["request"]["input"][0]["content"])
        assert payload["view"] == condition["view"]
        assert "roles" not in payload["view"]
        assert "scoring_key" not in payload

    resumed = cli(database, "resume", run_id)
    assert resumed["status"] == "completed"
    assert resumed["processed"] == 1
    assert cli(database, "resume", run_id)["processed"] == 0
    with open_store(database) as db:
        events = json.loads(db.execute("SELECT events FROM replay_games").fetchone()[0])
        relevant = {event["position"]: event for event in events if event["position"] in (8, 9)}
        assert relevant[8]["turn"] == relevant[9]["turn"]
        assert relevant[9]["kind"] == "ballot"

    for samples in (20, 40):
        report = cli(database, "score", run_id, "--bootstrap-samples", str(samples))
        assert report["settings"]["bootstrap_samples"] == samples
        model = report["report"]["models"]["gpt-5-nano"]
        for condition in conditions:
            assert model[condition]["brier"]["estimate"] == pytest.approx(0.24)
            assert model[condition]["usage"]["attempts"] == 1
            game, = model[condition]["usage_by_game"]
            assert game["game_id"] == "1aKReQ"
            assert game["scored_predictions"] == 1
            assert game["usage"] == model[condition]["usage"]
            assert game["usage"]["cost_usd_per_scored_prediction"] == 0
    inspected = cli(database, "inspect", *selection)
    assert [item["id"] for item in inspected["reports"]] == [1, 2, 3]
    assert {item["scorer_version"] for item in inspected["reports"]} == {"avalon-replay-scorer-v7"}


def test_unknown_in_flight_attempt_is_preserved_and_retried(tmp_path):
    class Interrupt:
        def dispatch(self, request):
            raise KeyboardInterrupt

    database = tmp_path / "unknown.sqlite3"
    with open_store(database) as db:
        run_id = create_run(db, FIXTURE)
        with pytest.raises(KeyboardInterrupt):
            execute_run(db, run_id, adapter=Interrupt())
        assert db.execute("SELECT status FROM attempts").fetchone()[0] == "dispatching"
    with open_store(database) as db:
        assert execute_run(db, run_id)["processed"] == 2
        attempts = db.execute("SELECT request_id, status FROM attempts ORDER BY id").fetchall()
        assert [row["status"] for row in attempts] == ["unknown", "completed", "completed"]
        assert attempts[0]["request_id"] == attempts[1]["request_id"]
        assert attempts[1]["request_id"] != attempts[2]["request_id"]
        report = score_run(db, run_id, {"bootstrap_samples": 20, "bootstrap_seed": 0})["report"]
        game, = report["models"]["gpt-5-nano"]["actions_only"]["usage_by_game"]
        assert game["scored_predictions"] == 1
        assert game["usage"]["attempts"] == 2
        assert game["usage"]["cost_usd"] == 0
        assert game["usage"]["attempts_without_recorded_cost"] == 1
        assert game["usage"]["cost_usd_per_scored_prediction"] is None


def test_invalid_forecast_gets_one_correction_and_remains_missing():
    class Invalid(OfflineAdapter):
        def dispatch(self, request):
            return ModelResult("completed", "{}")

    with open_store(":memory:") as db:
        run_id = create_run(db, FIXTURE)
        assert execute_run(db, run_id, adapter=Invalid(), stop_after=1)["processed"] == 1
        attempts = db.execute("SELECT * FROM attempts ORDER BY number").fetchall()
        assert [row["status"] for row in attempts] == ["invalid", "invalid"]
        first, second = [json.loads(row["request"]) for row in attempts]
        assert second["input"][:-1] == first["input"]
        assert "exactly once" in second["input"][-1]["content"]
        assert db.execute("SELECT status FROM requests ORDER BY id").fetchone()[0] == "missing"


def test_responses_adapter_captures_usage_and_exact_body_without_network():
    from types import SimpleNamespace

    from game_evals.providers import OpenAIAdapter, model_request, usage_cost

    usage = {
        "input_tokens": 140, "input_tokens_details": {"cached_tokens": 100},
        "output_tokens": 20, "output_tokens_details": {"reasoning_tokens": 10},
    }
    request = model_request(
        "example-snapshot",
        {"task": "spy_beliefs", "view": {"seat": "P2"}, "offline_example": {}},
        reasoning_effort="medium", provider="openai",
    )

    def send(**body):
        assert body == request
        assert body["reasoning"] == {"effort": "medium"} and body["store"] is False
        assert "offline_example" not in json.loads(body["input"][0]["content"])
        return SimpleNamespace(
            usage=SimpleNamespace(model_dump=lambda **_: usage),
            status="completed", model="returned-snapshot", id="response-id", output_text="{}",
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=send))
    result = OpenAIAdapter(timeout=120, client=client).dispatch(request)
    assert result.status == result.provider_status == "completed"
    assert result.usage == usage
    assert result.returned_model == "returned-snapshot"
    assert result.provider_id == "response-id"
    assert usage_cost(result, {
        "input_per_million": 2, "cached_input_per_million": 1, "output_per_million": 3,
    }) == pytest.approx(240 / 1_000_000)


@pytest.mark.parametrize(("usage", "cached_rate", "expected"), [
    ({"input_tokens": 5}, 1, None),
    ({"output_tokens": 2}, 1, None),
    ({"input_tokens": 5, "output_tokens": 2}, 1, None),
    ({"input_tokens": 5, "output_tokens": 2, "input_tokens_details": {"cached_tokens": 6}}, 1, None),
    ({"input_tokens": 5, "output_tokens": 2}, 2, 16 / 1_000_000),
    ({"input_tokens": 0, "output_tokens": 0}, 1, 0),
])
def test_attempt_cost_requires_counters_used_by_the_rate_card(usage, cached_rate, expected):
    from game_evals.providers import token_cost

    prices = {"input_per_million": 2, "cached_input_per_million": cached_rate, "output_per_million": 3}
    assert token_cost(usage, prices) == expected


def test_rescoring_partial_usage_does_not_count_an_old_zero_as_complete():
    from game_evals.runner import attempt_metrics

    with open_store(":memory:") as db:
        run = create_run(db, FIXTURE)
        execute_run(db, run, stop_after=1)
        row = db.execute("SELECT * FROM requests WHERE status='completed'").fetchone()
        with db:
            db.execute("UPDATE attempts SET result=json_remove(result, '$.usage.output_tokens')")
        snapshot = {
            "provider": "openai",
            "pricing": {"basis": "fixture", "models": {
                row["model"]: {"input_per_million": 2, "output_per_million": 3},
            }},
        }
        attempt, = attempt_metrics(db, row, snapshot)["attempts"]
        assert attempt["cost_usd"] is None
        assert attempt["input_tokens"] == 0


def test_scored_development_run_exports_valid_held_out_settings_without_network(tmp_path, monkeypatch):
    from game_evals.runner import get_snapshot

    class FakePaidProvider:
        def dispatch(self, request):
            content = json.loads(request["input"][0]["content"])
            assert request["reasoning"]["effort"] == "medium"
            assert "offline_example" not in content
            return ModelResult(
                "completed", json.dumps(dict.fromkeys(content["view"]["targets"], 40)),
                returned_model=request["model"],
            )

    development = ROOT / "experiments" / "avalon_replay_dev.toml"
    held_out = ROOT / "experiments" / "avalon_replay_held_out.toml"
    config = tmp_path / held_out.name
    config.write_text(held_out.read_text().replace(
        "../data/avalon/manifest.json", str(ROOT / "data" / "avalon" / "manifest.json"),
    ))
    path = tmp_path / "avalon_replay_repeat_selection.json"
    database = tmp_path / "runs" / "replay.sqlite3"
    settings = {"bootstrap_samples": 20, "bootstrap_seed": 0}
    with open_store(database) as db:
        development_id = create_run(db, development)
        unfinished_report = score_run(db, development_id, settings)["report_id"]
        snapshot = get_snapshot(db, development_id)
        result = execute_run(db, development_id, adapter=FakePaidProvider())
        assert result["processed"] == snapshot["request_count"]
        scored = score_run(db, development_id, settings)
        report_id = scored["report_id"]
        decision = scored["report"]["held_out_repeat_selection"]
        assert decision["repeats"] == 3
        assert decision["development_run_id"] == development_id
        assert decision["missing_development_predictions"] == 0
        with pytest.raises(ValueError, match="no eligible saved development repeat selection"):
            export_repeat_selection(db, unfinished_report, path)
        assert not path.exists()

        def fail_to_flush(_descriptor):
            raise OSError("test write failure")

        with monkeypatch.context() as patch:
            patch.setattr("game_evals.repeat_export.os.fsync", fail_to_flush)
            with pytest.raises(OSError, match="test write failure"):
                export_repeat_selection(db, report_id, path)
        assert set(tmp_path.iterdir()) == {config, database.parent}

        result = cli(database, "export-repeat-selection", str(report_id), str(path))
        assert result == {"report_id": report_id, "run_id": development_id, "path": str(path), "repeats": 3}
        assert json.loads(path.read_text()) == decision
        original_modified = path.stat().st_mtime_ns
        assert export_repeat_selection(db, report_id, path) == result
        assert path.stat().st_mtime_ns == original_modified
        for legacy_version in ("avalon-replay-scorer-v1", "avalon-replay-scorer-v3", "avalon-replay-scorer-v5"):
            legacy_id = db.execute(
                """INSERT INTO reports(run_id, scorer_version, settings, report)
                   SELECT run_id, ?, settings, report FROM reports WHERE id=?""",
                (legacy_version, report_id),
            ).lastrowid
            assert export_repeat_selection(db, legacy_id, path) == {**result, "report_id": legacy_id}

        frozen = get_snapshot(db, create_run(db, config))
        assert frozen["repeat_decision"] == decision
        assert len(frozen["games"]) == 15

        conflicting = json.dumps({**decision, "development_run_id": "other-run"})
        path.write_text(conflicting)
        with pytest.raises(ValueError, match="conflicting repeat selection"):
            export_repeat_selection(db, report_id, path)
        assert path.read_text() == conflicting
        assert set(tmp_path.iterdir()) == {config, database.parent, path}


def test_export_requires_an_eligible_saved_report(tmp_path):
    path = tmp_path / "selection.json"
    with open_store(":memory:") as db:
        with pytest.raises(ValueError, match="Unknown report 1"):
            export_repeat_selection(db, 1, path)
        fixture = create_run(db, FIXTURE)
        execute_run(db, fixture, adapter=OfflineAdapter())
        report = score_run(db, fixture, {"bootstrap_samples": 20, "bootstrap_seed": 0})
        with pytest.raises(ValueError, match="no eligible saved development repeat selection"):
            export_repeat_selection(db, report["report_id"], path)
    assert not path.exists()
