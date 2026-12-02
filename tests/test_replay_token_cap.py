import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from game_evals.experiment import create_run, load_experiment
from game_evals.providers import OpenAIAdapter
from game_evals.replay import resolve_experiment
from game_evals.runner import execute_run, get_snapshot
from game_evals.store import open_store

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "experiments" / "avalon_replay.toml"
DEVELOPMENT = ROOT / "experiments" / "avalon_replay_dev.toml"


def write_config(path, source, extra):
    path.write_text(extra + source.read_text().replace(
        "../data/avalon/manifest.json", str(ROOT / "data" / "avalon" / "manifest.json"),
    ))


@pytest.mark.parametrize("value", ["0", "-1", "true", "512.0", '"512"'])
def test_replay_token_cap_requires_a_positive_integer(tmp_path, value):
    config = tmp_path / "replay.toml"
    write_config(config, FIXTURE, f"max_output_tokens = {value}\n")
    for load in (load_experiment, resolve_experiment):
        with pytest.raises(ValueError, match="max_output_tokens must be a positive integer"):
            load(config)


def test_token_cap_requires_replay_mode(tmp_path):
    config = tmp_path / "live.toml"
    config.write_text('mode = "live"\nmax_output_tokens = 512\n')
    with pytest.raises(ValueError, match="max_output_tokens requires replay mode"):
        load_experiment(config)


def test_absent_cap_is_omitted_from_requests_and_attempts():
    with open_store(":memory:") as db:
        run_id = create_run(db, FIXTURE)
        execute_run(db, run_id)
        assert "max_output_tokens" not in get_snapshot(db, run_id)
        for table in ("requests", "attempts"):
            requests = db.execute(f"SELECT request FROM {table}").fetchall()
            assert len(requests) == 2
            assert all("max_output_tokens" not in json.loads(row["request"]) for row in requests)


def test_frozen_cap_is_sent_and_saved_on_retries_and_resume(tmp_path):
    config = tmp_path / "replay.toml"
    database = tmp_path / "replay.sqlite3"
    write_config(config, DEVELOPMENT, "max_output_tokens = 512\n")
    with config.open("a") as output:
        output.write("\n[service]\nretries = 1\nbackoff_seconds = 0\n")

    sent = []
    statuses = iter(["failed", "invalid", "interrupted", "completed"])

    def send(**request):
        sent.append(request)
        status = next(statuses)
        if status == "interrupted":
            raise KeyboardInterrupt
        task = json.loads(request["input"][0]["content"])
        forecast = dict.fromkeys(task["view"]["targets"], 40) if status == "completed" else {}
        return SimpleNamespace(
            usage=None, status="failed" if status == "failed" else "completed",
            model=request["model"], id=f"response-{len(sent)}", output_text=json.dumps(forecast),
        )

    client = SimpleNamespace(responses=SimpleNamespace(create=send))
    adapter = OpenAIAdapter(timeout=120, client=client)
    with open_store(database) as db:
        run_id = create_run(db, config)
        assert get_snapshot(db, run_id)["max_output_tokens"] == 512
        requests = db.execute("SELECT request FROM requests ORDER BY id").fetchall()
        assert requests
        assert all(json.loads(row["request"])["max_output_tokens"] == 512 for row in requests)
        first_request = json.loads(requests[0]["request"])
        with pytest.raises(KeyboardInterrupt):
            execute_run(db, run_id, adapter=adapter, stop_after=1)

    write_config(config, DEVELOPMENT, "max_output_tokens = 1024\n")
    with open_store(database) as db:
        result = execute_run(db, run_id, adapter=adapter, stop_after=1)
        assert result["processed"] == 1
        attempts = db.execute("SELECT request, status FROM attempts ORDER BY id").fetchall()

    assert [row["status"] for row in attempts] == ["service_error", "invalid", "unknown", "completed"]
    assert [json.loads(row["request"]) for row in attempts] == sent
    assert all(request["max_output_tokens"] == 512 for request in sent)
    assert sent[0] == sent[1] == first_request
    assert sent[2] == sent[3]
    assert sent[2]["input"][:-1] == first_request["input"]
    assert "exactly once" in sent[2]["input"][-1]["content"]
