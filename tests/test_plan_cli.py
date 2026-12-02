"""The preview uses normal validation and never dispatches or opens the run database."""

import json
from pathlib import Path

from game_evals import cli


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def test_plan_openai_experiment_offline(tmp_path, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        raise AssertionError("preview entered the execution path")

    monkeypatch.setattr(cli, "execute_run", unexpected)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    db = tmp_path / "uncreated" / "run.sqlite3"
    args = ["--db", str(db), "plan", str(EXPERIMENTS / "avalon_replay_dev.toml")]
    assert cli.main(args) == 0
    first = capsys.readouterr().out
    settings = json.loads(first)["settings"]
    assert settings["provider"] == "openai"
    assert settings["repeats"] == 3
    assert "gpt-5-nano" in settings["requested_models"]
    assert cli.main(args) == 0
    assert capsys.readouterr().out == first
    assert not db.parent.exists()


def test_invalid_plan_leaves_database_untouched(tmp_path, capsys):
    db = tmp_path / "run.sqlite3"
    db.write_bytes(b"existing content")
    invalid = tmp_path / "invalid.toml"
    invalid.write_text('mode = "invalid"', encoding="utf-8")
    assert cli.main(["--db", str(db), "plan", str(invalid)]) == 1
    assert "Experiment mode" in capsys.readouterr().err
    assert db.read_bytes() == b"existing content"
