import json
from pathlib import Path

from game_evals.cli import main
from game_evals.experiment import create_run
from game_evals.runner import execute_run, get_snapshot, score_run
from game_evals.store import encode, open_store


def test_profile_formats_keep_scoring_passes_and_evidence_kinds_separate(tmp_path, capsys):
    path = tmp_path / "scores.db"
    fixture = Path(__file__).resolve().parents[1] / "experiments" / "avalon_replay.toml"
    with open_store(path) as db, db:
        run = create_run(db, fixture)
        execute_run(db, run)
        scored = score_run(db, run, {"bootstrap_samples": 10, "bootstrap_seed": 1})
        snapshot = get_snapshot(db, run)
        snapshot.pop("fixture")
        # Synthetic metadata exercises classification without contacting a provider.
        for split in ("development", "held_out"):
            fields = {"provider": "openai", "split": split}
            db.execute("INSERT INTO runs(id, snapshot) VALUES (?,?)", (split, encode({**snapshot, **fields})))
            db.execute(
                "INSERT INTO reports(run_id, scorer_version, settings, report) VALUES (?,?,?,?)",
                (split, scored["scorer_version"], "{}", encode({**scored["report"], **fields})),
            )

    args = ["--db", str(path), "profile", "3", "1", "2"]
    assert main(args) == 0
    default = capsys.readouterr().out
    assert main([*args, "--format", "json"]) == 0
    assert capsys.readouterr().out == default
    profile = json.loads(default)
    assert list(profile["sources"]) == ["3", "1", "2"]
    assert main([*args, "--format", "markdown"]) == 0
    text = capsys.readouterr().out
    assert text.index("#### Report 3 · Candidate") < text.index("#### Report 1 · Offline fixture")
    assert text.index("#### Report 1 · Offline fixture") < text.index("#### Report 2 · Development")
    assert "| Deductive reasoning | Measured (3) · Other evidence (1, 2) | Unmeasured |" in text
    assert "| Negotiation | Unmeasured | Unmeasured | Unmeasured | Unmeasured |" in text
    assert "## Selected scoring reports" in text
    with open_store(path) as db:
        assert db.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 3
