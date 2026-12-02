import sqlite3

from game_evals.cli import main
from game_evals.markdown_common import table
from game_evals.store import encode, open_store


def test_export_selects_saved_pass_and_preserves_legacy_split(tmp_path, capsys):
    path = tmp_path / "reports.db"
    snapshot = {"mode": "replay", "provider": "offline", "replay": {"split": "held_out"}}
    with open_store(path) as db, db:
        db.execute("INSERT INTO runs (id, snapshot) VALUES ('legacy', ?)", (encode(snapshot),))
        for seed in (19, 20):
            db.execute(
                "INSERT INTO reports (run_id, scorer_version, settings, report) VALUES (?, ?, ?, ?)",
                ("legacy", "avalon-replay-scorer-v1", encode({"seed": seed}), "{}"),
            )

    args = ["--db", str(path), "export-report", "1"]
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "**Offline fixture results**" in output
    assert "## Held-out split" in output
    assert '{"seed": 19}' in output
    assert main(args) == 0
    assert capsys.readouterr().out == output
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT COUNT(*) FROM reports").fetchone() == (2,)


def test_export_rejects_missing_and_unsupported_reports(tmp_path, capsys):
    path = tmp_path / "scores.db"
    with open_store(path) as db, db:
        db.execute("INSERT INTO runs (id, snapshot) VALUES ('pilot', ?)", (encode({"game": "hanabi"}),))
        db.execute("INSERT INTO reports (run_id, scorer_version, settings, report) VALUES ('pilot','v1','{}','{}')")
    for report_id, expected in [("1", "outside"), ("2", "Unknown scoring report ID")]:
        assert main(["--db", str(path), "export-report", report_id]) == 1
        streams = capsys.readouterr()
        assert expected in streams.err
        assert streams.out == ""


def test_table_keeps_user_text_in_one_literal_cell():
    output = table(["Name", "Score"], [["a|b\n<em>*c*</em>", None]])
    assert output.splitlines()[-1] == r"| a\|b<br>&lt;em&gt;\*c\*&lt;/em&gt; | — |"

def test_combined_report_labels_contributing_development_games(tmp_path, capsys):
    path = tmp_path / "combined.db"
    snapshot = {"mode": "live", "game": "hanabi", "format": "tournament", "provider": "openai"}
    coverage = {
        "pilot": {"provider": "openai", "experiment_status": "development", "selected_games": 1},
        "tournament": {"provider": "openai", "experiment_status": "scored", "selected_games": 2},
    }
    with open_store(path) as db, db:
        db.execute("INSERT INTO runs (id, snapshot) VALUES ('combined', ?)", (encode(snapshot),))
        for selected in (1, 0):
            coverage["pilot"]["selected_games"] = selected
            report = {"provenance": {"coverage": coverage}}
            db.execute(
                "INSERT INTO reports (run_id, scorer_version, settings, report) VALUES ('combined','v1','{}',?)",
                (encode(report),),
            )
    for report_id, heading in [("1", "Includes development games"), ("2", "Candidate results")]:
        assert main(["--db", str(path), "export-report", report_id]) == 0
        assert f"**{heading}**" in capsys.readouterr().out


def test_export_live_pilots_without_explicit_format(tmp_path, capsys):
    path = tmp_path / "pilots.db"
    pilots = [("avalon", "Six-player Avalon"), ("hanabi", "Two-player Hanabi"), ("werewolf", "Seven-player Werewolf")]
    with open_store(path) as db, db:
        for game, _ in pilots:
            snapshot = {"mode": "live", "game": game, "provider": "offline", "status": "development"}
            db.execute("INSERT INTO runs (id, snapshot) VALUES (?,?)", (game, encode(snapshot)))
            db.execute(
                "INSERT INTO reports (run_id, scorer_version, settings, report) VALUES (?, 'v1', '{}', ?)",
                (game, encode({"shared": {"games": [{"game": game}], "operating": {"fallback_games": 0}}})),
            )
    for index, (_, title) in enumerate(pilots, start=1):
        assert main(["--db", str(path), "export-report", str(index)]) == 0
        output = capsys.readouterr().out
        assert f"# {title} pilot" in output
        assert "**Offline fixture results**" in output
        assert "### Action legality and engine moves" in output
