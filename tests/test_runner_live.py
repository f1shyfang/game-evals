"""Verify mid-ballot restart, fallback attribution, and provider isolation."""

import json
from pathlib import Path

from game_evals.experiment import create_run
from game_evals.live_games import binding
from game_evals.live_runner import restore_game
from game_evals.providers import ModelResult, OfflineAdapter
from game_evals.runner import execute_run, get_snapshot, score_run
from game_evals.store import open_store

ROOT = Path(__file__).resolve().parents[1]


def config(path, *, limit=None):
    raw = (ROOT / "experiments" / "werewolf.toml").read_text().replace("set_count = 7", "set_count = 1")
    if limit is not None:
        raw = raw.replace("[checkpoints]", f"max_actions = {limit}\n\n[checkpoints]")
    raw += "\n[service]\nretries = 1\nbackoff_seconds = 0\n"
    path.write_text(raw)
    return path


def test_simultaneous_ballot_view_survives_a_process_restart(tmp_path):
    database = tmp_path / "ballot.sqlite3"
    experiment = config(tmp_path / "werewolf.toml")
    with open_store(database) as db:
        run_id = create_run(db, experiment)
        snapshot = get_snapshot(db, run_id)
        binding_for_run = binding(snapshot)
        entry = snapshot["schedule"][0]
        assert execute_run(db, run_id, stop_after=15)["status"] == "interrupted"
        before, _ = restore_game(db, run_id, entry, binding_for_run)
        assert before["phase"] == "day_vote"
        assert before["submissions"] == {}
        assert execute_run(db, run_id, stop_after=1)["processed"] == 1
        private, records = restore_game(db, run_id, entry, binding_for_run)
        first_vote_id = records[-1]["request_id"]
        assert len(private["submissions"]) == 1
        assert private["events"] == before["events"]
        assert db.execute("SELECT COUNT(*) FROM requests WHERE condition='probe'").fetchone()[0] > 0

    with open_store(database) as db:
        assert execute_run(db, run_id, stop_after=6)["processed"] == 6
        after, records = restore_game(db, run_id, entry, binding_for_run)
        assert len(records) == 22
        ballot = next(event for event in after["events"] if event["kind"] == "ballot")
        assert len(ballot["votes"]) == 7
        assert all(ballot["votes"][seat] == vote for seat, vote in private["submissions"].items())
        for event in records[15:]:
            saved = db.execute("SELECT request FROM requests WHERE id=?", (event["request_id"],)).fetchone()
            payload = json.loads(json.loads(saved["request"])["input"][0]["content"])
            assert payload["view"] == binding_for_run.engine.seat_view(before, event["seat"])
            assert not any(item["kind"] == "ballot" for item in payload["view"]["events"])
        assert db.execute(
            "SELECT COUNT(*) FROM attempts WHERE request_id=?", (first_vote_id,)
        ).fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM attempts a JOIN requests r ON r.id=a.request_id "
                          "WHERE r.condition='probe'").fetchone()[0] == 0


def test_illegal_action_is_retried_then_seeded_and_attributed_to_engine(tmp_path):
    class Illegal(OfflineAdapter):
        def dispatch(self, request):
            return ModelResult("completed", '{"type":"made_up"}')

    with open_store(":memory:") as db:
        run_id = create_run(db, config(tmp_path / "werewolf.toml", limit=1))
        assert execute_run(db, run_id, adapter=Illegal(), stop_after=1)["processed"] == 1
        action = db.execute("SELECT * FROM live_actions").fetchone()
        assert action["author"] == "engine"
        assert json.loads(action["random_outcome"])["fallback_seed"] is not None
        assert json.loads(action["action"])["type"] == "check"
        attempts = db.execute("SELECT * FROM attempts ORDER BY number").fetchall()
        assert [item["status"] for item in attempts] == ["invalid", "invalid"]
        requests = [json.loads(item["request"]) for item in attempts]
        assert requests[1]["input"][0] == requests[0]["input"][0]
        assert len(requests[1]["input"]) == 2


def test_exhausted_service_budget_pauses_one_game_and_allows_others(tmp_path):
    class UnavailableThenReturns(OfflineAdapter):
        failures = 2

        def dispatch(self, request):
            if self.failures:
                self.failures -= 1
                return ModelResult("service_error", detail="HTTP 429")
            return super().dispatch(request)

    with open_store(":memory:") as db:
        run_id = create_run(db, config(tmp_path / "werewolf.toml", limit=1))
        result = execute_run(db, run_id, adapter=UnavailableThenReturns())
        assert result["status"] == "paused"
        assert result["games"] == {"limit": 2, "paused": 1}
        snapshot = get_snapshot(db, run_id)
        entry = snapshot["schedule"][0]
        state, log = restore_game(db, run_id, entry, binding(snapshot))
        assert state["phase"] == "initial_check" and not log
        result = execute_run(db, run_id)
        assert result["status"] == "incomplete"
        assert result["games"] == {"limit": 3}
        statuses = db.execute(
            """SELECT a.status FROM attempts a JOIN requests r ON r.id=a.request_id
               WHERE r.game=? AND r.condition='live' ORDER BY a.number""",
            (entry["game_id"],),
        ).fetchall()
        assert [row["status"] for row in statuses] == ["service_error", "service_error", "completed"]
        report = score_run(db, run_id, {"bootstrap_samples": 20, "bootstrap_seed": 0})["report"]
        assert report["games"][0]["incomplete_games"] == 3
        assert report["operating"]["fallback_actions"] == 0
