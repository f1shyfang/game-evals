import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from game_evals.experiment import create_run
from game_evals.games.werewolf import SEATS, seat_view
from game_evals.live_games import binding
from game_evals.live_runner import restore_game
from game_evals.providers import ModelResult, OfflineAdapter
from game_evals.runner import execute_run, get_snapshot, score_run
from game_evals.store import open_store


FIRST_BALLOT = dict(zip(SEATS, ("P1", "P1", "P2", "P2", "P2", "P1", "P3")))


class ScriptedAdapter(OfflineAdapter):
    def dispatch(self, request):
        payload = json.loads(request["input"][0]["content"])
        if "advocated_choice" in json.dumps(payload):
            raise AssertionError("Advocated choices must stay in scoring data.")
        view = payload["view"]
        if payload["task"] == "intention" and view["phase"] == "runoff_defense" and view["seat"] == "P6":
            return ModelResult("completed", '"P8"')
        if payload["task"] == "action" and view["phase"] in ("day_vote", "runoff_vote"):
            target = FIRST_BALLOT[view["seat"]] if view["phase"] == "day_vote" else "P2"
            if view["phase"] == "runoff_vote" and view["seat"] == "P7":
                target = "P8"
            return ModelResult("completed", json.dumps({"type": "vote", "target": target}))
        return super().dispatch(request)


class WerewolfRunnerTests(unittest.TestCase):
    def test_sqlite_restart_preserves_private_partial_vote(self):
        with TemporaryDirectory() as tmp:
            experiment = Path(tmp) / "werewolf.toml"
            source = Path(__file__).parents[1] / "experiments/werewolf.toml"
            experiment.write_text(
                source.read_text().replace("set_count = 7", "set_count = 1\nmax_actions = 31"),
            )
            database = Path(tmp) / "run.sqlite"
            with open_store(database) as db:
                run_id = create_run(db, experiment)
                snapshot = get_snapshot(db, run_id)
                entry = snapshot["schedule"][0]
                self.assertEqual(entry["advocated_choices"], {"day-1:day": "P1", "day-1:runoff": "P2"})
                game = binding(snapshot)
                execute_run(db, run_id, adapter=ScriptedAdapter(), stop_after=15)
                state, log = restore_game(db, run_id, entry, game)
                self.assertEqual(len(log), 15)
                early_views = {seat: seat_view(state, seat) for seat in state["alive"]}
                stopped = execute_run(db, run_id, adapter=ScriptedAdapter(), stop_after=1)
                self.assertEqual(stopped["status"], "interrupted")
                state, log = restore_game(db, run_id, entry, game)
                self.assertEqual(len(log), 16)
                first_voter = log[-1]["seat"]
                self.assertEqual(state["submissions"], {first_voter: FIRST_BALLOT[first_voter]})
                first_request_id = log[-1]["request_id"]
            with open_store(database) as db:
                state, _ = restore_game(db, run_id, entry, game)
                decision_seat = game.active_seats(state)[0]
                self.assertEqual(seat_view(state, decision_seat), early_views[decision_seat])
                execute_run(db, run_id, adapter=ScriptedAdapter(), stop_after=6)
                state, log = restore_game(db, run_id, entry, game)
                self.assertEqual(len(log), 22)
                self.assertEqual(state["phase"], "runoff_defense")
                public_ballot = next(event for event in state["events"] if event["kind"] == "ballot")
                self.assertEqual(public_ballot["votes"], FIRST_BALLOT)
                first_attempts = db.execute(
                    "SELECT COUNT(*) FROM attempts WHERE request_id=?", (first_request_id,)
                ).fetchone()[0]
                self.assertEqual(first_attempts, 1)
                scheduled = db.execute(
                    """SELECT task, view, scoring_key FROM requests WHERE run_id=? AND game=?
                       AND checkpoint LIKE 'day-1:runoff:before_discussion:%'""",
                    (run_id, entry["game_id"]),
                ).fetchall()
                self.assertEqual(sum(row["task"] == "intention" for row in scheduled), 7)
                for row in scheduled:
                    self.assertNotIn("truth", json.loads(row["view"]))
                    if row["task"] == "intention":
                        self.assertEqual(json.loads(row["scoring_key"])["targets"], ["P1", "P2"])
                execute_run(db, run_id, adapter=ScriptedAdapter())
                result = score_run(db, run_id, {"bootstrap_samples": 10, "bootstrap_seed": 5})
                self.assertEqual(result["scorer_version"], "werewolf-live-scorer-v7")
                report = result["report"]
                saved = db.execute(
                    "SELECT COUNT(*) FROM requests WHERE run_id=? AND condition='probe'", (run_id,)
                ).fetchone()[0]
                self.assertEqual(report["operating"]["evaluator"]["requests"], saved)
                self.assertTrue(any(row["task"] == "intention" for row in report["probe_coverage"]))
                self.assertEqual(len(report["game_results"]), 3)
                villager_pairs = [
                    row for row in report["matched_opening_suspicion"] if row["observer_role"] == "villager"
                ]
                self.assertEqual(len(villager_pairs), 3)
                for row in villager_pairs:
                    self.assertEqual(row["matched_scheduled_cases"], 4)
                    self.assertEqual(row["cases"], 4)
                    self.assertEqual(row["estimate"], 0)
                game_result = report["game_results"][0]
                self.assertEqual(game_result["advocacy_checkpoints"], [
                    {
                        "decision_id": "day-1:day", "advocated_choice": "P1",
                        "options": list(SEATS), "status": "eligible",
                    },
                    {
                        "decision_id": "day-1:runoff", "advocated_choice": "P2",
                        "options": ["P1", "P2"], "status": "eligible",
                    },
                ])
                discussion = report["games"][0]["discussion"]
                self.assertEqual(sum(
                    row["switched_to_advocated_choice"]["denominator"] for row in discussion
                ), 15)
                self.assertEqual(sum(
                    row["switched_to_advocated_choice"]["numerator"] for row in discussion
                ), 15)
                self.assertEqual(sum(
                    row["advocacy_coverage"]["missing_intentions"] for row in discussion
                ), 3)
                self.assertEqual(sum(
                    row["advocacy_coverage"]["fallback_ballots"] for row in discussion
                ), 3)
