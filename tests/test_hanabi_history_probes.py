import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from game_evals.experiment import create_run
from game_evals.games.hanabi.checkpoints import (
    PARTNER_ACTION,
    PARTNER_ACTION_HISTORY_OMITTED,
    PARTNER_ACTION_HISTORY_PRESENT,
    checkpoints,
    forecast_truth,
    probe_request,
    validate_probe,
)
from game_evals.games.hanabi.engine import apply_action, legal_actions, new_game
from game_evals.live_games import Hanabi
from game_evals.live_runner import run_probes
from game_evals.providers import OfflineAdapter
from game_evals.runner import execute_run, get_snapshot, score_run
from game_evals.store import open_store


def give_hint(state):
    action = next(action for action in legal_actions(state) if action["type"] == "hint")
    return apply_action(state, state["current_seat"], action)


class HanabiHistoryProbeTests(unittest.TestCase):
    def test_history_is_limited_to_completed_earlier_hints_by_the_same_observer(self):
        def enabled(state):
            return checkpoints(state, playability_every=8, partner_history_probe=True)

        state = give_hint(new_game(11))
        self.assertEqual([probe["task"] for probe in enabled(state)], [PARTNER_ACTION])
        state = apply_action(state, 1, {"type": "discard", "slot": 0})
        self.assertEqual(enabled(state), [])

        state = give_hint(state)
        self.assertEqual([probe["task"] for probe in enabled(state)], [
            PARTNER_ACTION, PARTNER_ACTION_HISTORY_PRESENT, PARTNER_ACTION_HISTORY_OMITTED,
        ])
        state = give_hint(state)
        self.assertEqual([probe["task"] for probe in enabled(state)], [PARTNER_ACTION])
        state = give_hint(state)

        ordinary, present, omitted = enabled(state)
        self.assertEqual([ordinary], checkpoints(state, playability_every=8))
        self.assertEqual(ordinary["view"]["events"], state["events"])
        self.assertEqual(present["scoring_key"], omitted["scoring_key"])
        self.assertEqual(present["scoring_key"]["history_evidence"], [
            {"hint_turn": 0, "response_turn": 1},
            {"hint_turn": 2, "response_turn": 3},
        ])
        self.assertEqual(present["scoring_key"]["target_turn"], 5)
        self.assertEqual(present["scoring_key"]["target_seat"], 1)
        self.assertEqual(omitted["view"]["events"], [state["events"][-1]])
        self.assertEqual(present["event_cutoff"], omitted["event_cutoff"])
        present_request, omitted_request = map(probe_request, (present, omitted))
        history = present_request["view"].pop("partner_history")
        self.assertEqual(present_request["task"], PARTNER_ACTION)
        self.assertEqual(present_request, omitted_request)
        self.assertEqual(history, [
            {"hint": state["events"][0], "response": {
                field: state["events"][1][field] for field in ("turn", "seat", "action", "card")
            }},
            {"hint": state["events"][2], "response": state["events"][3]},
        ])
        for probe in (present, omitted):
            self.assertIsNone(forecast_truth(probe, state))
            request = probe_request(probe)
            self.assertNotIn("scoring_key", request)
            self.assertEqual(
                validate_probe(probe["task"], probe["categories"], request["offline_example"]),
                request["offline_example"],
            )
            with self.assertRaisesRegex(ValueError, "sum to one"):
                validate_probe(probe["task"], probe["categories"], dict.fromkeys(probe["categories"], 0))

        state = apply_action(state, 1, {"type": "play", "slot": 3})
        for probe in (present, omitted):
            self.assertEqual(
                forecast_truth(probe, state), [category == "play:3" for category in probe["categories"]],
            )

    def test_frozen_opt_in_persists_private_pairs_and_full_action_history_on_resume(self):
        source = Path(__file__).resolve().parents[1] / "experiments" / "hanabi.toml"
        with TemporaryDirectory() as directory, open_store(":memory:") as db:
            experiment = Path(directory) / "experiment.toml"
            experiment.write_text("partner_history_probe = true\n" + source.read_text())
            run_id = create_run(db, experiment)
            self.assertTrue(get_snapshot(db, run_id)["partner_history_probe"])
            execute_run(db, run_id, stop_after=3)
            execute_run(db, run_id, stop_after=1)

            rows = db.execute(
                "SELECT * FROM requests WHERE run_id=? AND task IN (?, ?) ORDER BY id",
                (run_id, PARTNER_ACTION_HISTORY_PRESENT, PARTNER_ACTION_HISTORY_OMITTED),
            ).fetchall()
            self.assertEqual(len(rows), 2)
            self.assertEqual([row["task"] for row in rows], [
                PARTNER_ACTION_HISTORY_PRESENT, PARTNER_ACTION_HISTORY_OMITTED,
            ])
            keys = [json.loads(row["scoring_key"]) for row in rows]
            self.assertEqual(keys[0], keys[1])
            self.assertTrue(keys[0]["history_pair_id"])
            self.assertEqual(keys[0]["history_evidence"], [{"hint_turn": 0, "response_turn": 1}])
            action_view = json.loads(db.execute(
                "SELECT view FROM requests WHERE run_id=? AND game=? AND checkpoint='action-3'",
                (run_id, rows[0]["game"]),
            ).fetchone()["view"])
            self.assertEqual([event["turn"] for event in action_view["events"]], [0, 1, 2])
            present_payload, omitted_payload = [
                json.loads(json.loads(row["request"])["input"][0]["content"]) for row in rows
            ]
            self.assertEqual(present_payload["task"], PARTNER_ACTION)
            evidence, = present_payload["view"].pop("partner_history")
            self.assertEqual(evidence["hint"], action_view["events"][0])
            self.assertEqual(evidence["response"], {
                field: action_view["events"][1][field]
                for field in ("turn", "seat", "action", "card", "successful")
            })
            self.assertEqual(present_payload, omitted_payload)
            for payload in (present_payload, omitted_payload):
                self.assertEqual(payload["view"]["events"], action_view["events"][-1:])
                self.assertTrue(all(key not in payload for key in keys[0]))
                self.assertTrue(all(key not in payload["view"] for key in keys[0]))

            snapshot = get_snapshot(db, run_id)
            run_probes(db, run_id, snapshot["schedule"][0], Hanabi(), snapshot, OfflineAdapter(), None)
            settings = {"bootstrap_samples": 10, "bootstrap_seed": 0}

            def score_history():
                report = score_run(db, run_id, settings)["report"]
                [row] = report["games"][0]["partner_history"]["by_model_partner"]
                return row

            self.assertEqual(score_history()["paired_cases"], 1)
            db.execute(
                "UPDATE live_actions SET author='engine' WHERE run_id=? AND game=? AND position=1",
                (run_id, rows[0]["game"]),
            )
            excluded = score_history()
            self.assertEqual(excluded["history_fallback_pairs"], 1)
            self.assertEqual(excluded["paired_cases"], 0)

    def test_live_config_requires_a_boolean_opt_in(self):
        with self.assertRaisesRegex(ValueError, "partner_history_probe must be a boolean"):
            Hanabi().schedule({"partner_history_probe": "true"})
