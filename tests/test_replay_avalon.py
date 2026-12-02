import json
import tempfile
import tomllib
import unittest
from pathlib import Path

from game_evals.experiment import create_run
from game_evals.replay import (
    apply_action,
    checkpoints,
    choose_held_out_repeats,
    legal_actions,
    resolve_experiment,
    resolve_schedule,
    seat_view,
    validate_forecast,
)
from game_evals.replay.forecast import brier_score, quest_probabilities, uniform_probabilities
from game_evals.replay.reader import load_game, load_manifest, servant_seats, spy_seats
from game_evals.runner import get_snapshot
from game_evals.store import open_store

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
FIXTURE = EXPERIMENTS / "avalon_replay.toml"
DEVELOPMENT = EXPERIMENTS / "avalon_replay_dev.toml"
HELD_OUT = EXPERIMENTS / "avalon_replay_held_out.toml"
MANIFEST = ROOT / "data" / "avalon" / "manifest.json"


class AvalonReplayTests(unittest.TestCase):
    def test_pinned_recordings_and_case_distribution(self):
        manifest = load_manifest(MANIFEST)
        self.assertEqual((len(manifest["development"]), len(manifest["held_out"])), (5, 15))
        self.assertFalse(set(manifest["development"]) & set(manifest["held_out"]))
        total = 0
        for game in manifest["development"] + manifest["held_out"]:
            state = load_game(MANIFEST, game, manifest=manifest)
            self.assertEqual(len(servant_seats(state)), 2)
            for event in state["events"]:
                if event["kind"] == "quest" and not event["succeeded"]:
                    self.assertTrue(set(event["team"]) & set(spy_seats(state)), (game, event))
            total += len(checkpoints(state))
        self.assertEqual(total, 116)

        snapshot, rows = resolve_experiment(DEVELOPMENT)
        self.assertEqual(len(rows), 1296)
        self.assertEqual(snapshot["games"], manifest["development"])
        self.assertEqual(snapshot["repeats"], 3)
        self.assertEqual(snapshot["requested_models"]["gpt-5-nano"], "gpt-5-nano-2025-08-07")

    def test_first_ballot_has_an_exclusive_event_cutoff(self):
        snapshot, (actions, dialogue) = resolve_experiment(FIXTURE)
        self.assertEqual(snapshot["repeats"], 1)
        self.assertEqual((actions["condition"], dialogue["condition"]), ("actions_only", "with_dialogue"))
        self.assertEqual(actions["scoring_key"], dialogue["scoring_key"])
        self.assertEqual(actions["view"]["proposal"]["position"], 2)
        self.assertEqual(actions["view"]["proposal"]["team"], ["player-4", "player-5"])
        self.assertEqual(actions["view"]["event_cutoff"], 9)

        visible = dialogue["view"]
        self.assertEqual([event["position"] for event in visible["events"]], list(range(2, 9)))
        self.assertEqual(visible["events"][-1]["text"], "same, looks good to me")
        public_events = [event for event in visible["events"] if event["kind"] != "dialogue"]
        self.assertEqual({**visible, "events": public_events}, actions["view"])
        self.assertEqual(set(dialogue["payload"]), {"task", "instructions", "view", "offline_example"})
        self.assertEqual(
            visible["targets"], ["player-1", "player-3", "player-4", "player-5", "player-6"]
        )

        recording = load_game(MANIFEST, "1aKReQ")
        state = json.loads(json.dumps(recording))
        while (action := legal_actions(state)[0])["position"] < 9:
            state = apply_action(state, "player-2", action)
        self.assertEqual(action["position"], 9)
        ballot = state["events"][state["event_index"]]
        self.assertEqual(ballot["turn"], visible["events"][-1]["turn"])
        self.assertEqual(ballot["kind"], "ballot")
        self.assertEqual(seat_view(state, "player-2"), visible)
        self.assertEqual(recording["event_index"], 0)
        with self.assertRaisesRegex(ValueError, "servant"):
            seat_view(state, "player-1", "vote-9")

    def test_forecast_validation_rejects_duplicate_seats_and_noninteger_values(self):
        targets = ("a", "b", "c", "d", "e")
        prior = dict.fromkeys(targets, 40)
        self.assertEqual(validate_forecast(json.dumps(prior), targets), prior)
        examples = (
            '{"a":40,"a":40,"b":40,"c":40,"d":40,"e":40}',
            "[]",
            {**prior, "a": 40.0},
            {**prior, "a": True},
            {**prior, "a": -1, "b": 81},
            {**prior, "a": 101, "b": 0, "c": 19},
            {**prior, "a": 39},
            {**prior, "f": 0},
            {seat: 40 for seat in targets[1:]},
        )
        for response in examples:
            with self.subTest(response=response), self.assertRaises(ValueError):
                validate_forecast(response, targets)

    def test_reconstructs_a_missing_proposal_from_its_pre_ballot_announcement(self):
        state = load_game(MANIFEST, "3YjxjN")
        actions = seat_view(state, "player-1", "vote-55", "actions_only")
        dialogue = seat_view(state, "player-1", "vote-55", "with_dialogue")
        team = ["player-6", "player-5", "player-4", "player-2"]
        self.assertEqual(actions["proposal"], dialogue["proposal"])
        self.assertEqual(actions["proposal"]["position"], 54)
        self.assertEqual(actions["proposal"]["team"], team)
        self.assertEqual(
            actions["events"], [event for event in dialogue["events"] if event["kind"] != "dialogue"]
        )
        self.assertIn("i will re propose the party", dialogue["events"][-2]["text"])
        quest = next(event for event in state["events"] if event["position"] == 57)
        self.assertEqual(quest["team"], team)

    def test_quest_baseline_uses_only_public_failures_and_available_counts(self):
        targets = ("a", "b", "c", "d", "e")
        uniform = uniform_probabilities(targets)
        self.assertAlmostEqual(brier_score(uniform, {"a", "c"}), 0.24)
        quest = {"kind": "quest", "team": ["observer", "a"], "succeeded": False}
        self.assertEqual(
            quest_probabilities(targets, [quest]), {"a": 1.0, "b": 0.25, "c": 0.25, "d": 0.25, "e": 0.25}
        )
        self.assertEqual(quest_probabilities(targets, [{**quest, "succeeded": True}]), uniform)
        two_fails = {**quest, "team": ["observer", "a", "b"], "fail_count": 2}
        self.assertEqual(quest_probabilities(targets, [two_fails]), dict(zip(targets, (1, 1, 0, 0, 0))))

    def test_repeat_selection_and_held_out_schedule(self):
        snapshot, rows = resolve_experiment(DEVELOPMENT)
        responses = {}
        for row in rows:
            if row["condition"] != "with_dialogue":
                continue
            model = row["model"]
            spies = row["scoring_key"]["spies"]
            answers = {
                "gpt-5-nano": {seat: 100 if seat in spies else 0 for seat in row["view"]["targets"]},
                "gpt-5.6-luna": row["payload"]["offline_example"],
                "gpt-6-luna": dict(zip(sorted(row["view"]["targets"], key=lambda seat: seat in spies),
                                      (100, 100, 0, 0, 0))),
            }
            identity = tuple(row[field] for field in ("game", "seat", "checkpoint", "model", "repeat"))
            responses[identity] = answers[model]
        selection = choose_held_out_repeats(snapshot, rows, responses, development_run_id="development")
        self.assertEqual(selection["repeats"], 1)

        config = tomllib.loads(HELD_OUT.read_text())
        capped_selection = choose_held_out_repeats(
            {**snapshot, "max_output_tokens": 2048}, rows, responses, development_run_id="capped",
        )
        self.assertEqual(capped_selection["max_output_tokens"], 2048)
        capped_config = {**config, "max_output_tokens": 2048}
        for experiment, decision in ((config, capped_selection), (capped_config, selection)):
            with self.assertRaisesRegex(ValueError, "same max_output_tokens"):
                resolve_schedule({**experiment, "repeat_selection": decision}, EXPERIMENTS)
        capped_snapshot, _, _ = resolve_schedule(
            {**capped_config, "repeat_selection": capped_selection}, EXPERIMENTS,
        )
        self.assertEqual(capped_snapshot["max_output_tokens"], 2048)
        with self.assertRaisesRegex(ValueError, "saved development repeat selection"):
            with tempfile.TemporaryDirectory() as directory:
                missing_path = str(Path(directory) / "missing.json")
                resolve_schedule({**config, "repeat_selection": missing_path}, EXPERIMENTS)
        resolved, scheduled, _ = resolve_schedule({**config, "repeat_selection": selection}, EXPERIMENTS)
        self.assertEqual((len(resolved["games"]), len(scheduled)), (15, 960))
        self.assertEqual(resolved["repeat_decision"], selection)
        with tempfile.TemporaryDirectory() as directory, open_store(":memory:") as db:
            directory = Path(directory)
            (directory / "selection.json").write_text(json.dumps(selection))
            path = directory / HELD_OUT.name
            path.write_text(
                HELD_OUT.read_text()
                .replace("../data/avalon/manifest.json", str(MANIFEST))
                .replace("avalon_replay_repeat_selection.json", "selection.json")
            )
            run_id = create_run(db, path)
            self.assertEqual(get_snapshot(db, run_id)["repeat_decision"], selection)
            row = db.execute("SELECT model, request FROM requests ORDER BY id LIMIT 1").fetchone()
            request = json.loads(row["request"])
            self.assertEqual(row["model"], "gpt-5-nano")
            self.assertEqual(request["model"], "gpt-5-nano-2025-08-07")
            task = json.loads(request["input"][0]["content"])
            self.assertFalse({"offline_example", "scoring_key"} & task.keys())

        with self.assertRaisesRegex(ValueError, "frozen Avalon replay protocol"):
            resolve_schedule(
                {**config, "repeat_selection": {**selection, "prompt_sha256": "different"}}, EXPERIMENTS
            )
        dry_run, _, _ = resolve_schedule(
            {**config, "provider": "offline", "repeat_selection": selection}, EXPERIMENTS
        )
        self.assertEqual(dry_run["requested_models"], selection["requested_models"])
        self.assertEqual(dry_run["provider"], "offline")
        with self.assertRaisesRegex(ValueError, "count or rankings"):
            resolve_schedule(
                {**config, "repeat_selection": {**selection, "repeats": 3}}, EXPERIMENTS
            )
        with self.assertRaisesRegex(ValueError, "invalid development evidence"):
            resolve_schedule(
                {**config, "repeat_selection": {**selection, "missing_development_predictions": 1}},
                EXPERIMENTS,
            )

        for identity in list(responses):
            game, seat, checkpoint, model, repeat = identity
            if repeat == 3 and model == "gpt-6-luna":
                other_model = (game, seat, checkpoint, "gpt-5-nano", repeat)
                responses[identity], responses[other_model] = responses[other_model], responses[identity]
        reversed_selection = choose_held_out_repeats(
            snapshot, rows, responses, development_run_id="development",
        )
        self.assertEqual(reversed_selection["repeats"], 3)
        self.assertEqual(len(resolve_schedule(
            {**config, "repeat_selection": reversed_selection}, EXPERIMENTS
        )[1]), 2880)
        responses.pop(next(iter(responses)))
        incomplete = choose_held_out_repeats(snapshot, rows, responses, development_run_id="development")
        self.assertEqual((incomplete["repeats"], incomplete["missing_development_predictions"]), (3, 1))
        self.assertEqual(resolve_schedule(
            {**config, "repeat_selection": incomplete}, EXPERIMENTS,
        )[0]["repeats"], 3)


if __name__ == "__main__":
    unittest.main()
