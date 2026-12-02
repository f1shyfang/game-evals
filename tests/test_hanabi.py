import json
import tomllib
import unittest
from collections import Counter
from copy import deepcopy
from itertools import product
from pathlib import Path

from game_evals.experiment import create_run
from game_evals.games.hanabi import (
    BOT_VERSION,
    MODELS,
    RULES_VERSION,
    apply_action,
    bot_action,
    card_playability,
    checkpoints,
    forecast_truth,
    legal_actions,
    make_deal,
    new_game,
    pilot_schedule,
    probe_request,
    resolve_schedule,
    score_partner_action,
    score_playability,
    seat_view,
    tournament_schedule,
    weighted_playability,
)
from game_evals.games.hanabi.engine import COLORS, COPIES
from game_evals.runner import execute_run, score_run
from game_evals.store import open_store


def card(color, rank):
    return {"color": color, "rank": rank}


def deal_with_partner_cards():
    target = [card("red", 1), card("red", 1), card("green", 2),
              card("blue", 4), card("white", 5)]
    deal = make_deal(11)
    for i, expected in enumerate(target):
        slot = i * 2 + 1
        source = deal["deck"].index(expected, i * 2)
        deal["deck"][slot], deal["deck"][source] = deal["deck"][source], deal["deck"][slot]
    return deal


class HanabiRulesTests(unittest.TestCase):
    def test_views_hide_own_cards_and_future_draws(self):
        state = new_game(deal=deal_with_partner_cards())
        view = seat_view(state, 0)
        self.assertNotIn("deck", view)
        self.assertNotIn("seed", view)
        self.assertEqual(view["deck_size"], 40)
        for slot in view["own_hand"]:
            self.assertEqual(slot, {"colors": list(COLORS), "ranks": [1, 2, 3, 4, 5]})
        self.assertEqual(view["partner_hand"], state["hands"][1])
        view["partner_hand"][0]["card"]["color"] = "changed"
        self.assertEqual(state["hands"][1][0]["card"], card("red", 1))

    def test_only_complete_structured_clues_and_then_unhinted_draw(self):
        state = new_game(deal=deal_with_partner_cards())
        hint = {"type": "hint", "field": "color", "value": "red"}
        for illegal in (
            {"type": "chat", "text": "play slot 0"},
            {"type": "hint", "field": "color", "value": "yellow"},
            {"type": "hint", "field": "rank", "value": True},
            {**hint, "matched_slots": [0]},
            {**hint, "text": "play slot 0"},
            {"type": "discard", "slot": 0},
            {"type": "play", "slot": 0.0},
        ):
            with self.subTest(illegal=illegal), self.assertRaises(ValueError):
                apply_action(state, 0, illegal)
        with self.assertRaises(ValueError):
            apply_action(state, 1, hint)

        snapshot = deepcopy(state)
        state = apply_action(state, 0, hint)
        self.assertEqual(snapshot["hint_tokens"], 8)
        self.assertEqual(snapshot["events"], [])
        self.assertEqual(state["hint_tokens"], 7)
        self.assertEqual(state["events"][-1]["matched_slots"], [0, 1])
        view = seat_view(state, 1)
        self.assertEqual([slot["colors"] for slot in view["own_hand"][:2]], [["red"], ["red"]])
        self.assertTrue(all("red" not in slot["colors"] for slot in view["own_hand"][2:]))
        self.assertEqual(view["legal_actions"], legal_actions(state, 1))
        state = apply_action(state, 1, {"type": "discard", "slot": 0})
        view = seat_view(state, 1)
        self.assertEqual(state["hint_tokens"], 8)
        self.assertEqual(view["own_hand"][0]["colors"], ["red"])
        self.assertEqual(view["own_hand"][-1]["colors"], list(COLORS))
        self.assertEqual(view["deck_size"], 39)
        self.assertEqual(view["events"][-1], {
            "turn": 1, "seat": 1, "action": {"type": "discard", "slot": 0},
            "card": card("red", 1), "drew": True,
        })

    def test_final_round_and_fuses(self):
        state = new_game(deal=deal_with_partner_cards())
        state["deck"] = state["deck"][:1]
        state = apply_action(state, 0, next(a for a in legal_actions(state) if a["type"] == "hint"))
        state = apply_action(state, 1, {"type": "play", "slot": 0})
        self.assertEqual(state["final_turns"], 2)
        self.assertEqual(state["fireworks"]["red"], 1)
        state = apply_action(state, 0, next(a for a in legal_actions(state) if a["type"] == "hint"))
        self.assertEqual(state["final_turns"], 1)
        state = apply_action(state, 1, {"type": "discard", "slot": 0})
        self.assertEqual(state["end_reason"], "deck_exhausted")
        self.assertEqual(state["team_score"], 1)
        self.assertEqual(len(state["hands"][1]), 4)
        self.assertEqual(legal_actions(state), [])
        self.assertEqual(checkpoints(state, playability_every=1), [])

        state = new_game(deal=deal_with_partner_cards())
        state["current_seat"] = 1
        state["fuses"] = 1
        state["fireworks"]["red"] = 1
        state = apply_action(state, 1, {"type": "play", "slot": 0})
        self.assertEqual(state["end_reason"], "fuse_out")
        self.assertEqual(state["team_score"], 0)
        self.assertEqual(state["fireworks"]["red"], 1)
        self.assertEqual(len(state["deck"]), 40)

    def test_rank_five_recovers_hint_and_perfect_score_ends_immediately(self):
        state = new_game(deal=deal_with_partner_cards())
        state["current_seat"] = 1
        state["hint_tokens"] = 7
        state["fireworks"] = dict.fromkeys(COLORS, 5)
        state["fireworks"]["white"] = 4
        next_state = apply_action(state, 1, {"type": "play", "slot": 4})
        self.assertEqual(next_state["hint_tokens"], 8)
        self.assertEqual(next_state["end_reason"], "perfect")
        self.assertEqual(next_state["team_score"], 25)
        self.assertEqual(next_state["deck"], state["deck"])


class HanabiForecastTests(unittest.TestCase):
    def test_exact_baseline_weights_competing_copies_and_visible_cards(self):
        red, blue, green = ("red", 1), ("blue", 2), ("green", 3)
        remaining = {red: 2, blue: 1, green: 1}
        domains = [{red, blue}, {red, green}]
        # RR, RG, BR, BG have weights 2, 2, 2, 1 respectively.
        self.assertEqual(weighted_playability(remaining, domains, {red}), [4 / 7, 4 / 7])
        with self.assertRaises(ValueError):
            weighted_playability({red: 1}, [{red}, {red}], {red})

        view = {
            "fireworks": {color: int(color == "blue") for color in COLORS},
            "own_hand": [{"colors": ["blue"], "ranks": [1, 2]}],
            "partner_hand": [{"card": card("blue", 2)}],
            "discard_pile": [card("blue", 1)],
        }
        self.assertEqual(card_playability(view), [0.5])

    def test_forecasts_use_separate_seat_views_and_score_actual_next_action(self):
        state = new_game(deal=deal_with_partner_cards())
        probe, = checkpoints(state, playability_every=2)
        self.assertEqual(probe["task"], "slot_playability")
        self.assertEqual(probe["event_cutoff"], 0)
        self.assertNotIn("scoring_key", probe_request(probe))
        self.assertNotIn("scoring_key", probe["view"])
        truth = forecast_truth(probe, state)
        self.assertEqual(truth, probe["scoring_key"]["playable"])
        perfect = dict(zip(probe["categories"], map(int, truth)))
        score = score_playability(probe, perfect)
        self.assertEqual(score["brier"], 0)
        self.assertEqual(score["slot_count"], 5)
        self.assertEqual(score["baseline_gain"], score["baseline_brier"])
        with self.assertRaises(ValueError):
            score_playability(probe, {"0": 1})

        state = apply_action(state, 0, {"type": "hint", "field": "rank", "value": 1})
        partner_probe, = checkpoints(state, playability_every=2)
        self.assertEqual(partner_probe["seat"], 0)
        self.assertEqual(partner_probe["view"]["legal_actions"], [])
        self.assertIsNone(forecast_truth(partner_probe, state))
        self.assertEqual(partner_probe["event_cutoff"], 1)
        self.assertEqual(partner_probe["view"]["events"][-1]["matched_slots"], [0, 1])
        self.assertEqual(partner_probe, checkpoints(state, playability_every=2)[0])
        action = {"type": "discard", "slot": 0}
        distribution = dict.fromkeys(partner_probe["categories"], 0)
        distribution.update({"play:0": 0.25, "other": 0.75})
        self.assertEqual(score_partner_action(partner_probe, distribution, action, engine_fallback=True),
                         {"outcome": "other", "brier": 0.125, "engine_fallback": True})
        with self.assertRaises(ValueError):
            score_partner_action(partner_probe, {**distribution, "other": 0.9}, action)
        state = apply_action(state, 1, action)
        self.assertEqual(forecast_truth(partner_probe, state), [False] * 5 + [True])
        next_probe, = checkpoints(state, playability_every=2)
        self.assertEqual(next_probe["task"], "slot_playability")
        self.assertEqual(next_probe["event_cutoff"], 2)
        self.assertEqual(partner_probe["view"]["turn"], 1)
        self.assertTrue(all("scoring_key" not in event for event in state["events"]))

    def test_last_turn_hint_has_no_partner_forecast(self):
        state = new_game(deal=deal_with_partner_cards())
        state["deck"] = []
        state["final_turns"] = 1
        state = apply_action(state, 0, {"type": "hint", "field": "rank", "value": 1})
        self.assertTrue(state["terminal"])
        self.assertEqual(checkpoints(state, playability_every=1), [])


class HanabiScheduleTests(unittest.TestCase):
    def test_pilot_games_are_reusable_and_bot_directions_share_the_deal(self):
        root = Path(__file__).resolve().parents[1]
        settings = []
        for name in ("hanabi", "hanabi_tournament"):
            with (root / "experiments" / f"{name}.toml").open("rb") as file:
                settings.append(tomllib.load(file))
        for config in settings:
            self.assertEqual(config["rules_version"], RULES_VERSION)
            self.assertEqual(config["models"], list(MODELS))

        pilot, tournament = [
            schedule(config["deal_seeds"], playability_every=config["checkpoints"]["playability_every"],
                     models=config["models"])
            for schedule, config in zip((pilot_schedule, tournament_schedule), settings, strict=True)
        ]
        self.assertEqual(pilot, resolve_schedule(settings[0]))
        self.assertEqual(tournament, resolve_schedule(settings[1]))
        self.assertEqual(len(pilot), 18)
        self.assertEqual(len(tournament), 30)
        self.assertEqual(len({game["game_id"] for game in tournament}), 30)
        self.assertEqual([game for game in tournament if game["bot_version"] is None], pilot)
        expected = set(product(MODELS, repeat=2))
        expected.update((partner, BOT_VERSION) for partner in MODELS)
        expected.update((BOT_VERSION, partner) for partner in MODELS)
        for seed, starter in ((11, 0), (12, 1)):
            rows = [game for game in tournament if game["seed"] == seed]
            self.assertEqual({tuple(game["lineup"]) for game in rows}, expected)
            self.assertTrue(all(game["starting_seat"] == starter for game in rows))
            self.assertTrue(all(game["deal"] == rows[0]["deal"] for game in rows))
        self.assertEqual(tournament, json.loads(json.dumps(tournament)))

    def test_expanded_tournament_freezes_fields_and_scores_the_same_deals(self):
        from tempfile import TemporaryDirectory
        from game_evals.runner import get_snapshot

        source = Path(__file__).resolve().parents[1] / "experiments" / "hanabi_tournament.toml"
        roster = [*MODELS, "entrant"]
        current = [MODELS[0], "entrant"]
        config = source.read_text().replace(json.dumps(list(MODELS)), json.dumps(roster))
        config = config.replace("deal_seeds = [11, 12]", "deal_seeds = [11]")
        config = config.replace("[checkpoints]", f"current_field = {json.dumps(current)}\n[checkpoints]")
        with TemporaryDirectory() as folder, open_store(":memory:") as db:
            path = Path(folder) / "experiment.toml"
            path.write_text(config)
            run = create_run(db, path)
            snapshot = get_snapshot(db, run)
            self.assertEqual(len(snapshot["schedule"]), 24)
            self.assertEqual(snapshot["fixed_field"], list(MODELS))
            self.assertEqual(snapshot["current_field"], current)
            path.write_text(config.replace('"entrant"]\n[checkpoints]', '"unknown"]\n[checkpoints]'))
            with self.assertRaisesRegex(ValueError, "current_field"):
                create_run(db, path)
            report = score_run(db, run, {"bootstrap_samples": 5, "bootstrap_seed": 0})["report"]
            self.assertEqual(report["fields"]["fixed_reference"]["members"], list(MODELS))
            self.assertEqual(report["fields"]["current"]["members"], current)
            for name, expected in (("current", [MODELS[0]]), ("fixed_reference", list(MODELS))):
                self.assertEqual(report["fields"][name]["models"]["entrant"]["eligible_partners"], expected)
            self.assertEqual(len(report["ordered_pairings"]), 24)

    def test_reference_policy_is_legal_and_replayable_using_only_seat_views(self):
        for seed in (11, 12):
            deal = make_deal(seed, starting_seat=seed % 2)
            state = new_game(deal=deal)
            actions = []
            while not state["terminal"]:
                self.assertLess(state["turn"], 120)
                seat = state["current_seat"]
                view = json.loads(json.dumps(seat_view(state, seat)))
                action = bot_action(view)
                self.assertEqual(bot_action(view), action)
                self.assertIn(action, legal_actions(state, seat))
                actions.append((seat, action))
                state = apply_action(state, seat, action)
            self.assertGreater(state["team_score"], 0)
            replay = new_game(deal=deal)
            for seat, action in actions:
                replay = apply_action(json.loads(json.dumps(replay)), seat, action)
            self.assertEqual(state, replay)
            found = Counter(
                (c["color"], c["rank"])
                for c in state["deck"] + state["discard_pile"] +
                [slot["card"] for hand in state["hands"] for slot in hand]
            )
            found.update(
                (color, rank) for color, height in state["fireworks"].items()
                for rank in range(1, height + 1)
            )
            self.assertEqual(found, Counter({(color, rank): n for color in COLORS
                                             for rank, n in COPIES.items()}))


class HanabiRunnerTests(unittest.TestCase):
    def test_run_resumes_from_the_frozen_deal_and_saves_private_probes(self):
        experiment = Path(__file__).resolve().parents[1] / "experiments" / "hanabi.toml"
        with open_store(":memory:") as db:
            run_id = create_run(db, experiment)
            result = execute_run(db, run_id, stop_after=1)
            self.assertEqual(result["status"], "interrupted")
            self.assertEqual(db.execute("SELECT count(*) FROM live_actions").fetchone()[0], 1)
            action_id = db.execute("SELECT request_id FROM live_actions").fetchone()[0]
            probes = db.execute(
                "SELECT * FROM requests WHERE condition='probe' ORDER BY id"
            ).fetchall()
            self.assertEqual([probe["task"] for probe in probes],
                             ["slot_playability", "partner_action"])
            for probe in probes:
                request = json.loads(probe["request"])
                payload = json.loads(request["input"][0]["content"])
                self.assertEqual(payload["view"]["seat"], int(probe["seat"]))
                self.assertNotIn("scoring_key", payload)
                self.assertNotIn("deck", payload["view"])
                self.assertTrue(all("card" not in slot for slot in payload["view"]["own_hand"]))
            key = json.loads(probes[0]["scoring_key"])
            self.assertEqual(len(key["playable"]), 5)
            self.assertEqual(len(key["baseline"]), 5)
            self.assertEqual(json.loads(probes[1]["view"])["event_cutoff"], 1)

            result = execute_run(db, run_id, stop_after=1)
            self.assertEqual(result["status"], "interrupted")
            self.assertEqual(db.execute("SELECT count(*) FROM live_actions").fetchone()[0], 2)
            attempts = db.execute(
                "SELECT count(*) FROM attempts WHERE request_id=?", (action_id,)
            ).fetchone()[0]
            self.assertEqual(attempts, 1)
            result = score_run(db, run_id, {"bootstrap_samples": 10, "bootstrap_seed": 0})
            report, = result["report"]["games"]
            self.assertEqual(len(report["ordered_pairings"]), 9)
            self.assertEqual(report["incomplete_games"], 18)
            self.assertEqual({row["metric"] for row in report["forecasts"]},
                             {"slot_playability", "partner_action"})


if __name__ == "__main__":
    unittest.main()
