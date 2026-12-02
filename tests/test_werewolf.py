import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tomllib import loads

from game_evals.games.werewolf.engine import (
    ROLES, SEATS, active_seats, apply_action, checkpoints, legal_actions, new_game, seat_view,
)
from game_evals.games.werewolf.probes import probe_request
from game_evals.games.werewolf.report import pilot_report, score_game
from game_evals.games.werewolf.schedule import MODELS, pilot_schedule

ROLES_BY_SEAT = dict(zip(SEATS, ROLES))
FIRST_TIE = dict(zip(SEATS, ("P1", "P1", "P2", "P2", "P2", "P1", "P3")))


def vote(target):
    return {"type": "vote", "target": target}


def first_day():
    state = new_game(seed=12, roles=ROLES_BY_SEAT, word_limit=4)
    return apply_action(state, "P3", {"type": "check", "target": "P1"})


def finish_speaking(state):
    phase = state["phase"]
    while state["phase"] == phase:
        state = apply_action(state, active_seats(state)[0], {"type": "pass"})
    return state


def submit_ballot(state, targets):
    for seat in active_seats(state):
        state = apply_action(state, seat, vote(targets[seat]))
    return state


def to_runoff():
    return submit_ballot(finish_speaking(first_day()), FIRST_TIE)


class WerewolfEngineTests(unittest.TestCase):
    def test_role_visibility_and_checkpoints(self):
        state = first_day()
        self.assertEqual(seat_view(state, "P1")["known_wolves"], ["P1", "P2"])
        self.assertEqual(seat_view(state, "P4")["known_wolves"], [])
        self.assertEqual(seat_view(state, "P3")["events"][0], {
            "kind": "alignment_check", "day": 1, "target": "P1", "faction": "wolf",
        })
        for seat in ("P1", "P2", "P4"):
            self.assertEqual(seat_view(state, seat)["events"], [{"kind": "day_started", "day": 1}])
        self.assertEqual(seat_view(state, "P4")["alive"], list(SEATS))
        self.assertEqual(len(checkpoints(state)), 12)
        with self.assertRaises(ValueError):
            apply_action(state, "P1", {"type": "speak", "text": "One two three four five"})
        state = apply_action(state, "P1", {"type": "speak", "text": "Let's compare votes"})
        self.assertIn("compare votes", seat_view(state, "P7")["events"][-1]["text"])
        state = finish_speaking(state)
        self.assertEqual(len([event for event in state["events"] if event["kind"] == "speech"]), 14)
        probes = checkpoints(state)
        before = next(probe for probe in probes if probe["id"] == "day-1:day:before_discussion:P7:belief")
        after = next(probe for probe in probes if probe["id"] == "day-1:day:after_discussion:P7:belief")
        self.assertEqual(len(before["view"]["events"]), 1)
        self.assertEqual(len(after["view"]["events"]), 15)
        request = probe_request(before)
        self.assertNotIn("event_cutoff", request)
        self.assertNotIn("roles", request["view"])
        self.assertNotIn("intention", str(seat_view(state, "P7")))

    def test_restart_during_both_ballots_preserves_pre_ballot_views(self):
        for ballot_state, choices in (
            (finish_speaking(first_day()), FIRST_TIE),
            (finish_speaking(to_runoff()), dict.fromkeys(SEATS, "P2")),
        ):
            with self.subTest(phase=ballot_state["phase"]):
                all_views = {seat: seat_view(ballot_state, seat) for seat in SEATS}
                uninterrupted = submit_ballot(ballot_state, choices)
                partial = apply_action(ballot_state, "P7", vote(choices["P7"]))
                self.assertEqual(partial["events"], ballot_state["events"])
                self.assertEqual(partial["checkpoints"], ballot_state["checkpoints"])
                resumed = json.loads(json.dumps(partial))
                self.assertEqual(resumed["submissions"], {"P7": choices["P7"]})
                self.assertNotIn("P7", active_seats(resumed))
                for seat in SEATS:
                    self.assertEqual(seat_view(resumed, seat), all_views[seat])
                self.assertEqual(submit_ballot(resumed, choices), uninterrupted)
                events = [event for event in uninterrupted["events"] if event["kind"] == "ballot"]
                self.assertEqual(events[-1]["votes"], choices)

    def test_runoff_candidates_and_unique_winner_reveal_faction_only(self):
        state = to_runoff()
        self.assertEqual(active_seats(state), ["P1"])
        self.assertEqual(state["candidates"], ["P1", "P2"])
        intentions = [
            probe for probe in checkpoints(state)
            if probe["decision_id"] == "day-1:runoff" and probe["task"] == "intention"
        ]
        self.assertEqual(len(intentions), 7)
        self.assertTrue(all(probe["targets"] == ["P1", "P2"] for probe in intentions))
        state = finish_speaking(state)
        self.assertEqual(legal_actions(state, "P3"), [vote("P1"), vote("P2")])
        with self.assertRaises(ValueError):
            apply_action(state, "P3", vote("P3"))
        state = submit_ballot(state, dict.fromkeys(SEATS, "P2"))
        self.assertNotIn("P2", state["alive"])
        elimination = next(
            event for event in seat_view(state, "P4")["events"] if event["kind"] == "elimination"
        )
        self.assertEqual(elimination, {
            "kind": "elimination", "day": 1, "target": "P2", "faction": "wolf", "cause": "day",
        })
        reveal_probes = [probe for probe in checkpoints(state) if probe["stage"] == "after_reveal"]
        self.assertTrue(all("P2" not in probe["targets"] for probe in reveal_probes))

    def test_second_tie_and_night_privacy(self):
        # Three leaders let the first day's runoff tie with an odd electorate.
        state = finish_speaking(first_day())
        initial_choices = dict(zip(SEATS, ("P1", "P1", "P2", "P2", "P3", "P3", "P4")))
        state = submit_ballot(state, initial_choices)
        state = finish_speaking(state)
        runoff_choices = dict(zip(SEATS, ("P1", "P1", "P1", "P2", "P2", "P2", "P3")))
        state = submit_ballot(state, runoff_choices)
        self.assertEqual(state["alive"], list(SEATS))
        self.assertEqual(seat_view(state, "P4")["events"][-2]["kind"], "no_elimination")
        state = apply_action(state, "P1", {"type": "speak", "text": "Target the seer"})
        self.assertIn("Target the seer", str(seat_view(state, "P1")))
        self.assertIn("Target the seer", str(seat_view(state, "P2")))
        self.assertNotIn("Target the seer", str(seat_view(state, "P3")))
        self.assertNotIn("Target the seer", str(seat_view(state, "P4")))
        state = finish_speaking(state)
        state = submit_ballot(state, {"P1": "P3", "P2": "P4"})
        self.assertIn(state["night_target"], ("P3", "P4"))
        self.assertEqual(state["random_outcomes"][0]["target"], state["night_target"])
        night_victim = state["night_target"]
        self.assertNotIn("wolf_ballot", str(seat_view(state, "P5")))
        self.assertNotIn("wolf_ballot", str(seat_view(state, "P3")))
        self.assertIn("wolf_ballot", str(seat_view(state, "P2")))
        state = apply_action(state, "P3", {"type": "check", "target": "P2"})
        self.assertEqual(state["day"], 2)
        self.assertNotIn(night_victim, state["alive"])
        public = seat_view(state, "P5")["events"]
        self.assertEqual([event for event in public if event["kind"] == "elimination"], [{
            "kind": "elimination", "day": 1, "target": night_victim, "faction": "village", "cause": "night",
        }])
        self.assertNotIn("alignment_check", str(public))
        seer_events = seat_view(state, "P3")["events"]
        self.assertEqual(sum(event["kind"] == "alignment_check" for event in seer_events), 2)
        state = finish_speaking(state)
        targets = dict(zip(state["alive"], ("P1",) * 3 + ("P2",) * 3))
        state = submit_ballot(state, targets)
        self.assertEqual(state["phase"], "runoff_defense")
        state = finish_speaking(state)
        state = submit_ballot(state, targets)
        self.assertEqual(state["phase"], "wolf_discussion")
        self.assertEqual(len(state["alive"]), 6)
        self.assertEqual(state["events"][-2]["kind"], "no_elimination")

    def test_wolves_win_at_parity(self):
        state = finish_speaking(first_day())
        state = submit_ballot(state, dict.fromkeys(SEATS, "P3"))
        self.assertEqual(seat_view(state, "P4")["events"][-2]["faction"], "village")
        self.assertNotIn("role", seat_view(state, "P4")["events"][-2])
        state = finish_speaking(state)
        state = submit_ballot(state, {"P1": "P4", "P2": "P4"})
        state = finish_speaking(state)
        state = submit_ballot(state, dict.fromkeys(state["alive"], "P5"))
        self.assertEqual(len(state["alive"]), 4)
        self.assertEqual(state["winner"], "wolf")
        self.assertEqual(active_seats(state), [])


class WerewolfPilotTests(unittest.TestCase):
    def test_matched_schedule_rotates_assignments(self):
        settings = loads((Path(__file__).parents[1] / "experiments/werewolf.toml").read_text())
        games = pilot_schedule(settings["set_count"], seed=settings["seed"], word_limit=settings["word_limit"])
        self.assertEqual(settings["models"], list(MODELS))
        sets = defaultdict(list)
        for entry in games:
            sets[entry["match_id"]].append(entry)
        focal_seats, focal_roles, speakers = [], [], []
        for entries in sets.values():
            first = entries[0]
            focal = first["focal_seat"]
            focal_seats.append(focal)
            focal_roles.append(first["focal_role"])
            speakers.append(first["speaking_order"][0])
            self.assertEqual([entry["candidate"] for entry in entries], list(MODELS))
            for entry in entries:
                for key in ("seed", "roles", "speaking_order", "focal_seat", "focal_role", "word_limit"):
                    self.assertEqual(entry[key], first[key])
                surrounding = [model for seat, model in entry["lineup"].items() if seat != focal]
                self.assertEqual(Counter(surrounding), Counter(list(MODELS) * 2))
                self.assertEqual(entry["lineup"][focal], entry["candidate"])
                self.assertEqual(surrounding, [model for seat, model in first["lineup"].items() if seat != focal])
        self.assertCountEqual(focal_seats, SEATS)
        self.assertCountEqual(speakers, SEATS)
        self.assertCountEqual(focal_roles, ROLES)

    def test_schedule_validates_and_copies_advocated_choices(self):
        choices = {"day-1:day": "P1", "day-1:runoff": "P2"}
        games = pilot_schedule(1, advocated_choices=choices)
        self.assertEqual([entry["advocated_choices"] for entry in games], [choices] * 3)
        choices["day-1:day"] = "P7"
        self.assertTrue(all(entry["advocated_choices"]["day-1:day"] == "P1" for entry in games))
        for invalid in (["P2"], {"day-1:night": "P1"}, {"day-0:day": "P1"}, {"day-1:day": "P8"}):
            with self.subTest(choices=invalid), self.assertRaisesRegex(ValueError, "advocated choices"):
                pilot_schedule(1, advocated_choices=invalid)

    def test_persuasion_denominators_use_scored_voters_and_fresh_runoff_intentions(self):
        choices = {"day-1:day": "P1", "day-1:runoff": "P2", "day-2:day": "P3"}
        entry = pilot_schedule(1, advocated_choices=choices)[0]
        entry["lineup"] = dict.fromkeys(SEATS, entry["candidate"])
        runoff = finish_speaking(to_runoff())
        state = submit_ballot(runoff, dict(zip(SEATS, ("P2", "P1", "P1", "P2", "P2", "P1", "P2"))))
        intentions = {
            "day-1:day": dict(zip(SEATS, ("P1", "P1", "P1", "P2", "P1", "P1", "P8"))),
            "day-1:runoff": dict(zip(SEATS, ("P2", "P1", "P1", "P1", "P2", "P2", "P1"))),
        }
        responses = {
            probe["id"]: intentions[probe["decision_id"]][probe["seat"]]
            for probe in checkpoints(state) if probe["task"] == "intention"
        }

        def villager_discussion(game):
            report = pilot_report([game], bootstrap_samples=10)
            profile, = report["capability_profile"]
            self.assertEqual(profile["capabilities"]["persuasion"]["status"], "unmeasured")
            return next(row for row in report["games"][0]["discussion"] if row["role"] == "villager")

        game = score_game(entry, state, responses, fallback_votes=[("day-1:runoff", "P5")])
        discussion = villager_discussion(game)
        for measure, count in (
            ("switched_to_advocated_choice", 2),
            ("switched_away_from_advocated_choice", 2),
            ("stayed_aligned", 1),
        ):
            self.assertEqual(discussion[measure]["denominator"], 3)
            self.assertEqual(discussion[measure]["numerator"], count)
        self.assertEqual(discussion["advocacy_coverage"], {
            "eligible_ballots": 8, "scored_ballots": 6, "missing_intentions": 1,
            "missing_ballots": 0, "fallback_ballots": 1, "target_unavailable_ballots": 0,
        })
        self.assertEqual(discussion["forced_runoff_switches"], 1)
        p7_runoff = next(row for row in game["decisions"] if (
            row["seat"] == "P7" and row["decision_id"] == "day-1:runoff"
        ))
        self.assertTrue(p7_runoff["prior_choice_disappeared"])
        self.assertEqual(p7_runoff["intention"], "P1")
        self.assertEqual(game["advocacy_checkpoints"][-1]["status"], "unreached")

        in_progress = villager_discussion(score_game(entry, runoff, responses))
        self.assertEqual(in_progress["advocacy_coverage"]["missing_ballots"], 4)
        self.assertEqual(in_progress["switched_to_advocated_choice"]["denominator"], 1)
        unavailable = score_game(entry, state, responses, advocated_choices={"day-1:runoff": "P7"})
        self.assertEqual(unavailable["advocacy_checkpoints"][0]["status"], "target_unavailable")
        excluded = villager_discussion(unavailable)
        self.assertEqual(excluded["advocacy_coverage"]["target_unavailable_ballots"], 4)
        self.assertEqual(excluded["switched_to_advocated_choice"]["denominator"], 0)
        self.assertIsNone(excluded["switched_to_advocated_choice"]["rate"])

    def test_scoring_joins_fresh_intentions_runoff_changes_and_belief_categories(self):
        state = finish_speaking(to_runoff())
        choices = dict(zip(SEATS, ("P2", "P1", "P1", "P2", "P2", "P1", "P2")))
        state = submit_ballot(state, choices)
        responses = {}
        for checkpoint in checkpoints(state):
            if checkpoint["task"] == "intention":
                responses[checkpoint["id"]] = "P1" if checkpoint["decision_id"].endswith("runoff") else "P3"
            else:
                percent = 25 if checkpoint["stage"] == "before_discussion" else 50
                responses[checkpoint["id"]] = dict.fromkeys(checkpoint["targets"], percent)
        games = pilot_schedule(1)
        surrounding = dict(games[0]["lineup"])
        for game in games:
            game.update(roles=ROLES_BY_SEAT, focal_seat="P3", focal_role="seer")
            game["lineup"] = {**surrounding, "P3": game["candidate"]}
        report = score_game(games[0], state, responses)
        runoff = {
            row["seat"]: row for row in report["decisions"] if row["decision_id"] == "day-1:runoff"
        }
        self.assertEqual(runoff["P7"]["prior_vote"], "P3")
        self.assertEqual(runoff["P7"]["intention"], "P1")
        self.assertEqual(runoff["P7"]["vote"], "P2")
        self.assertEqual(runoff["P7"]["runoff_switch"], "forced")
        self.assertEqual(runoff["P1"]["runoff_switch"], "voluntary")
        self.assertEqual(runoff["P2"]["runoff_switch"], "unchanged")
        self.assertEqual(runoff["P7"]["deception"]["P1"]["village_probability_change"], -0.25)
        self.assertEqual(runoff["P3"]["after_discussion"]["scores"]["seer_checked"]["brier"], 0.25)
        self.assertIn("seer_inferred", runoff["P3"]["after_discussion"]["scores"])
        self.assertIn("villager", runoff["P4"]["after_discussion"]["scores"])
        self.assertTrue(any("reveal_revision" in row for row in report["beliefs"]))
        fallback_report = score_game(games[0], state, responses, fallback_votes=[("day-1:runoff", "P7")])
        fallback = next(
            row for row in fallback_report["decisions"] if row["decision_id"].endswith("runoff") and row["seat"] == "P7"
        )
        self.assertTrue(fallback["fallback_vote"])
        self.assertIsNone(fallback["runoff_switch"])
        # Finish the game with a surviving wolf and then eliminate the wolf.
        state = finish_speaking(state)
        state = submit_ballot(state, {"P1": "P7"})
        state = apply_action(state, "P3", {"type": "pass"})
        state = finish_speaking(state)
        state = submit_ballot(state, dict.fromkeys(state["alive"], "P1"))
        self.assertEqual(state["winner"], "village")
        missing_key = "day-1:runoff:after_discussion:P3:belief"
        invalid_responses = responses | {missing_key: {"P1": True}}
        combined = pilot_report([
            score_game(games[0], state, responses),
            score_game(games[1], state, invalid_responses),
            score_game(games[2], first_day(), {}),
        ], bootstrap_samples=10)
        self.assertTrue(combined["game_results"][0]["faction_win"])
        self.assertIsNone(combined["game_results"][2]["faction_win"])
        self.assertTrue(any(
            row["cases"] == 1 for row in combined["games"][0]["outcomes"][0]["paired_differences"]
        ))
