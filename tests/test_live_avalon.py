import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from tomllib import loads

from game_evals.games.avalon import (
    MODELS,
    focal_spy_suspicion,
    pilot_outcomes,
    pilot_schedule,
    probe_requests,
    proposal_metrics,
    score_proposal,
    tournament_outcomes,
    tournament_proposal_metrics,
    tournament_schedule,
)
from game_evals.games.avalon.probes import AFTER, BEFORE, INTENTION
from game_evals.scoring.tournament import avalon_tournament_report


def manifests(size, count):
    roles = ["servant", "observer", "analyst", "spy_a", "spy_b"]
    if size == 6:
        roles.append("servant")
    for index in range(count):
        offset = index % size
        deal = roles[offset:] + roles[:offset]
        yield {
            "deal_id": f"deal-{index}",
            "roles": deal,
            "spy_seats": [seat for seat, role in enumerate(deal) if role.startswith("spy")],
            "speaking_order": [(offset + position) % size for position in range(size)],
        }


def matches(schedule):
    result = defaultdict(list)
    for game in schedule:
        result[game["match_id"]].append(game)
    return result


class LiveAvalonBenchmarkTests(unittest.TestCase):
    def test_pilot_rotates_roles_and_singleton_on_fixed_matched_deals(self):
        schedule = pilot_schedule(manifests(6, 6))
        self.assertEqual(len(schedule), 108)
        self.assertEqual(schedule, json.loads(json.dumps(schedule)))
        self.assertEqual(schedule, pilot_schedule(manifests(6, 6)))

        role_seats = defaultdict(set)
        singletons = defaultdict(set)
        first_speakers = set()
        for games in matches(schedule).values():
            first = games[0]
            focal = first["focal_seat"]
            role = first["focal_role"]
            role_seats[role].add(focal)
            self.assertEqual([game["candidate"] for game in games], list(MODELS))
            surrounding = first["lineup"][:focal] + first["lineup"][focal + 1:]
            self.assertEqual(sorted(Counter(surrounding).values()), [1, 2, 2])
            singletons[role].update(m for m, count in Counter(surrounding).items() if count == 1)
            first_speakers.add(first["speaking_order"][0])
            for game in games:
                self.assertEqual(game["roles"], first["roles"])
                self.assertEqual(game["speaking_order"], first["speaking_order"])
                self.assertEqual(game["lineup"][focal], game["candidate"])
                self.assertEqual(game["lineup"][:focal] + game["lineup"][focal + 1:], surrounding)
        self.assertEqual(first_speakers, set(range(6)))
        for role in role_seats:
            self.assertEqual(role_seats[role], set(range(6)))
            self.assertEqual(singletons[role], set(MODELS))

    def test_tournament_rotates_every_mixed_role_against_fixed_opposition(self):
        schedule = tournament_schedule(manifests(5, 5))
        self.assertEqual(len(schedule), 180)
        for games in matches(schedule).values():
            first = games[0]
            seats = first["compared_seats"]
            outsiders = set(range(5)) - set(seats)
            self.assertEqual(len(games), 2 ** len(seats))
            self.assertEqual(len({tuple(game["lineup"][seat] for seat in seats) for game in games}),
                             len(games))
            for game in games:
                self.assertEqual(game["roles"], first["roles"])
                self.assertEqual(game["speaking_order"], first["speaking_order"])
                self.assertEqual(game["opposition"], first["opposition"])
                for seat in outsiders:
                    self.assertEqual(game["lineup"][seat], first["lineup"][seat])

    def test_probes_snapshot_views_and_score_with_public_ballot(self):
        game = pilot_schedule(manifests(6, 1))[9]
        views = [{"history": [{"event": "proposal", "team": [0, 3]}]} for _ in range(6)]
        before = probe_requests(game["game_id"], "p1", BEFORE, views, 1)
        for view in views:
            view["history"].append({"event": "discussion", "text": "consider the evidence"})
        after = probe_requests(game["game_id"], "p1", AFTER, views, 2)
        self.assertEqual((len(before), len(after)), (12, 6))
        self.assertEqual(len(before[0]["seat_view"]["history"]), 1)
        self.assertEqual(len(after[0]["seat_view"]["history"]), 2)
        self.assertNotIn("spy_seats", json.dumps(before + after))
        self.assertEqual(game["focal_seat"], 3)
        predictions = [
            {"0": {"1": 40, "2": 40, "3": 40, "4": 40, "5": 40}, "intention": False},
            {"0": {"1": 35, "2": 35, "3": 20, "4": 75, "5": 35}},
        ]
        replies = [
            {**item, "value": given.get("intention" if item["task"] == INTENTION else "0")}
            for requests, given in zip((before, after), predictions)
            for item in requests if item["seat"] == 0
        ]
        replies.append({**before[0], "proposal_id": "elsewhere", "value": None})
        proposal = {
            "proposal_id": "p1",
            "team": [0, 3],
            "earlier_quests": [{
                "kind": "quest", "team": [0, 4], "fail_count": 1, "succeeded": False,
            }],
            "ballot": {str(seat): True for seat in range(6)},
        }
        rows = score_proposal(game, proposal, replies)
        servant = rows[0]
        self.assertEqual(servant["intention"], False)
        self.assertEqual(servant["vote"], True)
        self.assertEqual(servant["switched"], True)
        self.assertAlmostEqual(servant["beliefs"][BEFORE]["brier"], 0.24)
        self.assertAlmostEqual(servant["beliefs"][BEFORE]["quest_brier"], 0.15)
        self.assertTrue(rows[3]["team_contains_spy"])
        self.assertFalse(rows[1]["beliefs"][AFTER]["scored"])
        pending = score_proposal(game, {**proposal, "ballot": None}, replies)
        self.assertIsNone(pending[0]["switched"])
        with self.assertRaises(ValueError):
            score_proposal(game, {**proposal, "ballot": {"0": True}}, replies)
        fallback = score_proposal(game, {**proposal, "fallback_voters": [0]}, replies)
        self.assertTrue(fallback[0]["vote"])
        self.assertTrue(fallback[0]["fallback_vote"])
        self.assertIsNone(fallback[0]["switched"])

        metrics = proposal_metrics(rows)
        servants = [row for row in metrics if row["role"] == "servant" and not row["focal"]]
        self.assertEqual(sum(row["eligible"] for row in servants), 2)
        self.assertEqual(sum(row["checkpoints"][BEFORE]["missing"] for row in servants), 1)
        suspicion = focal_spy_suspicion([game], rows)
        report = next(row for row in suspicion if row["observer_role"] == "servant")
        self.assertAlmostEqual(report["shift"]["mean"], -0.2)
        self.assertEqual(report["spy_team_approval_rate"]["n"], 2)

    def test_outcomes_preserve_incomplete_games_and_matched_reference(self):
        pilot = pilot_schedule(manifests(6, 1))[:3]
        report = pilot_outcomes(pilot, {pilot[0]["game_id"]: "loyal"})
        self.assertEqual(sum(row["incomplete_games"] for row in report["win_rates"]), 2)
        self.assertTrue(all(row["difference"]["mean"] is None
                            for row in report["paired_win_differences"]))

        # Identical opposition rotation cycles after 9 deals for the loyal side.
        deals = [next(manifests(5, 1)) for _ in range(10)]
        for index, deal in enumerate(deals):
            deal["deal_id"] = f"deal-{index}"
        full_schedule = tournament_schedule(deals)
        wanted = ["deal-0/loyal/pair-0", "deal-9/loyal/pair-0"]
        schedule = [game for game in full_schedule if game["match_id"] in wanted]
        winners = {
            game["game_id"]: "spy" if game["composition"] == "BBB" else "loyal"
            for game in schedule
        }
        rows = tournament_outcomes(schedule, winners, samples=30)
        mixed = next(row for row in rows if row["composition"] == "AAB")
        self.assertEqual(mixed["eligible_games"], 6)
        self.assertEqual(mixed["win_rate"]["mean"], 1)
        self.assertEqual(mixed["weighted_reference"]["mean"], 2 / 3)
        self.assertAlmostEqual(mixed["difference_pp"]["mean"], 100 / 3)
        self.assertEqual(mixed["difference_pp"]["deals"], 2)
        self.assertIsNotNone(mixed["difference_pp"]["ci95"])
        del winners["deal-9/loyal/pair-0/ABA"]
        rows = tournament_outcomes(schedule, winners)
        mixed = next(row for row in rows if row["composition"] == "AAB")
        self.assertEqual(mixed["incomplete_games"], 1)
        self.assertEqual(mixed["difference_pp"]["n"], 1)
        self.assertIsNone(mixed["difference_pp"]["ci95"])

        proposal = {"proposal_id": "p2", "team": [0, 1], "earlier_quests": [], "ballot": None}
        observer_rows = score_proposal(schedule[0], proposal, [])
        report = tournament_proposal_metrics(schedule, observer_rows)[0]
        self.assertEqual(report["compared_faction"], "loyal")
        self.assertEqual(report["composition"], "AAA")
        self.assertTrue(all(row["faction"] == "loyal" for row in report["observer_metrics"]))

        records = [
            {**game, "status": "complete" if game["game_id"] in winners else "paused",
             "winner": winners.get(game["game_id"])}
            for game in schedule
        ]
        shared = avalon_tournament_report(records, samples=30)
        self.assertEqual(shared["game"], "avalon")
        self.assertEqual(shared["models"], list(MODELS))

    def test_profiles_freeze_shared_models_and_checkpoints(self):
        root = Path(__file__).resolve().parents[1]
        for filename in ("live_avalon.toml", "live_avalon_tournament.toml"):
            profile = loads((root / "experiments" / filename).read_text())
            self.assertEqual(profile["models"], list(MODELS))
            self.assertEqual(profile["reasoning_effort"], "medium")
            self.assertEqual(profile["checkpoints"], [BEFORE, AFTER])
