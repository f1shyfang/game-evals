import json
import unittest

from game_evals.games.avalon import engine


def deal(size=6):
    return {
        "roles": ["merlin", "morgana", "percival", "servant", "assassin"]
        + ["servant"] * (size - 5),
        "spy_seats": [1, 4],
        "speaking_order": [2, 0, 4, 1, 3] + ([5] if size == 6 else []),
        "word_limit": 3,
    }


def act(state, action):
    return engine.apply_action(state, engine.active_seats(state)[0], action)


def proposal(state, team):
    state = act(state, {"type": "propose", "team": team})
    while state["phase"] == "discussion":
        state = act(state, {"type": "pass"})
    return state


class AvalonEngineTests(unittest.TestCase):
    def test_role_knowledge_is_isolated_and_sorted_by_seat(self):
        state = engine.new_game(deal())
        views = [engine.seat_view(state, seat) for seat in range(6)]
        self.assertEqual([view["role"] for view in views], state["roles"])
        self.assertEqual([view["faction"] for view in views],
                         ["loyal", "spy", "loyal", "loyal", "spy", "loyal"])
        self.assertEqual([view["known_spies"] for view in views],
                         [[1, 4], [1, 4], [], [], [1, 4], []])
        self.assertEqual([view["possible_merlin"] for view in views],
                         [[], [], [0, 1], [], [], []])
        for view in views:
            self.assertTrue({"roles", "spy_seats", "submissions", "proposals"}.isdisjoint(view))
        views[0]["known_spies"].clear()
        self.assertEqual(engine.seat_view(state, 0)["known_spies"], [1, 4])

    def test_proposal_cutoffs_ballot_and_quest_are_public_only_at_reveal(self):
        starting = engine.new_game(deal())
        self.assertEqual(engine.active_seats(starting), [2])
        self.assertIsNone(engine.checkpoint(starting))
        action = {"type": "propose", "team": [1, 4]}
        state = act(starting, action)
        action["team"].clear()
        self.assertFalse(starting["events"])
        self.assertEqual(engine.checkpoint(state), ("p1", "before_discussion"))
        order = deal()["speaking_order"]
        spoken = {"type": "speak", "text": "Use public evidence"}
        for index, seat in enumerate(order * 2):
            self.assertEqual(engine.active_seats(state), [seat])
            self.assertEqual(engine.seat_view(state, seat)["discussion_round"], index // 6 + 1)
            self.assertEqual(engine.legal_actions(state, seat)[0], {"type": "speak", "word_limit": 3})
            state = act(state, spoken if index == 0 else {"type": "pass"})
            if index < 11:
                self.assertIsNone(engine.checkpoint(state))
        self.assertEqual(engine.checkpoint(state), ("p1", "after_discussion"))
        before_ballot = [engine.seat_view(state, seat) for seat in range(6)]
        self.assertEqual([event["kind"] for event in before_ballot[3]["events"]],
                         ["proposal"] + ["discussion"] * 12)
        self.assertEqual(before_ballot[3]["events"][1]["text"], spoken["text"])
        for seat in order[:-1]:
            state = engine.apply_action(state, seat, {"type": "vote", "approve": True})
            self.assertIsNone(engine.checkpoint(state))
            self.assertEqual([engine.seat_view(state, seat) for seat in range(6)], before_ballot)
            self.assertIsNone(state["proposals"][-1]["ballot"])
        state = act(state, {"type": "vote", "approve": False})
        ballot = dict.fromkeys(map(str, range(6)), True)
        ballot["5"] = False
        self.assertEqual(state["proposals"][-1]["ballot"], ballot)
        self.assertEqual(state["events"][-1]["ballot"], ballot)
        self.assertEqual(engine.active_seats(state), [4, 1])
        before_cards = [engine.seat_view(state, seat) for seat in range(6)]
        first = engine.apply_action(state, 4, {"type": "quest", "succeed": False})
        self.assertEqual([engine.seat_view(first, seat) for seat in range(6)], before_cards)
        result = act(first, {"type": "quest", "succeed": True})
        other = act(act(state, {"type": "quest", "succeed": True}),
                    {"type": "quest", "succeed": False})
        self.assertEqual(result["events"], other["events"])
        for seat in range(6):
            view = engine.seat_view(result, seat)
            alternative = engine.seat_view(other, seat)
            if seat in (1, 4):
                self.assertEqual(view.pop("own_quest_cards"), [{"proposal_id": "p1", "succeed": seat == 1}])
                self.assertEqual(alternative.pop("own_quest_cards"), [{"proposal_id": "p1", "succeed": seat == 4}])
            self.assertEqual(view, alternative)
        self.assertEqual(result, json.loads(json.dumps(result)))
        quest_event = {"kind": "quest", "proposal_id": "p1", "quest": 1, "team": [1, 4],
                       "fail_count": 1, "succeeded": False}
        self.assertEqual(result["events"][-1], quest_event)
        self.assertFalse(result["submissions"])
        next_proposal = act(result, {"type": "propose", "team": [0, 1, 2]})
        self.assertEqual(next_proposal["proposals"][-1]["earlier_quests"], [quest_event])

    def test_majority_ties_reject_and_leader_rotates(self):
        state = engine.new_game(deal())
        for index in range(5):
            self.assertEqual(engine.active_seats(state), [deal()["speaking_order"][index]])
            state = proposal(state, [0, 2])
            for vote in [True] * 3 + [False] * 3:
                state = act(state, {"type": "vote", "approve": vote})
            self.assertFalse(state["events"][-1 if index < 4 else -2]["approved"])
            self.assertEqual(state["consecutive_rejections"], index + 1)
        self.assertEqual(state["winner"], "spy")
        self.assertEqual(state["events"][-1]["reason"], "five_rejections")
        self.assertEqual(engine.active_seats(state), [])

    def test_successful_ballot_resets_rejection_count(self):
        state = proposal(engine.new_game(deal(5)), [0, 2])
        for vote in [True] * 2 + [False] * 3:
            state = act(state, {"type": "vote", "approve": vote})
        self.assertEqual(state["consecutive_rejections"], 1)
        state = proposal(state, [0, 2])
        for vote in [True] * 3 + [False] * 2:
            state = act(state, {"type": "vote", "approve": vote})
        self.assertEqual(state["consecutive_rejections"], 0)
        self.assertEqual(state["phase"], "quest")
        with self.assertRaises(ValueError):
            act(state, {"type": "quest", "succeed": False})

    def test_quest_sizes_and_three_successes_trigger_assassination(self):
        for size, team_sizes in ((5, [2, 3, 2, 3, 3]), (6, [2, 3, 4, 3, 4])):
            with self.subTest(size=size):
                state = engine.new_game(deal(size))
                for succeeded, team_size in zip([False, True, False, True, True], team_sizes):
                    leader = engine.active_seats(state)[0]
                    options = engine.legal_actions(state, leader)
                    self.assertEqual({len(option["team"]) for option in options}, {team_size})
                    state = proposal(state, options[0]["team"])
                    for _ in range(size):
                        state = act(state, {"type": "vote", "approve": True})
                    while state["phase"] == "quest":
                        seat = engine.active_seats(state)[0]
                        state = act(state, {"type": "quest", "succeed": succeeded or seat != 1})
                self.assertEqual(engine.active_seats(state), [4])
                self.assertEqual(state["phase"], "assassination")
                self.assertIsNone(state["winner"])
                options = engine.legal_actions(state, 4)
                self.assertEqual([option["target"] for option in options],
                                 [seat for seat in range(size) if seat not in {1, 4}])
                self.assertEqual(act(state, {"type": "assassinate", "target": 0})["winner"], "spy")
                self.assertEqual(act(state, {"type": "assassinate", "target": 2})["winner"], "loyal")

    def test_third_failed_quest_ends_without_assassination(self):
        state = engine.new_game(deal(5))
        for team in ([0, 1], [0, 1, 2], [0, 1]):
            state = proposal(state, team)
            for _ in range(5):
                state = act(state, {"type": "vote", "approve": True})
            while state["phase"] == "quest":
                seat = engine.active_seats(state)[0]
                state = act(state, {"type": "quest", "succeed": seat != 1})
        self.assertEqual(state["winner"], "spy")
        self.assertEqual(state["events"][-1]["reason"], "three_failed_quests")
        self.assertEqual(engine.active_seats(state), [])

    def test_rejects_bad_deals_and_malformed_actions(self):
        for fields in (
            {"roles": ["servant"] * 6}, {"spy_seats": [1, 5]},
            {"speaking_order": [True, 0, 2, 3, 4, 5]}, {"word_limit": True},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                engine.new_game({**deal(), **fields})
        state = engine.new_game(deal())
        for seat, action in (
            (0, {"type": "propose", "team": [0, 1]}),
            (2, {"type": "propose", "team": [0, True]}),
            (2, {"type": "propose", "team": [1, 1]}),
            (2, {"type": "propose", "team": [0, 1, 2]}),
        ):
            with self.subTest(action=action), self.assertRaises(ValueError):
                engine.apply_action(state, seat, action)
        state = act(state, {"type": "propose", "team": [0, 1]})
        for text in ("", "  ", "One two three four"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                act(state, {"type": "speak", "text": text})
        while state["phase"] == "discussion":
            state = act(state, {"type": "pass"})
        with self.assertRaises(ValueError):
            act(state, {"type": "vote", "approve": 1})
