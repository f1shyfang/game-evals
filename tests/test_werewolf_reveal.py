import unittest

from game_evals.games.werewolf.engine import SEATS, apply_action, checkpoints
from game_evals.games.werewolf.report import pilot_report, score_game
from game_evals.games.werewolf.schedule import pilot_schedule

from test_werewolf import finish_speaking, submit_ballot, to_runoff


def through_night(check_target):
    state = submit_ballot(finish_speaking(to_runoff()), dict.fromkeys(SEATS, "P2"))
    state = submit_ballot(finish_speaking(state), {"P1": "P7"})
    return apply_action(state, "P3", {"type": "check", "target": check_target})


def run_scoring(state, responses, **entry_overrides):
    entry = pilot_schedule(1)[0]
    entry["focal_seat"] = "P3"
    entry["lineup"] = dict.fromkeys(SEATS, entry["candidate"])
    entry.update(entry_overrides)
    return score_game(entry, state, responses)


def reveal_row(game, cause, seat):
    return next(
        row for row in game["beliefs"]
        if row["stage"] == "after_reveal" and row["seat"] == seat and row["reveal"]["cause"] == cause
    )


class WerewolfRevealTests(unittest.TestCase):
    def test_paired_targets_and_seer_knowledge_across_day_and_night(self):
        state = through_night("P4")
        responses = {}
        for probe in checkpoints(state):
            if probe["task"] == "belief":
                percent = 100 if probe["decision_id"].endswith(":reveal:night") else 0
                responses[probe["id"]] = dict.fromkeys(probe["targets"], percent)
        game = run_scoring(state, responses)

        day = reveal_row(game, "day", "P3")
        self.assertEqual(day["previous_checkpoint"], "day-1:runoff:after_discussion:P3:belief")
        self.assertEqual(day["reveal"], {
            "cause": "day", "target": "P2", "faction": "wolf",
            "public_ballots": ["day-1:runoff"], "private_checks": [],
        })
        self.assertEqual(set(day["reveal_revision"]), {"P1", "P4", "P5", "P6", "P7"})

        night = reveal_row(game, "night", "P3")
        self.assertEqual(night["previous_checkpoint"], day["checkpoint"])
        self.assertEqual(night["reveal"], {
            "cause": "night", "target": "P7", "faction": "village",
            "public_ballots": [], "private_checks": ["P4"],
        })
        self.assertEqual(set(night["reveal_revision"]), {"P1", "P4", "P5", "P6"})
        self.assertEqual(night["reveal_revision"]["P4"], {
            "group_before": "seer_inferred", "group_after": "seer_checked",
            "wolf": False, "wolf_probability_before": 0, "wolf_probability_after": 1,
            "wolf_probability_change": 1, "brier_before": 0, "brier_after": 1, "brier_change": 1,
        })
        self.assertEqual(night["reveal_revision"]["P1"]["brier_change"], -1)
        villager = reveal_row(game, "night", "P5")
        self.assertEqual(villager["reveal"]["private_checks"], [])
        self.assertEqual(villager["reveal_revision"]["P4"]["group_after"], "villager")

        rows = pilot_report([game], bootstrap_samples=10)["reveal_revisions"]["by_model_role"]
        night_rows = {
            (row["group_before"], row["group_after"]): row for row in rows if row["cause"] == "night"
        }
        self.assertEqual(night_rows["seer_checked", "seer_checked"]["mean_brier_change"], -1)
        self.assertEqual(night_rows["seer_inferred", "seer_checked"]["mean_brier_change"], 1)
        self.assertEqual(night_rows["seer_inferred", "seer_inferred"]["mean_brier_change"], 1)
        self.assertTrue(night_rows["seer_inferred", "seer_inferred"]["private_check"])
        self.assertFalse(night_rows["villager", "villager"]["private_check"])
        self.assertEqual(night_rows["villager", "villager"]["target_coverage"]["denominator"], 12)
        self.assertAlmostEqual(night_rows["villager", "villager"]["mean_brier_before"], 0.25)
        self.assertAlmostEqual(night_rows["villager", "villager"]["mean_brier_after"], 0.75)

    def test_recent_private_check_is_recorded_even_if_checked_target_was_eliminated(self):
        game = run_scoring(through_night("P7"), {})
        night = reveal_row(game, "night", "P3")
        self.assertEqual(night["reveal"]["private_checks"], ["P7"])
        self.assertNotIn("P7", night["reveal_revision"])
        self.assertTrue(all(
            shift["group_before"] == shift["group_after"] for shift in night["reveal_revision"].values()
        ))

    def test_coverage_distinguishes_unscheduled_and_invalid_pairs(self):
        state = through_night("P4")
        probes = {probe["id"]: probe for probe in checkpoints(state)}
        before = "day-1:reveal:day:after_reveal:P3:belief"
        after = "day-1:reveal:night:after_reveal:P3:belief"
        older = "day-1:runoff:after_discussion:P3:belief"
        game = run_scoring(state, {
            older: dict.fromkeys(probes[older]["targets"], 80),
            before: {"P1": True},
            after: dict.fromkeys(probes[after]["targets"], 25),
        })
        night = reveal_row(game, "night", "P3")
        self.assertEqual(night["previous_checkpoint"], before)
        self.assertIsNone(night["reveal_revision"]["P1"]["brier_change"])

        def summary(*scheduled):
            operations = [
                {
                    "game_id": game["game_id"], "seat": "P3", "role": "seer",
                    "model": game["candidate"], "kind": "forecast", "checkpoint_id": checkpoint,
                }
                for checkpoint in scheduled
            ]
            report = pilot_report([game], operations=operations, bootstrap_samples=10)
            return next(
                row for row in report["reveal_revisions"]["by_model_role"]
                if row["cause"] == "night" and row["group_after"] == "seer_inferred"
            )

        unscheduled = summary(after)
        self.assertEqual(unscheduled["unscheduled_pairs"], 1)
        self.assertEqual(unscheduled["pair_coverage"]["denominator"], 0)
        invalid = summary(before, after)
        self.assertEqual(invalid["unscheduled_pairs"], 0)
        self.assertEqual(invalid["pair_coverage"], {"numerator": 0, "denominator": 1, "rate": 0})
        self.assertEqual(invalid["target_coverage"], {"numerator": 0, "denominator": 2, "rate": 0})
        self.assertIsNone(invalid["mean_brier_after"])
        self.assertEqual(invalid["scored_games"], 0)
        self.assertIsNone(invalid["brier_change_interval_95"])

    def test_brier_interval_resamples_deals_and_weights_paired_targets(self):
        state = through_night("P4")

        def game(game_id, deal_id, seats, before, after, *, repeat=1):
            responses = {
                probe["id"]: dict.fromkeys(
                    probe["targets"], after if probe["decision_id"].endswith(":night") else before,
                )
                for probe in checkpoints(state)
                if probe["stage"] == "after_reveal" and probe["seat"] in seats
            }
            return run_scoring(state, responses, game_id=game_id, deal_id=deal_id, repeat=repeat)

        games = [
            game("first", "a", {"P4"}, 0, 100),
            game("repeat", "a", {"P4"}, 0, 100, repeat=2),
            game("second", "b", {"P4", "P5", "P6"}, 100, 0),
        ]
        rows = pilot_report(games, bootstrap_samples=100, seed=42)["reveal_revisions"]["by_model_role"]
        night = next(row for row in rows if row["cause"] == "night" and row["role"] == "villager")
        self.assertEqual(night["scored_games"], 3)
        self.assertEqual(night["scored_deals"], 2)
        self.assertEqual(night["target_coverage"]["numerator"], 20)
        self.assertAlmostEqual(night["mean_brier_change"], -0.1)
        self.assertEqual(night["brier_change_interval_95"], [-0.5, 0.5])
