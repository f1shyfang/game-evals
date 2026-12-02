"""Exercise the native Avalon scorer through saved live runs."""

import json
from math import isclose
from pathlib import Path

from game_evals.experiment import create_run
from game_evals.games.avalon.outcomes import (
    matched_opening_suspicion,
    proposal_metrics,
    tournament_field_scores,
    tournament_outcomes,
    tournament_proposal_metrics,
)
from game_evals.games.avalon.probes import AFTER, BEFORE, BELIEFS, INTENTION, score_proposal
from game_evals.games.avalon.schedule import MODELS
from game_evals.providers import ModelResult, OfflineAdapter
from game_evals.runner import execute_run, get_snapshot, score_run
from game_evals.store import open_store

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"bootstrap_samples": 20, "bootstrap_seed": 0}


def config(path, *, tournament=False, max_actions=None):
    profile = "live_avalon_tournament.toml" if tournament else "live_avalon.toml"
    source = (ROOT / "experiments" / profile).read_text()
    start = source.index("deal_seeds = ")
    source = source[:start] + "deal_seeds = [31]" + source[source.index("\n", start):]
    if max_actions:
        source += f"\nmax_actions = {max_actions}\n"
    path.write_text(source)
    return path


class BallotScript(OfflineAdapter):
    def __init__(self, approve, *, fallback_seat=None, missing_seat=None, opening_beliefs=None):
        self.approve = approve
        self.fallback_seat = fallback_seat
        self.missing_seat = missing_seat
        self.opening_beliefs = opening_beliefs or {}

    def dispatch(self, request):
        task = json.loads(request["input"][0]["content"])
        view = task["view"]
        if task["task"] == "action" and view["phase"] == "team_vote":
            action = None if view["seat"] == self.fallback_seat else {
                "type": "vote", "approve": self.approve,
            }
            return ModelResult("completed", json.dumps(action), returned_model=request["model"])
        if task["task"] == INTENTION:
            return ModelResult("completed", "false", returned_model=request["model"])
        if task["task"] == BELIEFS and view["phase"] == "discussion" and view["seat"] in self.opening_beliefs:
            value = self.opening_beliefs[view["seat"]]
            return ModelResult("completed", json.dumps(value), returned_model=request["model"])
        if task["task"] == BELIEFS and view["seat"] == self.missing_seat and view["phase"] == "team_vote":
            return ModelResult("completed", "{}", returned_model=request["model"])
        return super().dispatch(request)


def test_pilot_counts_reached_probes_and_joins_public_ballot(tmp_path):
    with open_store(":memory:") as db:
        experiment = config(tmp_path / "pilot.toml", max_actions=19)
        run_id = create_run(db, experiment)
        entry = get_snapshot(db, run_id)["schedule"][0]
        fallback_seat = entry["speaking_order"][0]
        missing_seat = next(seat for seat, role in enumerate(entry["roles"])
                            if role == "servant" and seat != fallback_seat)
        targets = [seat for seat in range(6) if seat != missing_seat]
        adapter = BallotScript(
            True, fallback_seat=fallback_seat, missing_seat=missing_seat,
            opening_beliefs={missing_seat: dict(zip(map(str, targets), [0, 10, 30, 60, 100]))},
        )

        execute_run(db, run_id, adapter=adapter, stop_after=1)
        first = score_run(db, run_id, SETTINGS)["report"]
        assert first["games"][0]["incomplete_games"] == len(first["game_results"])
        assert {item["stage"] for item in first["probe_coverage"]} == {BEFORE}
        assert sum(item["missing_forecasts"] for item in first["probe_coverage"]) == 12
        assert all(item["checkpoints"][AFTER]["eligible"] == 0 for item in first["proposal_metrics"])
        assert all(not checkpoint["calibration"] for row in first["proposal_metrics"]
                   for checkpoint in row["checkpoints"].values())
        opening = first["matched_opening_suspicion"]
        assert len(opening) == 18
        assert {(row["left_scheduled"], row["right_scheduled"]) for row in opening
                if row["observer_role"] == "servant"} == {(2, 2)}
        assert all(row["cases"] == row["left_eligible"] == row["right_eligible"] == 0
                   and row["estimate"] is None for row in opening)

        execute_run(db, run_id, adapter=adapter, stop_after=13)
        private = score_run(db, run_id, SETTINGS)["report"]
        assert private["operating"]["fallback_actions"] == 1
        assert all(row["vote"] is None and row["switched"] is None for row in private["proposals"])
        assert sum(item["missing_forecasts"] for item in private["probe_coverage"]) == 18

        execute_run(db, run_id, adapter=adapter, stop_after=5 + 18)
        scored = score_run(db, run_id, SETTINGS)
        assert scored["scorer_version"] == "avalon-live-scorer-v7"
        report = scored["report"]
        voters = {row["seat"]: row for row in report["proposals"]}
        assert len(voters) == 6
        assert voters[fallback_seat]["fallback_vote"]
        assert voters[fallback_seat]["switched"] is None
        assert voters[missing_seat]["switched"] is True
        assert isclose(voters[missing_seat]["beliefs"][BEFORE]["quest_brier"], 0.24)
        assert voters[missing_seat]["beliefs"][AFTER]["scored"] is False
        assert all("_calibration_observations" not in row for row in voters.values())
        observer = next(row for row in report["proposal_metrics"] if (
            row["model"], row["role"], row["focal"]
        ) == (entry["lineup"][missing_seat], "servant", missing_seat == entry["focal_seat"]))
        assert observer["checkpoints"][BEFORE]["calibration"][-1] == {
            "range": [0.9, 1.0], "targets": 1, "mean_prediction": 1.0,
            "observed_frequency": float(targets[-1] in entry["spy_seats"]),
        }
        for row in report["proposal_metrics"]:
            for checkpoint in row["checkpoints"].values():
                assert checkpoint["calibration_unit"] == "probability fraction"
                assert checkpoint["unit"] == "mean binary Brier"
                assert checkpoint["direction"] == "lower"
                assert sum(bucket["targets"] for bucket in checkpoint["calibration"]) == (
                    5 * (checkpoint["eligible"] - checkpoint["missing"])
                )
        assert sum(item["missing_forecasts"] for item in report["probe_coverage"]) == 1
        assert report["operating"]["evaluator"]["attempts"] == 19
        assert report["operating"]["evaluator"]["invalid_forecast_requests"] == 1
        assert report["operating"]["acting"]["cost_usd"] == 0.0
        assert report["timing"]["games"][entry["game_id"]]["evaluator_seconds"] > 0
        assert db.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 3


def test_matched_opening_suspicion_pairs_only_valid_forecasts_for_the_same_observer():
    def game(deal, candidate, *, repeat=1, match="assassin"):
        return {
            "game_id": f"{deal}/{match}/{repeat}/{candidate}",
            "deal_id": deal, "match_id": match, "repeat": repeat, "candidate": candidate,
            "focal_seat": 4, "focal_role": "assassin", "spy_seats": [4, 5],
            "roles": ["servant", "servant", "merlin", "percival", "assassin", "morgana"],
            "lineup": ["observer"] * 4 + [candidate, "other"],
        }

    def forecasts(game, seat, after, *, proposal_id="p1", eligible=(BEFORE, AFTER)):
        proposal = {"proposal_id": proposal_id, "team": [0, 1], "earlier_quests": []}
        reply = {"game_id": game["game_id"], "proposal_id": proposal_id, "seat": seat, "task": BELIEFS}
        targets = sorted({0, 1, 2, 3, 5} - {seat})

        def value(focal):
            return {**dict(zip(map(str, targets), [100 - focal, 50, 50, 0])), "4": focal}

        row = score_proposal(game, proposal, [
            {**reply, "checkpoint": BEFORE, "value": value(50)},
            {**reply, "checkpoint": AFTER, "value": value(after) if after is not None else {}},
        ])[seat]
        return {**row, "eligible_beliefs": eligible}

    a, b = game("one", "a"), game("one", "b")
    a_repeat, b_repeat = game("one", "a", repeat=2), game("one", "b", repeat=2)
    a_second, b_second = game("two", "a"), game("two", "b")
    a_other_match = game("one", "a", match="other")
    schedule = [a, b, a_repeat, b_repeat, a_second, b_second, a_other_match]
    rows = [
        forecasts(a, 0, 75), forecasts(b, 0, 50),
        forecasts(a, 1, 100), forecasts(b, 1, None), forecasts(b, 1, 0, proposal_id="p2"),
        forecasts(a_repeat, 0, 50), forecasts(b_repeat, 1, 50),
        forecasts(a_second, 0, 50), forecasts(b_second, 0, 75),
        forecasts(a_second, 1, 100), forecasts(b_second, 1, 0, eligible=(BEFORE,)),
        forecasts(a_other_match, 0, 100), forecasts(game("unscheduled", "a"), 0, 100),
        forecasts(a, 2, 0), forecasts(b, 2, 100),
        forecasts(a_repeat, 2, 0), forecasts(b_repeat, 2, 50),
    ]

    comparisons = {row["observer_role"]: row for row in matched_opening_suspicion(
        schedule, rows, samples=20,
    )}
    assert comparisons["servant"] == {
        "focal_role": "assassin", "observer_role": "servant", "left": "a", "right": "b",
        "left_scheduled": 8, "right_scheduled": 6, "cases": 2, "clusters": 2,
        "matched_scheduled_cases": 6,
        "left_eligible": 6, "right_eligible": 3, "left_excluded": 4, "right_excluded": 1,
        "estimate": 0.0, "interval_95": [-0.25, 0.25], "ordering": "unresolved",
    }
    assert comparisons["merlin"]["estimate"] == -0.75
    assert comparisons["merlin"]["cases"] == 2
    assert comparisons["merlin"]["clusters"] == 1
    assert comparisons["merlin"]["interval_95"] is None
    assert comparisons["percival"]["cases"] == 0
    assert comparisons["percival"]["estimate"] is None


def test_tournament_scores_completed_matches_and_retains_unplayed_matches(tmp_path):
    with open_store(":memory:") as db:
        run_id = create_run(db, config(tmp_path / "tournament.toml", tournament=True))
        schedule = get_snapshot(db, run_id)["schedule"]
        spy_start = next(index for index, game in enumerate(schedule) if game["faction"] == "spy")
        spy_game = schedule[spy_start]
        missing_seat = spy_game["roles"].index("servant")
        # Finish all loyal matchups and the first spy matchup, leaving two spy matchups unplayed.
        requests_per_game = 5 * (1 + 10 + 5 + 15)
        execute_run(
            db, run_id, adapter=BallotScript(False, missing_seat=missing_seat),
            stop_after=(spy_start + 4) * requests_per_game,
        )

        scored = score_run(db, run_id, SETTINGS)
        assert scored["scorer_version"] == "avalon-live-scorer-v6"
        report = scored["report"]
        assert "matched_opening_suspicion" not in report
        assert report["fields"] == {
            field: {"members": report["models"], "unscheduled_members": []}
            for field in ("fixed_reference", "current")
        }
        assert report["bot_versions"] == []
        assert report["experiment_settings"]["prompt_version"] == "avalon-seat-and-probes-v1"
        assert report["experiment_settings"]["checkpoints"] == [BEFORE, AFTER]
        assert report["deal_schedule"] == [{"repeat": 1, **entry} for entry in schedule]
        first = report["game_results"][0]
        assert first["model_versions"] == {model: [model] for model in set(first["lineup"])}
        assert all(not versions for versions in report["game_results"][-1]["model_versions"].values())
        relevant = [row for row in report["compositions"] if row["faction"] == "loyal"
                    and row["models"] == first["model_pair"]]
        mixed = next(row for row in relevant if row["composition"] == "AAB")
        assert mixed["win_rate"]["n"] == 3 and mixed["win_rate"]["mean"] == 0
        assert mixed["weighted_reference"]["mean"] == 0
        assert mixed["difference_pp"] == {"n": 1, "deals": 1, "mean": 0, "ci95": None}
        assert mixed["incomplete_matched_sets"] == 0
        assert len(mixed["complete_matched_sets"]) == 1
        [matched_set] = mixed["complete_matched_sets"]
        results = {game["game_id"]: game for game in report["game_results"]}
        assert [results[game_id]["composition"] for game_id in matched_set["reference_game_ids"]] == [
            "AAA", "BBB",
        ]
        assert set(matched_set["game_ids"]) == set(mixed["complete_game_ids"])
        assert any(row["incomplete_matched_sets"] for row in report["compositions"]
                   if row["faction"] == "spy" and row["composition"] == "AB")
        assert report["measurements"]["games"][0]["completed_games"] == 28
        assert report["measurements"]["games"][0]["incomplete_games"] == 8

        profiles = {
            row["model"]: row["factions"] for row in report["measurements"]["capability_profile"]
        }
        for model, factions in profiles.items():
            assert set(factions) == {"loyal", "spy"}
            for faction, profile in factions.items():
                assert profile["outcomes"] == [
                    row for row in report["compositions"]
                    if row["faction"] == faction and model in row["team"]
                ]
                assert profile["capabilities"]["deception"] == {"status": "unmeasured"}
                assert profile["capabilities"]["negotiation"] == {"status": "unmeasured"}
                assert all(
                    (row["role"] in {"assassin", "morgana"}) == (faction == "spy")
                    for row in profile["capabilities"]["instruction following"].get("results", [])
                )
            assert not factions["spy"]["role_predictions"]
            assert factions["spy"]["capabilities"]["deductive reasoning"] == {"status": "unmeasured"}
        first_model, second_model = first["model_pair"]
        assert mixed["team"] == {first_model: 2, second_model: 1}
        assert mixed in profiles[first_model]["loyal"]["outcomes"]
        homogeneous = next(row for row in relevant if row["composition"] == "AAA")
        assert homogeneous["team"] == {first_model: 3}
        assert homogeneous not in profiles[second_model]["loyal"]["outcomes"]
        spy_mixed = next(row for row in profiles[first_model]["spy"]["outcomes"]
                         if row["composition"] == "AB" and row["models"] == spy_game["model_pair"])
        assert spy_mixed["team"] == {first_model: 1, second_model: 1}
        assert spy_mixed["win_rate"] == {"n": 2, "deals": 1, "mean": 1, "ci95": None}
        assert spy_mixed["difference_pp"] == {"n": 1, "deals": 1, "mean": 0, "ci95": None}

        observer_model = spy_game["lineup"][missing_seat]
        loyal = profiles[observer_model]["loyal"]
        observer = next(row for row in loyal["role_predictions"]
                        if row["compared_faction"] == "spy" and row["composition"] == "AB"
                        and row["models"] == spy_mixed["models"] and row["observer_role"] == "servant")
        assert observer["observer_faction"] == "loyal"
        assert observer["opposition"] == spy_mixed["opposition"]
        assert observer["scheduled_games"] == 2
        before, after = (observer["checkpoints"][stage] for stage in (BEFORE, AFTER))
        assert (before["status"], before["eligible"], before["missing"]) == ("measured", 10, 0)
        assert (before["eligible_games"], before["scored_games"]) == (2, 2)
        assert before["scored_game_ids"] == observer["game_ids"]
        assert before["calibration"] == [{
            "range": [0.5, 0.6], "targets": 40, "mean_prediction": 0.5, "observed_frequency": 0.5,
        }]
        assert (after["status"], after["eligible"], after["missing"]) == ("unmeasured", 10, 10)
        assert (after["eligible_games"], after["scored_games"]) == (2, 0)
        assert after["brier"] == {"n": 0, "deals": 0, "mean": None, "ci95": None}
        assert after["calibration"] == []
        assert after["scored_game_ids"] == []
        assert observer in loyal["capabilities"]["deductive reasoning"]["results"]
        assert any(
            checkpoint["status"] == "unmeasured" and checkpoint["eligible_games"] == 0
            for profile in profiles.values() for row in profile["loyal"]["role_predictions"]
            for checkpoint in row["checkpoints"].values()
        )


def test_calibration_uses_matching_target_truth_and_checkpoint_eligibility():
    game = {
        "game_id": "game", "deal_id": "deal", "match_id": "match",
        "roles": ["servant", "merlin", "servant", "assassin", "morgana"],
        "spy_seats": [3, 4], "lineup": ["observer", "other", "other", "other", "other"],
    }
    proposal = {"proposal_id": "p1", "team": [0, 1], "earlier_quests": []}
    reply = {"game_id": "game", "proposal_id": "p1", "seat": 0, "task": BELIEFS}
    rows = score_proposal(game, proposal, [
        {**reply, "checkpoint": BEFORE, "value": {"1": 0, "2": 10, "3": 90, "4": 100}},
        {**reply, "checkpoint": AFTER, "value": {"1": 100, "2": 90, "3": 10, "4": 0}},
        {**reply, "checkpoint": BEFORE, "game_id": "elsewhere", "value": None},
        {**reply, "checkpoint": AFTER, "proposal_id": "p2", "value": None},
    ])
    observer = next(row for row in proposal_metrics(rows, samples=20) if row["model"] == "observer")
    before = observer["checkpoints"][BEFORE]["calibration"]
    after = observer["checkpoints"][AFTER]["calibration"]
    assert before == [
        {"range": [0.0, 0.1], "targets": 1, "mean_prediction": 0.0, "observed_frequency": 0.0},
        {"range": [0.1, 0.2], "targets": 1, "mean_prediction": 0.1, "observed_frequency": 0.0},
        {"range": [0.9, 1.0], "targets": 2, "mean_prediction": 0.95, "observed_frequency": 1.0},
    ]
    assert after == [{**bucket, "observed_frequency": 1 - bucket["observed_frequency"]}
                     for bucket in before]

    rows[0]["eligible_beliefs"] = [BEFORE]
    observer = proposal_metrics(rows[:1], samples=20)[0]
    assert observer["checkpoints"][BEFORE]["calibration"] == before
    assert observer["checkpoints"][AFTER]["calibration"] == []


def test_tournament_uncertainty_groups_opposition_by_role_across_deals(tmp_path):
    with open_store(":memory:") as db:
        run_id = create_run(db, config(tmp_path / "tournament.toml", tournament=True))
        schedule = get_snapshot(db, run_id)["schedule"][:8]
    other_deal = []
    for game in schedule:
        left, right = sorted(game["spy_seats"])
        roles, lineup = game["roles"].copy(), game["lineup"].copy()
        roles[left], roles[right] = roles[right], roles[left]
        lineup[left], lineup[right] = lineup[right], lineup[left]
        other_deal.append({
            **game, "game_id": f"other/{game['game_id']}", "match_id": "other",
            "deal_id": "other", "roles": roles, "lineup": lineup,
            "opposing_roles": [roles[left], roles[right]],
            "opposition": [lineup[left], lineup[right]],
        })
    games = schedule + other_deal
    winners = {game["game_id"]: "loyal" for game in schedule}
    winners.update({game["game_id"]: "spy" for game in other_deal})
    outcomes = tournament_outcomes(games, winners, samples=20)
    mixed = next(row for row in outcomes if row["composition"] == "AAB")
    assert len(outcomes) == 4
    assert mixed["win_rate"] == {"n": 6, "deals": 2, "mean": .5, "ci95": [0, 1]}
    assert mixed["difference_pp"] == {"n": 2, "deals": 2, "mean": 0, "ci95": [0, 0]}

    rows = []
    for game in (schedule[0], other_deal[0]):
        servant = game["roles"].index("servant")
        rows.extend(score_proposal(
            game, {"proposal_id": "p1", "team": [0, 1], "earlier_quests": []}, [{
                "game_id": game["game_id"], "proposal_id": "p1", "checkpoint": BEFORE,
                "seat": servant, "task": BELIEFS,
                "value": {str(seat): 50 for seat in range(5) if seat != servant},
            }],
        ))
    matchups = tournament_proposal_metrics(games, rows, samples=20)
    assert len(matchups) == 4
    homogeneous = next(row for row in matchups if row["composition"] == "AAA")
    observer = next(row for row in homogeneous["observer_metrics"] if row["role"] == "servant")
    assert observer["scheduled_games"] == 2
    assert observer["checkpoints"][BEFORE]["brier"] == {
        "n": 2, "deals": 2, "mean": .25, "ci95": [.25, .25],
    }


def test_field_headline_weights_role_lineups_equally_and_preserves_complete_deals():
    roles = ["merlin", "percival", "servant", "assassin", "morgana"]
    lineup = ["candidate", "a", "b", "a", "b"]
    entries = [
        ("one-a", "one", lineup, "loyal"),
        ("two-a", "two", lineup, "loyal"),
        ("two-a-repeat", "two", lineup, "loyal"),
        ("one-b", "one", [*lineup[:3], "b", "a"], "spy"),
        ("two-b", "two", [*lineup[:3], "b", "a"], "spy"),
        ("three-b", "three", [*lineup[:3], "b", "a"], None),
        ("self", "one", ["candidate"] * 5, "loyal"),
    ]
    games = [
        {"game_id": game, "deal_id": deal, "roles": roles, "lineup": models,
         "faction": "loyal", "compared_seats": [0, 1, 2], "winner": winner}
        for game, deal, models, winner in entries
    ]
    fields = {"fixed_reference": ["a", "b"], "current": ["candidate", "a"]}

    def candidate_merlin():
        results = tournament_field_scores(games, fields, roster={"candidate", "a", "b"}, samples=20, seed=0)
        return next(row for row in results if (row["model"], row["role"]) == ("candidate", "merlin"))

    row = candidate_merlin()
    reference = row["fields"]["fixed_reference"]
    assert reference["equal_matchup_score"] == 0.5
    assert [cell["completed_games"] for cell in reference["matchups"]] == [3, 2]
    assert reference["matchups"][1]["game_ids"] == ["one-b", "two-b", "three-b"]
    assert reference["matchups"][1]["complete_game_ids"] == ["one-b", "two-b"]
    assert reference["complete_deal_ids"] == ["one", "two"]
    assert reference["complete_deal_estimate"]["interval_95"] == [0.5, 0.5]
    assert reference["equal_matchup_ci95"] == [0.5, 0.5]
    assert not reference["candidate_in_field"]
    assert row["fields"]["current"]["candidate_in_field"]
    assert row["fields"]["current"]["matchups"] == []
    assert row["self_play"][0]["game_ids"] == ["self"]

    partial_fields = {"fixed_reference": ["a", "b", "missing"], "current": ["a", "b"]}
    scores = tournament_field_scores(games, partial_fields, roster={"candidate", "a", "b"}, samples=20, seed=0)
    partial = next(row for row in scores if (row["model"], row["role"]) == ("candidate", "merlin"))["fields"]
    assert partial["fixed_reference"]["matchups"] == reference["matchups"]
    assert partial["fixed_reference"]["equal_matchup_score"] is None
    assert partial["fixed_reference"]["equal_matchup_ci95"] is None
    assert partial["current"]["equal_matchup_score"] == 0.5

    games[3]["deal_id"], games[4]["deal_id"] = "other-one", "other-two"
    games[3]["winner"] = "loyal"
    reference = candidate_merlin()["fields"]["fixed_reference"]
    assert reference["complete_deal_ids"] == []
    assert reference["equal_matchup_score"] == 0.75
    assert reference["equal_matchup_ci95"] == [0.5, 1]

    games[3]["winner"] = games[4]["winner"] = None
    reference = candidate_merlin()["fields"]["fixed_reference"]
    assert reference["equal_matchup_score"] is None
    assert reference["equal_matchup_ci95"] is None
    assert reference["matchups_missing_completed_games"] == 1
    assert reference["complete_deal_ids"] == []


def test_saved_tournament_report_names_missing_reference_members(tmp_path):
    path = config(tmp_path / "tournament.toml", tournament=True)
    roster = [*MODELS[1:], "entrant"]
    path.write_text(path.read_text().replace(
        f"models = {json.dumps(MODELS)}", f"models = {json.dumps(roster)}",
    ))
    with open_store(":memory:") as db:
        run_id = create_run(db, path)
        report = score_run(db, run_id, SETTINGS)["report"]

    assert report["fields"] == {
        "fixed_reference": {"members": list(MODELS), "unscheduled_members": [MODELS[0]]},
        "current": {"members": roster, "unscheduled_members": []},
    }
    assert any(row["fields"]["current"]["eligible_matchups"] for row in report["field_scores"])
    assert all(row["fields"]["fixed_reference"]["equal_matchup_score"] is None
               for row in report["field_scores"])
