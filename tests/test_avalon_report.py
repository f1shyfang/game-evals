"""Exercise the native Avalon scorer through saved live runs."""

import json
from math import isclose
from pathlib import Path

from game_evals.experiment import create_run
from game_evals.games.avalon.probes import AFTER, BEFORE, BELIEFS, INTENTION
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
    def __init__(self, approve, *, fallback_seat=None, missing_seat=None):
        self.approve = approve
        self.fallback_seat = fallback_seat
        self.missing_seat = missing_seat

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
        adapter = BallotScript(True, fallback_seat=fallback_seat, missing_seat=missing_seat)

        execute_run(db, run_id, adapter=adapter, stop_after=1)
        first = score_run(db, run_id, SETTINGS)["report"]
        assert first["games"][0]["incomplete_games"] == len(first["game_results"])
        assert {item["stage"] for item in first["probe_coverage"]} == {BEFORE}
        assert sum(item["missing_forecasts"] for item in first["probe_coverage"]) == 12
        assert all(item["checkpoints"][AFTER]["eligible"] == 0 for item in first["proposal_metrics"])

        execute_run(db, run_id, adapter=adapter, stop_after=13)
        private = score_run(db, run_id, SETTINGS)["report"]
        assert private["operating"]["fallback_actions"] == 1
        assert all(row["vote"] is None and row["switched"] is None for row in private["proposals"])
        assert sum(item["missing_forecasts"] for item in private["probe_coverage"]) == 18

        execute_run(db, run_id, adapter=adapter, stop_after=5 + 18)
        scored = score_run(db, run_id, SETTINGS)
        assert scored["scorer_version"] == "avalon-live-scorer-v2"
        report = scored["report"]
        voters = {row["seat"]: row for row in report["proposals"]}
        assert len(voters) == 6
        assert voters[fallback_seat]["fallback_vote"]
        assert voters[fallback_seat]["switched"] is None
        assert voters[missing_seat]["switched"] is True
        assert isclose(voters[missing_seat]["beliefs"][BEFORE]["quest_brier"], 0.24)
        assert voters[missing_seat]["beliefs"][AFTER]["scored"] is False
        assert sum(item["missing_forecasts"] for item in report["probe_coverage"]) == 1
        assert report["operating"]["evaluator"]["attempts"] == 19
        assert report["operating"]["evaluator"]["invalid_forecast_requests"] == 1
        assert report["operating"]["acting"]["cost_usd"] == 0.0
        assert report["timing"]["games"][entry["game_id"]]["evaluator_seconds"] > 0
        assert db.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == 3


def test_tournament_scores_completed_matches_and_retains_unplayed_matches(tmp_path):
    with open_store(":memory:") as db:
        run_id = create_run(db, config(tmp_path / "tournament.toml", tournament=True))
        # Each game reaches five rejected proposals. Stop after the first loyal matchup's eight games.
        requests_per_game = 5 * (1 + 10 + 5 + 15)
        execute_run(db, run_id, adapter=BallotScript(False), stop_after=8 * requests_per_game)

        report = score_run(db, run_id, SETTINGS)["report"]
        first = report["game_results"][0]
        relevant = [row for row in report["compositions"] if row["faction"] == "loyal"
                    and row["models"] == first["model_pair"]]
        mixed = next(row for row in relevant if row["composition"] == "AAB")
        assert mixed["win_rate"]["n"] == 3 and mixed["win_rate"]["mean"] == 0
        assert mixed["weighted_reference"]["mean"] == 0
        assert mixed["difference_pp"] == {"n": 1, "deals": 1, "mean": 0, "ci95": None}
        assert mixed["incomplete_matched_sets"] == 0
        assert any(row["incomplete_matched_sets"] for row in report["compositions"]
                   if row["faction"] == "spy" and row["composition"] == "AB")
        assert report["measurements"]["games"][0]["completed_games"] == 8
        assert report["measurements"]["games"][0]["incomplete_games"] == 28
        assert report["matchup_proposal_metrics"]
