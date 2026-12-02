"""Offline tournament scoring over saved pilot and bot-control games."""

import json
from pathlib import Path

import pytest

from game_evals import hanabi_reuse
from game_evals.experiment import create_run
from game_evals.games.hanabi.bot import BOT_VERSION
from game_evals.live_games import binding
from game_evals.live_runner import play_game
from game_evals.providers import OfflineAdapter
from game_evals.runner import execute_run, get_snapshot, score_run
from game_evals.store import encode, open_store

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
SETTINGS = {"bootstrap_samples": 8, "bootstrap_seed": 4}


def create_hanabi_run(db, directory, format_name, *, options="", repeats=1):
    filename = "hanabi.toml" if format_name == "pilot" else "hanabi_tournament.toml"
    path = directory / filename
    source = (EXPERIMENTS / filename).read_text().replace("deal_seeds = [11, 12]", "deal_seeds = [11]")
    source = source.replace("repeats = 1", f"repeats = {repeats}")
    source = source.replace("[checkpoints]", f"{options}\n[checkpoints]")
    path.write_text(source)
    return create_run(db, path)


def score(db, pilot, tournament):
    result = hanabi_reuse.score_hanabi_tournament(db, pilot, tournament, SETTINGS)
    assert (result["pilot_run_id"], result["tournament_run_id"]) == (pilot, tournament)
    assert result["settings"] == SETTINGS
    json.dumps(result, allow_nan=False)
    return result["report"]


def test_bot_only_scoring_combines_saved_metrics_and_keeps_repeat_slots(tmp_path, monkeypatch):
    with open_store(":memory:") as db:
        pilot = create_hanabi_run(db, tmp_path, "pilot")
        tournament = create_hanabi_run(
            db, tmp_path, "tournament", options='pairing_scope = "bot_only"', repeats=2,
        )
        assert execute_run(db, pilot)["status"] == "completed"
        assert execute_run(db, tournament)["status"] == "completed"
        standalone = score_run(db, tournament, SETTINGS)["report"]

        def unexpected_dispatch(*args, **kwargs):
            pytest.fail("Offline scoring started a provider adapter")

        monkeypatch.setattr("game_evals.runner.adapter_for", unexpected_dispatch)
        before = db.total_changes
        report = score(db, pilot, tournament)
        assert db.total_changes == before

    rows = report["ordered_pairings"]
    assert len(rows) == 15
    assert all(row["completed_games"] == (2 if BOT_VERSION in row["lineup"] else 1) for row in rows)
    assert [row for row in rows if BOT_VERSION in row["lineup"]] == [
        row for row in standalone["ordered_pairings"] if BOT_VERSION in row["lineup"]
    ]
    provenance = report["provenance"]
    assert len(provenance["games"]) == 21
    assert provenance["overlapping_games"] == 0
    assert provenance["coverage"]["pilot"]["selected_completed_games"] == 9
    assert provenance["coverage"]["tournament"]["selected_completed_games"] == 12
    origin_by_game = {row["game_id"]: row["source_run_id"] for row in provenance["games"]}
    forecasts = report["measurements"]["games"][0]["forecast_cases"]
    assert {origin_by_game[row["game_id"]] for row in forecasts} == {pilot, tournament}
    assert report["model_versions"] == standalone["model_versions"]


def test_full_tournament_uses_pilot_on_ties_and_completed_tournament_for_gaps(tmp_path):
    with open_store(":memory:") as db:
        pilot = create_hanabi_run(db, tmp_path, "pilot")
        tournament = create_hanabi_run(db, tmp_path, "tournament", repeats=2)
        # Complete just the first pilot game and leave the others unplayed.
        snapshot = get_snapshot(db, pilot)
        play_game(db, pilot, snapshot["schedule"][0], binding(snapshot), snapshot, OfflineAdapter(), None)
        assert execute_run(db, tournament)["status"] == "completed"
        report = score(db, pilot, tournament)

    provenance = report["provenance"]
    assert len(provenance["games"]) == 30
    assert provenance["overlapping_games"] == 9
    assert provenance["coverage"]["pilot"]["selected_completed_games"] == 1
    assert provenance["coverage"]["tournament"]["selected_completed_games"] == 29
    assert all(row["completed_games"] == 2 for row in report["ordered_pairings"])
    consistency = report["measurements"]["games"][0]["outcome_consistency"]
    assert consistency["scheduled_setups"] == consistency["repeated_setups"] == 15
    chosen_pilot, = [row for row in provenance["games"] if row["source_run_id"] == pilot]
    assert chosen_pilot["repeat"] == 1
    assert {row["status"] for row in chosen_pilot["available_sources"]} == {"complete"}
    assert any(
        row["repeat"] == 1 and row["source_run_id"] == tournament
        and [item["status"] for item in row["available_sources"]] == ["incomplete", "complete"]
        for row in provenance["games"]
    )


def update_snapshot(db, run_id, snapshot):
    with db:
        db.execute("UPDATE runs SET snapshot=? WHERE id=?", (encode(snapshot), run_id))


@pytest.mark.parametrize("field,value,error", [
    ("provider", "openai", "provider"),
    ("prompt_version", "different", "prompt_version"),
    ("rules_version", "different", "rules_version"),
    ("max_actions", 4, "max_actions"),
    ("partner_history_probe", True, "partner_history_probe"),
    ("checkpoints", {"playability_every": 5}, "checkpoints"),
])
def test_compatibility_uses_frozen_settings(tmp_path, field, value, error):
    with open_store(":memory:") as db:
        pilot = create_hanabi_run(db, tmp_path, "pilot")
        tournament = create_hanabi_run(db, tmp_path, "tournament")
        update_snapshot(db, tournament, {**get_snapshot(db, tournament), field: value})
        with pytest.raises(ValueError, match=error):
            score(db, pilot, tournament)


def test_requested_aliases_and_first_encounter_isolation(tmp_path):
    with open_store(":memory:") as db:
        pilot = create_hanabi_run(db, tmp_path, "pilot")
        tournament = create_hanabi_run(db, tmp_path, "tournament")
        snapshot = get_snapshot(db, tournament)
        first, second, *_ = snapshot["models"]
        snapshot["requested_models"][first] = "different-api-model"
        update_snapshot(db, tournament, snapshot)
        with pytest.raises(ValueError, match="requested_models"):
            score(db, pilot, tournament)

        snapshot["requested_models"][first] = first
        snapshot.update(development_field=[first], held_out_partners=[second])
        update_snapshot(db, tournament, snapshot)
        with pytest.raises(ValueError, match="score the tournament on its own"):
            score(db, pilot, tournament)


def test_saved_request_alias_must_match_the_source(tmp_path):
    with open_store(":memory:") as db:
        pilot = create_hanabi_run(db, tmp_path, "pilot")
        tournament = create_hanabi_run(db, tmp_path, "tournament")
        execute_run(db, pilot, stop_after=1)
        request = db.execute("SELECT id, request FROM requests WHERE condition='live'").fetchone()
        payload = {**json.loads(request["request"]), "model": "unexpected-api-model"}
        with db:
            db.execute("UPDATE requests SET request=? WHERE id=?", (encode(payload), request["id"]))
        with pytest.raises(ValueError, match="Saved Hanabi requests disagree with requested_models"):
            score(db, pilot, tournament)


def test_deal_matches_saved_initial_state_and_the_other_source(tmp_path):
    with open_store(":memory:") as db:
        pilot = create_hanabi_run(db, tmp_path, "pilot")
        tournament = create_hanabi_run(db, tmp_path, "tournament")
        snapshot = get_snapshot(db, tournament)
        for entry in snapshot["schedule"]:
            deck = entry["deal"]["deck"]
            other = next(i for i, card in enumerate(deck) if card != deck[0])
            deck[0], deck[other] = deck[other], deck[0]
        update_snapshot(db, tournament, snapshot)
        with pytest.raises(ValueError, match="Saved Hanabi initial state"):
            score(db, pilot, tournament)

        with db:
            db.executemany(
                "UPDATE live_games SET initial_state=? WHERE run_id=? AND game=?",
                [(encode(binding(snapshot).new_game(row)), tournament, row["game_id"])
                 for row in snapshot["schedule"]],
            )
        with pytest.raises(ValueError, match="same frozen deals"):
            score(db, pilot, tournament)


def test_combined_read_uses_one_database_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "hanabi.sqlite3"
    with open_store(path) as db, open_store(path) as writer:
        pilot = create_hanabi_run(db, tmp_path, "pilot")
        tournament = create_hanabi_run(db, tmp_path, "tournament")
        game_id = get_snapshot(db, tournament)["schedule"][-1]["game_id"]
        original = hanabi_reuse.read_live_game
        changed = False

        def read_with_concurrent_write(*args):
            nonlocal changed
            if not changed:
                with writer:
                    writer.execute(
                        "INSERT INTO live_sessions VALUES (?, ?, 60, 2)", (tournament, game_id),
                    )
                changed = True
            return original(*args)

        monkeypatch.setattr(hanabi_reuse, "read_live_game", read_with_concurrent_write)
        assert score(db, pilot, tournament)["timing"]["games"][game_id]["wall_seconds"] is None
        assert score(db, pilot, tournament)["timing"]["games"][game_id]["wall_seconds"] == 60
