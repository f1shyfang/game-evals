import json
from pathlib import Path

import pytest

from game_evals.experiment import load_experiment
from game_evals.games.hanabi.bot import BOT_VERSION
from game_evals.live_runner import freeze_live
from game_evals.plan_live import live_workload


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def freeze(name, **overrides):
    config = load_experiment(EXPERIMENTS / f"{name}.toml")
    snapshot, _ = freeze_live({**config, **overrides}, EXPERIMENTS)
    return snapshot


@pytest.mark.parametrize(("name", "game_count", "seat_count"), [
    ("hanabi", 18, 2),
    ("hanabi_tournament", 30, 2),
    ("werewolf", 21, 7),
    ("live_avalon", 108, 6),
    ("live_avalon_tournament", 180, 5),
])
def test_live_workload_projects_frozen_design(name, game_count, seat_count):
    snapshot = freeze(name)
    workload = live_workload(None, "unused", snapshot)
    assert json.loads(json.dumps(workload, allow_nan=False)) == workload
    assert workload["scheduled_games"] == game_count
    assert workload["games_by_repeat"] == {"1": game_count}
    assert len(workload["seat_assignments"]) == seat_count
    assert all(sum(counts.values()) == game_count for counts in workload["seat_assignments"].values())
    assert workload["requests"] == {
        "count_kind": "dynamic",
        "action_requests": None,
        "probe_requests": None,
        "max_actions_per_game": None,
    }
    for row, frozen in zip(workload["lineups"], snapshot["schedule"], strict=True):
        for field in ("game_id", "deal_id", "match_id", "lineup"):
            assert row[field] == frozen[field]
        assert row["repeat"] == 1
        assert {"deal", "roles", "spy_seats", "opposing_roles", "compared_seats"}.isdisjoint(row)
        if snapshot["game"] == "hanabi":
            assert row["starting_seat"] == frozen["starting_seat"]
        elif snapshot.get("format") == "tournament":
            for field in ("model_pair", "faction", "composition", "scheduled_fields"):
                assert row[field] == frozen[field]
        else:
            assert row["focal_role"] == frozen["focal_role"]
            assert row["lineup"][row["focal_seat"]] == row["candidate"]


def test_hanabi_bot_only_repeats_include_both_bot_seats():
    snapshot = freeze(
        "hanabi_tournament", deal_seeds=[11], pairing_scope="bot_only", repeats=2, max_actions=5,
    )
    workload = live_workload(None, "unused", snapshot)
    assert workload["scheduled_games"] == 12
    assert workload["repeats"] == 2
    assert workload["games_by_repeat"] == {"1": 6, "2": 6}
    expected_seat = {BOT_VERSION: 6, **dict.fromkeys(snapshot["models"], 2)}
    assert workload["seat_assignments"] == {"0": expected_seat, "1": expected_seat}
    assert workload["requests"]["max_actions_per_game"] == 5
    for row in workload["lineups"]:
        assert row["lineup"].count(BOT_VERSION) == 1
        assert row["game_id"].endswith(f"/repeat-{row['repeat']}")


def test_avalon_tournament_keeps_distinct_opposition_rotations():
    snapshot = freeze(
        "live_avalon_tournament", deal_seeds=[51], current_field=["gpt-6-luna", "gpt-5-nano"],
    )
    rows = live_workload(None, "unused", snapshot)["lineups"]
    rotated = [row for row in rows if "/opposition-" in row["match_id"]]
    assert rotated
    for row in rotated:
        assert row["scheduled_fields"] == ["current"]
        base_match = row["match_id"].split("/opposition-")[0]
        assert any(
            other["match_id"] == base_match and other["scheduled_fields"] == ["fixed_reference"]
            for other in rows
        )
