"""Check the replay plan against schedules frozen by the normal run setup."""

import json
from pathlib import Path

from game_evals.experiment import create_run
from game_evals.plan_replay import replay_workload
from game_evals.runner import get_snapshot
from game_evals.store import open_store

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def test_fixture_workload_uses_only_requests_for_the_selected_run():
    with open_store(":memory:") as db:
        config = EXPERIMENTS / "avalon_replay.toml"
        run_id = create_run(db, config)
        create_run(db, config)
        snapshot = get_snapshot(db, run_id)
        assert snapshot["request_count"] == 2
        snapshot["request_count"] = 99

        summary = replay_workload(db, run_id, snapshot)
        assert db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0] == 0

    assert summary == {
        "logical_requests": 2,
        "checkpoints": 1,
        "seats": 1,
        "checkpoint_seats": 1,
        "by_game": {
            "1aKReQ": {"logical_requests": 2, "checkpoints": 1, "seats": 1, "checkpoint_seats": 1},
        },
        "by_model": {"gpt-5-nano": 2},
        "by_condition": {"actions_only": 1, "with_dialogue": 1},
        "by_repeat": {"1": 2},
    }
    assert json.loads(json.dumps(summary)) == summary


def test_clue_workload_counts_extra_conditions_without_extra_checkpoint_seats():
    with open_store(":memory:") as db:
        run_id = create_run(db, EXPERIMENTS / "avalon_replay_clue_dev.toml")
        snapshot = get_snapshot(db, run_id)
        summary = replay_workload(db, run_id, snapshot)

    assert summary["logical_requests"] == snapshot["request_count"] == 1350
    assert summary["checkpoints"] == 36
    assert summary["seats"] == 10
    assert summary["checkpoint_seats"] == 72
    assert summary["by_condition"] == {
        "actions_only": 648, "clue_omitted": 27, "clue_present": 27, "with_dialogue": 648,
    }
    assert summary["by_model"] == {"gpt-5-nano": 450, "gpt-5.6-luna": 450, "gpt-6-luna": 450}
    assert summary["by_repeat"] == {"1": 450, "2": 450, "3": 450}
    assert [(game, counts["logical_requests"]) for game, counts in summary["by_game"].items()] == [
        ("1aKReQ", 486), ("6dBXa7", 180), ("DbDxbl", 306), ("QdJ2dO", 252), ("zbq2dp", 126),
    ]
    assert summary["by_game"]["1aKReQ"] == {
        "logical_requests": 486, "checkpoints": 13, "seats": 2, "checkpoint_seats": 26,
    }
