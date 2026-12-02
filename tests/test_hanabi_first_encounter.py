"""First-encounter tournament eligibility, coverage, and matched outcomes."""

from pathlib import Path

import pytest

from game_evals.experiment import create_run
from game_evals.games.hanabi.bot import BOT_VERSION
from game_evals.runner import execute_run, get_snapshot, score_run
from game_evals.scoring.tournament import hanabi_tournament_report
from game_evals.store import open_store

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "hanabi_tournament.toml"
SETTINGS = {"bootstrap_samples": 30, "bootstrap_seed": 4}
SPLIT = 'development_field = ["a"]\nheld_out_partners = ["x"]\n'


def config(path, fields, *, requested_models="", format_name="tournament"):
    source = EXPERIMENT.read_text()
    model_line = next(line for line in source.splitlines() if line.startswith("models = "))
    source = source.replace(model_line, 'models = ["a", "b", "x"]')
    source = source.replace('format = "tournament"', f'format = "{format_name}"')
    source = source.replace("deal_seeds = [11, 12]", "deal_seeds = [11]")
    path.write_text(source.replace("[checkpoints]", f"{fields}\n[checkpoints]") + requested_models)
    return path


@pytest.mark.parametrize(("fields", "error"), [
    ('development_field = ["a"]\n', "held_out_partners"),
    ('held_out_partners = ["x"]\n', "development_field"),
    (SPLIT.replace('["x"]', "[]"), "held_out_partners"),
    (SPLIT.replace('["x"]', '["x", "x"]'), "held_out_partners"),
    (SPLIT.replace('["a"]', '["a", "a"]'), "development_field"),
    (SPLIT.replace('["x"]', '["outside-roster"]'), "held_out_partners"),
    (SPLIT.replace('["x"]', f'["{BOT_VERSION}"]'), "held_out_partners"),
    (SPLIT.replace('["x"]', '["a"]'), "disjoint"),
])
def test_first_encounter_rejects_invalid_partner_splits(tmp_path, fields, error):
    with open_store(":memory:") as db, pytest.raises(ValueError, match=error):
        create_run(db, config(tmp_path / "hanabi.toml", fields))


def test_first_encounter_rejects_alias_overlap_and_pilot_configs(tmp_path):
    path = tmp_path / "hanabi.toml"
    aliases = '\n[requested_models]\na = "same"\nb = "b"\nx = "same"\n'
    with open_store(":memory:") as db:
        with pytest.raises(ValueError, match="requested model IDs"):
            create_run(db, config(path, SPLIT, requested_models=aliases))
        with pytest.raises(ValueError, match="require a Hanabi tournament"):
            create_run(db, config(path, SPLIT, format_name="pilot"))


def test_first_encounter_scores_from_the_saved_split_and_retains_ordinary_runs(tmp_path):
    path = tmp_path / "hanabi.toml"
    with open_store(":memory:") as db:
        ordinary_id = create_run(db, config(path, ""))
        run_id = create_run(db, config(path, SPLIT))
        config(path, SPLIT.replace('["x"]', '["b"]'))
        snapshot = get_snapshot(db, run_id)
        assert snapshot["development_field"] == ["a"]
        assert snapshot["held_out_partners"] == ["x"]
        assert snapshot["schedule"] == get_snapshot(db, ordinary_id)["schedule"]

        pending = score_run(db, run_id, SETTINGS)["report"]["first_encounter"]
        score = pending["models"]["a"]["partner_scores"][0]
        assert [row["scheduled_games"] for row in score["by_seat"]] == [1, 1]
        assert [row["incomplete_games"] for row in score["by_seat"]] == [1, 1]
        assert score["seat_balanced_outcome"]["estimate"] is None
        assert pending["models"]["a"]["partners_missing_matched_cases"] == ["x"]

        execute_run(db, run_id)
        saved = score_run(db, run_id, SETTINGS)
        assert saved["scorer_version"] == "hanabi-live-scorer-v8"
        evidence = saved["report"]["first_encounter"]
        assert evidence["held_out_partners"] == ["x"]
        assert set(evidence["models"]) == {"a", "b"}
        assert len(saved["report"]["ordered_pairings"]) == 15
        cases = saved["report"]["measurements"]["games"][0]["forecast_cases"]
        stored = db.execute(
            """SELECT game, checkpoint, seat, model, task FROM requests
               WHERE run_id = ? AND condition = 'probe'""", (run_id,),
        ).fetchall()
        assert len(cases) == len(stored) > 0
        assert {(case["game_id"], case["checkpoint_id"], case["seat"], case["model"], case["metric"])
                for case in cases} == {
            (row["game"], row["checkpoint"], int(row["seat"]), row["model"], row["task"])
            for row in stored
        }
        assert {case["seat"] for case in cases if case["model"] == case["partner"]} == {0, 1}
        provenance = saved["report"]["measurements"]["operating"]["acting"]["attempt_provenance"]
        assert {row["requested_model"] for row in provenance} == {"a", "b", "x", BOT_VERSION}
        bot_usage, = [row for row in provenance if row["requested_model"] == BOT_VERSION]
        assert bot_usage["pricing_basis"] == "reference bot (no charge)"
        assert bot_usage["cost_usd"] == 0
        seat_balanced = evidence["models"]["a"]["partner_scores"][0]["seat_balanced_outcome"]
        assert seat_balanced["cases"] == seat_balanced["clusters"] == 1
        assert seat_balanced["estimate"] is not None
        assert seat_balanced["interval_95"] is None
        for profile in saved["report"]["measurements"]["capability_profile"]:
            assert profile["capabilities"]["adaptability"] == {"status": "unmeasured"}

        ordinary = score_run(db, ordinary_id, SETTINGS)
        assert ordinary["scorer_version"] == "hanabi-live-scorer-v8"
        assert "first_encounter" not in ordinary["report"]


def game(deal, first, second, score, *, repeat=1):
    return {
        "game": "hanabi", "game_id": f"{deal}/{first}/{second}/{repeat}",
        "deal_id": deal, "match_id": deal, "lineup": [first, second], "repeat": repeat,
        "status": "complete" if score is not None else "incomplete", "team_score": score,
        "bot_version": BOT_VERSION if BOT_VERSION in (first, second) else None,
    }


def test_first_encounter_requires_common_deals_repeats_and_seats():
    games = [
        game("d1", "a", "x", 10), game("d1", "x", "a", 14),
        game("d2", "a", "x", 20), game("d2", "x", "a", 24),
        game("d3", "a", "x", 25), game("d3", "x", "a", None),
        game("d4", "a", "x", 23), game("d4", "x", "a", 22, repeat=2),
        game("d1", "b", "x", 8), game("d1", "x", "b", 12),
        game("d2", "b", "x", 16), game("d2", "x", "b", 20),
        game("d3", "b", "x", 11), game("d3", "x", "b", 13),
        game("d1", "a", "y", 2), game("d1", "y", "a", 6),
        game("d2", "a", "y", 8),
        game("d1", "b", "y", 0), game("d1", "y", "b", 4),
        game("d1", "a", "a", 25), game("d1", "x", "y", 25),
        game("d1", "a", BOT_VERSION, 25), game("d1", BOT_VERSION, "a", 25),
    ]
    report = hanabi_tournament_report(
        games, candidates=("a", "b", "x", "y"), fixed_field=("a", "b"), current_field=("a", "b"),
        first_encounter={"held_out_partners": ["x", "y"], "development_field": ["a"]},
        samples=100, seed=0,
    )["first_encounter"]
    assert set(report["models"]) == {"a", "b"}
    candidate = report["models"]["a"]
    assert [row["partner"] for row in candidate["partner_scores"]] == ["x", "y"]
    x_score = candidate["partner_scores"][0]
    assert [row["lineup"] for row in x_score["by_seat"]] == [["a", "x"], ["x", "a"]]
    assert [row["completed_games"] for row in x_score["by_seat"]] == [4, 3]
    assert x_score["unmatched_completed_games_by_seat"] == [2, 1]
    assert x_score["seat_balanced_outcome"] == {
        "estimate": 17, "interval_95": [12, 22], "clusters": 2, "cases": 2,
    }
    assert candidate["equal_partner_outcome"]["estimate"] == 8
    assert candidate["excluded_matched_cases_by_partner"] == {"x": 1, "y": 0}
    x_difference = report["paired_differences"][0]
    assert (x_difference["left"], x_difference["right"], x_difference["partner"]) == ("a", "b", "x")
    assert [row["cases"] for row in x_difference["by_seat"]] == [3, 2]
    assert x_difference["estimate"] == 3
    assert x_difference["right_excluded"] == 1
    assert x_difference["interval_95"] == [2, 4]
    assert report["field_differences"][0]["estimate"] == 2
