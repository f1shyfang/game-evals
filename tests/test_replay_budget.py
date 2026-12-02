"""Score stored token-cap conditions without calling a provider."""

import json
from pathlib import Path

import pytest

from game_evals.experiment import create_run
from game_evals.providers import ModelResult, OfflineAdapter
from game_evals.repeat_export import export_repeat_selection
from game_evals.runner import execute_run, score_run
from game_evals.store import add_request, encode, finish_attempt, open_store, start_attempt


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "experiments" / "avalon_replay.toml"
SETTINGS = {"bootstrap_samples": 20, "bootstrap_seed": 0}
TARGETS = ("A", "B", "C", "D", "E")
UNIFORM = dict.fromkeys(TARGETS, 40)
PERFECT = {"A": 100, "B": 100, "C": 0, "D": 0, "E": 0}


def capped_config(tmp_path, source, cap):
    config = tmp_path / source.name
    config.write_text(f"max_output_tokens = {cap}\n" + source.read_text().replace(
        "../data/avalon/manifest.json", str(ROOT / "data" / "avalon" / "manifest.json"),
    ))
    return config


def test_score_validates_retry_payloads_and_separates_cumulative_usage(tmp_path):
    class RetryOnce(OfflineAdapter):
        def dispatch(self, request):
            result = super().dispatch(request)
            result.usage = {"input_tokens": 9, "output_tokens": 8}
            if len(request["input"]) == 1:
                result.response = "{}"
            return result

    with open_store(":memory:") as db:
        run = create_run(db, capped_config(tmp_path, FIXTURE, 10))
        execute_run(db, run, adapter=RetryOnce(), stop_after=1)
        saved = score_run(db, run, SETTINGS)
        assert saved["scorer_version"] == "avalon-replay-scorer-v9"
        report = saved["report"]
        audit = report["budget"]
        assert audit["condition"] == "per_attempt_output_token_cap"
        assert audit["max_output_tokens"] == 10
        assert audit["cap_verification"] == {
            "expected_frozen_requests": 2, "frozen_requests_checked": 2,
            "frozen_requests_matching": 2, "frozen_request_mismatches": [],
            "requests_without_attempts": 1, "attempts_checked": 2,
            "attempts_matching": 2, "attempt_mismatches": [],
        }
        assert audit["usage"]["output_tokens"] == 16
        assert audit["usage"]["input_tokens"] == 18
        assert audit["usage"]["cost_usd"] == 0
        actions = report["models"]["gpt-5-nano"]["actions_only"]
        assert actions["brier"]["estimate"] == pytest.approx(.24)
        assert audit["matched_cases"]["actions_only"]["matched_predictions"] == 1
        pending, = audit["coverage_by_model"]["gpt-5-nano"]["with_dialogue"]["unscored"]
        assert pending["reason"] == "pending"
        assert pending["attempts"] == 0

        # The final successful attempt still carries the cap. The earlier mismatch invalidates the cell.
        db.execute("UPDATE attempts SET request = json_remove(request, '$.max_output_tokens') WHERE number=1")
        changed = score_run(db, run, SETTINGS)["report"]
        audit = changed["budget"]
        mismatch, = audit["cap_verification"]["attempt_mismatches"]
        assert mismatch["attempt_number"] == 1
        assert mismatch["cap_present"] is False
        assert mismatch["saved_max_output_tokens"] is None
        assert mismatch["game_id"] == pending["game_id"]
        assert audit["matched_cases"]["actions_only"]["matched_predictions"] == 0
        assert audit["usage"]["output_tokens"] == 16
        assert changed["models"]["gpt-5-nano"]["actions_only"]["scored_predictions"] == 0


def test_budget_matches_exact_repeats_and_reports_missing_and_failed_cells():
    models = ["one", "two"]
    decisions = [{"game": "game", "seat": "observer", "checkpoint": checkpoint}
                 for checkpoint in ("first", "second")]
    prices = {"input_per_million": 2, "output_per_million": 3}
    snapshot = {
        "active_models": models, "requested_models": dict(zip(models, models)), "split": "held_out",
        "mode": "replay", "provider": "openai", "schedule": decisions, "repeats": 2,
        "request_count": 16, "max_output_tokens": 10,
        "pricing": {"basis": "test prices", "models": dict.fromkeys(models, prices)},
    }

    with open_store(":memory:") as db:
        db.execute("INSERT INTO runs(id, snapshot) VALUES (?, ?)", ("run", encode(snapshot)))

        def save(model, checkpoint, repeat, probabilities, *, cap=10):
            request = {"model": model, "max_output_tokens": cap}
            row = add_request(
                db, "run", game="game", seat="observer", checkpoint=checkpoint, task="forecast",
                condition="with_dialogue", model=model, repeat=repeat, view={"targets": TARGETS},
                request=request, scoring_key={"spies": ["A", "B"], "baselines": {"quest_constraints": None}},
            )
            status, disposition = ("invalid", "missing") if probabilities is None else ("completed", "completed")
            finish_attempt(db, start_attempt(db, row["id"], {**request, "max_output_tokens": 10}), status,
                           {"usage": {"input_tokens": 9, "output_tokens": 8}}, disposition, probabilities)

        save("one", "first", 1, PERFECT)
        save("one", "first", 2, UNIFORM)
        save("two", "first", 1, UNIFORM)
        save("two", "first", 2, None)
        save("one", "second", 1, PERFECT, cap=10.0)
        save("two", "second", 1, PERFECT)
        report = score_run(db, "run", SETTINGS)["report"]

    budget = report["budget"]
    assert report["models"]["one"]["with_dialogue"]["brier"]["estimate"] == pytest.approx(.12)
    matched = budget["matched_cases"]["with_dialogue"]
    assert matched["scheduled_predictions"] == 4
    assert matched["matched_predictions"] == matched["matched_cases"] == matched["matched_games"] == 1
    assert matched["unmatched_predictions"] == 3
    assert matched["brier_by_model"]["one"]["estimate"] == 0
    assert matched["brier_by_model"]["two"]["estimate"] == pytest.approx(.24)
    one = budget["coverage_by_model"]["one"]["with_dialogue"]
    assert (one["scheduled_predictions"], one["saved_predictions"], one["scored_predictions"]) == (4, 3, 2)
    assert one["unscored_reason_counts"] == {"cap_mismatch": 1, "missing_request": 1}
    two = budget["coverage_by_model"]["two"]["with_dialogue"]
    failed, missing = two["unscored"]
    assert (failed["reason"], failed["last_attempt_status"]) == ("missing", "invalid")
    assert (missing["reason"], missing["last_attempt_status"]) == ("missing_request", None)
    audit = budget["cap_verification"]
    assert audit["frozen_requests_checked"] == audit["attempts_checked"] == audit["attempts_matching"] == 6
    assert audit["frozen_requests_matching"] == 5
    mismatch, = audit["frozen_request_mismatches"]
    assert mismatch["checkpoint_id"] == "second" and type(mismatch["saved_max_output_tokens"]) is float
    assert budget["usage"]["output_tokens"] == 48
    assert budget["usage"]["cost_usd"] == pytest.approx(42 * 6 / 1_000_000)


def test_new_report_identifies_legacy_uncapped_runs():
    with open_store(":memory:") as db:
        run = create_run(db, FIXTURE)
        execute_run(db, run)
        budget = score_run(db, run, SETTINGS)["report"]["budget"]

    assert budget["condition"] == "legacy_uncapped"
    assert budget["max_output_tokens"] is None
    assert budget["cap_verification"]["frozen_requests_matching"] == 2
    assert budget["cap_verification"]["attempts_matching"] == 2


def test_verified_capped_development_report_exports_cap_bound_repeat_selection(tmp_path):
    class FakeProvider:
        def dispatch(self, request):
            task = json.loads(request["input"][0]["content"])
            return ModelResult("completed", json.dumps(dict.fromkeys(task["view"]["targets"], 40)))

    config = capped_config(tmp_path, ROOT / "experiments" / "avalon_replay_dev.toml", 512)
    with open_store(":memory:") as db:
        run = create_run(db, config)
        execute_run(db, run, adapter=FakeProvider())
        saved = score_run(db, run, SETTINGS)
        path = tmp_path / "selection.json"
        export_repeat_selection(db, saved["report_id"], path)
        assert json.loads(path.read_text())["max_output_tokens"] == 512

        db.execute("UPDATE attempts SET request = json_set(request, '$.max_output_tokens', 1024) WHERE id=1")
        changed = score_run(db, run, SETTINGS)
        assert "held_out_repeat_selection" not in changed["report"]
