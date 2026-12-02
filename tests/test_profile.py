"""Assemble capability evidence from the same SQLite reports the CLI saves."""

from pathlib import Path

import pytest

from game_evals.experiment import create_run
from game_evals.profile import PILOTS, build_profile
from game_evals.runner import execute_run, get_snapshot, score_run
from game_evals.store import encode, open_store

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
MODEL = "gpt-5-nano"
SCORING = {"bootstrap_samples": 10, "bootstrap_seed": 1}


def score_fixture(db, config, *, stop_after=None):
    run = create_run(db, config)
    execute_run(db, run, stop_after=stop_after)
    return score_run(db, run, SCORING)


def save_report(db, snapshot, scored, report):
    run = f"imported-{db.execute('SELECT COUNT(*) FROM runs').fetchone()[0]}"
    with db:
        db.execute("INSERT INTO runs(id, snapshot) VALUES (?, ?)", (run, encode(snapshot)))
        return db.execute(
            "INSERT INTO reports(run_id, scorer_version, settings, report) VALUES (?, ?, ?, ?)",
            (run, scored["scorer_version"], encode(SCORING), encode(report)),
        ).lastrowid


def test_profile_preserves_evidence_from_each_pilot(tmp_path):
    werewolf = tmp_path / "werewolf.toml"
    werewolf.write_text(
        (EXPERIMENTS / "werewolf.toml").read_text().replace("set_count = 7", "set_count = 1"),
    )
    avalon = tmp_path / "avalon.toml"
    avalon.write_text(
        (EXPERIMENTS / "live_avalon.toml").read_text().replace(
            "deal_seeds = [31, 32, 33, 34, 35, 36]", "deal_seeds = [31]",
        ),
    )

    with open_store(":memory:") as db:
        replay = score_fixture(db, EXPERIMENTS / "avalon_replay.toml", stop_after=1)
        execute_run(db, replay["run_id"])
        replay_rescore = score_run(db, replay["run_id"], SCORING)
        live_avalon = score_fixture(db, avalon, stop_after=30)
        hanabi = score_fixture(db, EXPERIMENTS / "hanabi.toml")
        wolf = score_fixture(db, werewolf)
        scores = [replay, replay_rescore, live_avalon, hanabi, wolf]
        ids = [row["report_id"] for row in scores]
        profile = build_profile(db, ids)
        assert db.execute("SELECT COUNT(*) FROM reports").fetchone()[0] == len(ids)
        saved = hanabi["report"]
        for row in saved["capability_profile"]:
            assert row["capabilities"]["probabilistic reasoning"]["status"] == "measured"
            row["capabilities"]["probabilistic reasoning"] = {"status": "unmeasured"}
        legacy_id = save_report(db, get_snapshot(db, hanabi["run_id"]),
                                {**hanabi, "scorer_version": "hanabi-live-scorer-v2"}, saved)
        recovered = build_profile(db, [legacy_id])["models"][MODEL]["hanabi"]
        assert recovered["capabilities"]["probabilistic reasoning"]["other_report_ids"] == [legacy_id]
        shared_fields = ("bootstrap", "models", "operating", "games", "capability_profile")
        nested_report = dict(wolf["report"])
        nested_report["shared"] = {key: nested_report.pop(key) for key in shared_fields}
        for entry in nested_report["shared"]["capability_profile"]:
            entry["capabilities"]["deception"] = {"status": "measured", "results": [{"role": "villager"}]}
        nested_id = save_report(db, get_snapshot(db, wolf["run_id"]), wolf, nested_report)
        nested = build_profile(db, [nested_id])["models"][MODEL]["werewolf"]["evidence"][0]
        assert nested["capabilities"]["deception"] == {"status": "unmeasured"}
        assert nested["discussion"] == profile["models"][MODEL]["werewolf"]["evidence"][0]["discussion"]
        assert nested["forecasts"] == profile["models"][MODEL]["werewolf"]["evidence"][0]["forecasts"]

    assert list(profile["sources"]) == [str(report_id) for report_id in ids]
    assert {row["evidence_kind"] for row in profile["sources"].values()} == {"offline"}
    assert profile["sources"][str(ids[0])]["experiment_settings"]["dataset_revision"]
    first_source, second_source = (profile["sources"][str(report_id)] for report_id in ids[:2])
    assert first_source["experiment_settings"]["active_models"] == [MODEL]
    assert first_source["experiment_settings"]["request_count"] == 2
    assert first_source["scheduled_games"] == second_source["scheduled_games"] == 1
    assert first_source["prediction_coverage"]["with_dialogue"] == {
        "eligible_predictions": 1, "scored_predictions": 0, "missing_predictions": 1,
    }
    assert second_source["prediction_coverage"]["with_dialogue"] == {
        "eligible_predictions": 1, "scored_predictions": 1, "missing_predictions": 0,
    }
    assert tuple(profile["models"][MODEL]) == PILOTS
    replay_profile = profile["models"][MODEL]["avalon_replay"]
    first_report, second_report = replay_profile["evidence"]
    assert first_report["forecasts"][1]["missing_predictions"] == 1
    assert first_report["forecasts"][1]["brier"]["estimate"] is None
    assert first_report["forecasts"][1]["scored_games"] == 0
    assert second_report["forecasts"][1]["scored_predictions"] == 1
    assert second_report["forecasts"][1]["scored_games"] == 1
    assert second_report["forecasts"][1]["scored_cases"] == 1
    assert replay_profile["capabilities"]["deductive reasoning"] == {
        "status": "unmeasured", "candidate_report_ids": [], "other_report_ids": ids[:2],
    }
    assert first_report["requested_model"] == MODEL
    assert first_report["returned_models"] == [MODEL]
    assert first_report["returned_model_origin"] == "offline_adapter"
    assert profile["models"]["gpt-6-luna"]["avalon_replay"]["evidence"] == []

    avalon_evidence = profile["models"][MODEL]["avalon"]["evidence"][0]
    assert avalon_evidence["outcomes"][0]["unit"] == "faction win fraction"
    assert any(row["role"] == "servant" for row in avalon_evidence["probe_coverage"])
    assert profile["sources"][str(ids[2])]["incomplete_games"] == 18
    assert avalon_evidence["capabilities"]["negotiation"]["status"] == "unmeasured"

    hanabi_evidence = profile["models"][MODEL]["hanabi"]["evidence"][0]
    assert {row["partner"] for row in hanabi_evidence["outcomes"]} - {MODEL}
    assert all(row["unit"] == "team points" for row in hanabi_evidence["outcomes"])
    assert any(row["metric"] == "partner_action" for row in hanabi_evidence["forecasts"])
    communication = [row for row in hanabi_evidence["comparisons"] if row["metric"] == "team_score_and_hints"]
    assert communication and all(row["paired_cases"] == 2 for row in communication)
    assert all(row["hints_direction"] == "descriptive" for row in communication)
    assert any(row["acting"]["requests"] > 0 for row in hanabi_evidence["operating"])

    wolf_evidence = profile["models"][MODEL]["werewolf"]["evidence"][0]
    assert wolf_evidence["probe_coverage"]
    assert any(row["metric"] == "villager_belief" for row in wolf_evidence["forecasts"])
    assert any(
        row["role"] == "seer"
        for model in profile["models"].values()
        for evidence in model["werewolf"]["evidence"]
        for row in evidence["operating"]
    )
    assert profile["sources"][str(ids[4])]["operating"] == wolf["report"]["operating"]


def test_profile_tracks_development_and_held_out_evidence_independently():
    with open_store(":memory:") as db:
        scored = score_fixture(db, EXPERIMENTS / "avalon_replay.toml")
        snapshot = get_snapshot(db, scored["run_id"])
        snapshot.pop("fixture")
        report = scored["report"]
        ids = []
        for split in ("development", "held_out"):
            overrides = {"provider": "openai", "split": split}
            ids.append(save_report(db, {**snapshot, **overrides}, scored, {**report, **overrides}))
        profile = build_profile(db, [scored["report_id"], *ids])

    model = profile["models"][MODEL]
    development, held_out = [profile["sources"][str(report_id)] for report_id in ids]
    assert development["evidence_kind"] == "development"
    assert held_out["evidence_kind"] == "candidate"
    assert model["avalon_replay"]["capabilities"]["deductive reasoning"] == {
        "status": "measured", "candidate_report_ids": [ids[1]],
        "other_report_ids": [scored["report_id"], ids[0]],
    }
    assert model["werewolf"]["capabilities"]["deductive reasoning"]["status"] == "unmeasured"
    assert model["werewolf"]["evidence"] == []


def test_profile_uses_saved_metadata_when_the_other_record_is_legacy():
    with open_store(":memory:") as db:
        scored = score_fixture(db, EXPERIMENTS / "avalon_replay.toml")
        snapshot = get_snapshot(db, scored["run_id"])
        report = scored["report"]
        legacy_report = {**report, "provider": None, "split": None, "requested_models": {}}
        legacy_id = save_report(db, snapshot, scored, legacy_report)

        for key in ("provider", "split", "games", "requested_models", "fixture"):
            del snapshot[key]
        report_only_id = save_report(db, snapshot, scored, report)
        unknown_id = save_report(db, snapshot, scored, legacy_report)
        profile = build_profile(db, [legacy_id, report_only_id, unknown_id])

    legacy, report_only, unknown = profile["sources"].values()
    assert [row["evidence_kind"] for row in (legacy, report_only)] == ["offline", "offline"]
    assert [row["split"] for row in (legacy, report_only)] == ["development", "development"]
    assert report_only["scheduled_games"] is None
    assert report_only["prediction_coverage"] == legacy["prediction_coverage"]
    assert unknown["evidence_kind"] == "unknown"
    evidence = profile["models"][MODEL]["avalon_replay"]["evidence"]
    assert [row["requested_model"] for row in evidence] == [MODEL, MODEL, None]
    assert [row["requested_model_origin"] for row in evidence] == ["snapshot", "report", None]
    assert [row["returned_model_origin"] for row in evidence] == [
        "offline_adapter", "offline_adapter", None,
    ]
    assert profile["models"][MODEL]["avalon_replay"]["capabilities"]["deductive reasoning"] == {
        "status": "unmeasured", "candidate_report_ids": [],
        "other_report_ids": [legacy_id, report_only_id, unknown_id],
    }


def test_profile_reads_original_replay_fixture_shape_and_saved_requests():
    with open_store(":memory:") as db:
        scored = score_fixture(db, EXPERIMENTS / "avalon_replay.toml")
        run_id, report_id = scored["run_id"], scored["report_id"]
        snapshot = get_snapshot(db, run_id)
        snapshot["replay"] = {
            key: snapshot.pop(key) for key in ("split", "fixture", "dataset_revision", "prompt_version")
        }
        for key in ("experiment", "requested_models", "manifest_sha256", "prompt_sha256"):
            del snapshot[key]
        del scored["report"]["provider"], scored["report"]["requested_models"]
        with db:
            db.execute("UPDATE runs SET snapshot=? WHERE id=?", (encode(snapshot), run_id))
            db.execute(
                "UPDATE reports SET report=?, scorer_version=? WHERE id=?",
                (encode(scored["report"]), "avalon-replay-scorer-v1", report_id),
            )
        profile = build_profile(db, [report_id])

        with db:
            db.execute(
                """UPDATE requests SET request=json_set(request, '$.model', 'different-id')
                   WHERE run_id=? AND condition='with_dialogue'""", (run_id,),
            )
        conflicting = build_profile(db, [report_id])

    source = profile["sources"][str(report_id)]
    assert source["pilot"] == "avalon_replay"
    assert source["evidence_kind"] == "offline"
    assert source["experiment_settings"]["dataset_revision"] == snapshot["replay"]["dataset_revision"]
    assert source["experiment_settings"]["fixture"] == snapshot["replay"]["fixture"]
    assert source["scheduled_games"] == 1
    evidence = profile["models"][MODEL]["avalon_replay"]["evidence"][0]
    assert evidence["requested_model"] == MODEL
    assert evidence["requested_model_origin"] == "saved_requests"
    ambiguous = conflicting["models"][MODEL]["avalon_replay"]["evidence"][0]
    assert ambiguous["requested_model"] is None
    assert ambiguous["requested_model_origin"] is None


def test_profile_conflicting_provenance_cannot_establish_candidate_evidence():
    with open_store(":memory:") as db:
        scored = score_fixture(db, EXPERIMENTS / "avalon_replay.toml")
        snapshot = get_snapshot(db, scored["run_id"])
        held_out = {**scored["report"], "provider": "openai", "split": "held_out"}

        offline_id = save_report(db, snapshot, scored, held_out)
        snapshot = {**snapshot, "provider": "openai", "split": "held_out"}
        fixture_id = save_report(db, snapshot, scored, held_out)
        del snapshot["fixture"]
        development = {**held_out, "split": "development"}
        development_id = save_report(db, snapshot, scored, development)
        profile = build_profile(db, [offline_id, fixture_id, development_id])

    offline, fixture, development = profile["sources"].values()
    assert offline["evidence_kind"] == fixture["evidence_kind"] == "offline"
    assert offline["provider"] is None
    assert offline["metadata_conflicts"] == {
        "provider": {"snapshot": "offline", "report": "openai"},
        "split": {"snapshot": "development", "report": "held_out"},
    }
    assert development["evidence_kind"] == "development"
    assert development["split"] is None
    evidence = profile["models"][MODEL]["avalon_replay"]["evidence"]
    assert evidence[0]["returned_model_origin"] is None
    assert evidence[1]["returned_model_origin"] == "offline_adapter"
    assert profile["models"][MODEL]["avalon_replay"]["capabilities"]["deductive reasoning"] == {
        "status": "unmeasured", "candidate_report_ids": [],
        "other_report_ids": [offline_id, fixture_id, development_id],
    }


def test_profile_rejects_invalid_report_ids_and_tournament_sources():
    with open_store(":memory:") as db:
        with pytest.raises(ValueError, match="positive scoring report ID"):
            build_profile(db, [])
        with pytest.raises(ValueError, match="positive scoring report ID"):
            build_profile(db, [True])
        with pytest.raises(ValueError, match="only once"):
            build_profile(db, [1, 1])
        with pytest.raises(ValueError, match="Unknown scoring report ID 99"):
            build_profile(db, [99])
        tournament = create_run(db, EXPERIMENTS / "hanabi_tournament.toml")
        report = score_run(db, tournament, SCORING)
        with pytest.raises(ValueError, match="tournament"):
            build_profile(db, [report["report_id"]])
