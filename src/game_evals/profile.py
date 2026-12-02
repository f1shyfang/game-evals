"""Build a cross-game capability profile from selected saved scoring reports."""

from .replay.forecast import TASK as REPLAY_TASK
from .replay.reader import CLUE_CONDITIONS
from .scoring.pilot import CAPABILITIES
from .scoring.replay import PUBLIC_ACTIONS, WITH_DIALOGUE
from .store import decoded

PILOTS = ("avalon_replay", "avalon", "hanabi", "werewolf")
REPLAY_CONDITIONS = (PUBLIC_ACTIONS, WITH_DIALOGUE, *CLUE_CONDITIONS)
PREDICTION_COUNTS = ("eligible_predictions", "scored_predictions", "missing_predictions")
SOURCE_SETTINGS = (
    "schema_version", "mode", "experiment", "format", "status", "reasoning_effort", "rules_version",
    "prompt_version", "prompt_sha256", "dataset_revision", "manifest_sha256",
    "models", "active_models", "games", "conditions", "request_count", "repeats",
    "deal_seeds", "set_count", "seed", "checkpoints", "checkpoint_rule",
    "pre_discussion_tasks", "post_discussion_tasks", "adapter_module",
    "word_limit", "discussion_rounds", "runoff_defense_rounds", "advocated_choices",
    "bot_version", "partner_history_probe", "pricing", "max_output_tokens",
    "validation_retries", "service", "max_actions", "fixture", "repeat_decision", "clue_pairs",
)


def _source(row):
    snapshot, report = row["snapshot"], row["report"]
    if snapshot.get("mode") == "replay" and snapshot.get("experiment") == "avalon_replay":
        pilot = "avalon_replay"
    elif snapshot.get("mode") == "live" and snapshot.get("game") in PILOTS[1:]:
        pilot = snapshot["game"]
    else:
        raise ValueError(f"Report {row['id']} is outside the four benchmark pilots")
    if snapshot.get("format", "pilot") != "pilot" or report.get("format", "pilot") != "pilot":
        raise ValueError(f"Report {row['id']} uses a tournament or another non-pilot format")

    metadata, conflicts = {}, {}
    for key in ("provider", "split", "status"):
        frozen, scored = snapshot.get(key), report.get(key)
        if frozen is not None and scored is not None and frozen != scored:
            conflicts[key] = {"snapshot": frozen, "report": scored}
            metadata[key] = None
        else:
            metadata[key] = frozen if frozen is not None else scored

    if "offline" in (snapshot.get("provider"), report.get("provider")) or (
        pilot == "avalon_replay" and snapshot.get("fixture")
    ):
        kind = "offline"
    elif any(
        record.get(key) == "development"
        for record in (snapshot, report) for key in ("split", "status")
    ):
        kind = "development"
    elif not conflicts and metadata["provider"] == "openai" and (
        pilot != "avalon_replay" or metadata["split"] == "held_out"
    ):
        kind = "candidate"
    else:
        kind = "unknown"
    return {
        "report_id": row["id"], "run_id": row["run_id"], "created": row["created"],
        "pilot": pilot, **metadata, "evidence_kind": kind,
        "metadata_conflicts": conflicts,
        "scorer_version": row["scorer_version"], "scoring_settings": row["settings"],
        "experiment_settings": {key: snapshot[key] for key in SOURCE_SETTINGS if key in snapshot},
    }


def _requested_models(db, row):
    snapshot, report = row["snapshot"], row["report"]
    requested = {
        model: (version, origin)
        for origin, record in (("report", report), ("snapshot", snapshot))
        for model, version in (record.get("requested_models") or {}).items()
        if version is not None
    }
    if set(snapshot["models"]) <= requested.keys():
        return requested

    # Older snapshots omitted the model map. The saved request payload gives
    # the requested ID when all recorded requests for that model agree.
    for entry in db.execute(
        """SELECT model, MIN(json_extract(request, '$.model')) AS version
           FROM requests WHERE run_id=? GROUP BY model
           HAVING COUNT(DISTINCT json_extract(request, '$.model')) = 1
              AND COUNT(json_extract(request, '$.model')) = COUNT(*)""",
        (row["run_id"],),
    ):
        requested.setdefault(entry["model"], (entry["version"], "saved_requests"))
    return requested


def _returned_models(operating):
    return sorted({
        version
        for stats in operating
        for key in ("acting", "evaluator")
        for version in stats.get(key, {}).get("returned_models", ())
    })


def _paired_for(rows, model):
    return [row for row in rows if model in (row.get("left"), row.get("right"))]


def _replay_evidence(source, report):
    games = source["experiment_settings"].get("games")
    coverage = {}
    for condition in REPLAY_CONDITIONS:
        results = [model[condition] for model in report["models"].values() if condition in model]
        if results:
            coverage[condition] = {key: sum(row[key] for row in results) for key in PREDICTION_COUNTS}
    source.update(
        bootstrap=report["bootstrap"],
        development_repeat_rankings=report.get("development_repeat_rankings"),
        scheduled_games=len(games) if games is not None else None,
        prediction_coverage=coverage,
    )
    if "held_out_repeat_selection" in report:
        source["held_out_repeat_selection"] = report["held_out_repeat_selection"]
    for model, results in report["models"].items():
        forecasts = [
            {
                "metric": REPLAY_TASK, "role": "servant", "condition": condition,
                "unit": report["unit"], "direction": report["direction"],
                "scored_cases": results[condition]["brier"]["cases"],
                "scored_games": results[condition]["brier"]["clusters"],
                **results[condition],
            }
            for condition in REPLAY_CONDITIONS if condition in results
        ]
        measures = [row for row in forecasts if row["scored_predictions"]]
        comparisons = [{
            "metric": "dialogue_gain", "role": "servant",
            "unit": report["unit"], "direction": "higher",
            "comparison": report["dialogue_gain_definition"], **results["dialogue_gain"],
        }]
        comparisons.extend({
            "metric": "with_dialogue_brier", "role": "servant", "unit": report["unit"],
            "direction": report["direction"], **row,
        } for row in _paired_for(report["with_dialogue_differences"], model))
        capabilities = {}
        if measures:
            capabilities["deductive reasoning"] = {"status": "measured", "results": measures}
        if "earlier_evidence_gain" in results:
            comparison = {
                "metric": "earlier_evidence_gain", "role": "servant",
                "unit": report["unit"], "direction": "higher",
                "comparison": "clue omitted Brier minus clue present Brier",
                **results["earlier_evidence_gain"],
            }
            comparisons.append(comparison)
            if comparison["paired_predictions"]:
                capabilities["context retention"] = {"status": "measured", "results": [comparison]}
        operating = {row["condition"]: row["usage"] for row in forecasts}
        yield model, {
            "returned_models": sorted({
                version for usage in operating.values()
                for version in usage.get("returned_models", ())
            }),
            "outcomes": [], "forecasts": forecasts, "comparisons": comparisons,
            "operating": operating,
            "capabilities": capabilities,
        }


def _annotate_live_capabilities(pilot, capabilities, forecasts):
    if pilot == "hanabi":
        # Earlier scorer versions kept the forecast but missed its capability label.
        playability = [row for row in forecasts if row["metric"] in {"slot_playability", "own_playability"}
                       and row["scored_predictions"]]
        if playability:
            capabilities["probabilistic reasoning"] = {"status": "measured", "results": playability}
    if pilot == "werewolf":
        # Older reports attributed a voter's response to that model as a speaker.
        capabilities["persuasion"] = {"status": "unmeasured"}
        beliefs = [
            row for row in forecasts
            if row["metric"] in {"villager_belief", "seer_checked_belief", "seer_inferred_belief"}
            and row["scored_predictions"]
        ]
        if beliefs:
            capabilities["deductive reasoning"] = {"status": "measured", "results": beliefs}
    entry = capabilities.get("deductive reasoning", {})
    if pilot == "avalon" and entry.get("status") == "measured":
        entry["results"] = [
            {"metric": "servant_spy_belief", "unit": "mean binary Brier", "direction": "lower", **row}
            for row in entry["results"]
        ]
    if pilot == "avalon" and capabilities.get("deception", {}).get("metric"):
        entry = capabilities["deception"]
        entry["results"] = [
            {"metric": entry["metric"], "unit": "probability fraction", "direction": "lower", **row}
            for row in entry["results"]
        ]
    entry = capabilities.get("communication efficiency", {})
    if pilot == "hanabi" and entry.get("status") == "measured":
        # Older reports provide team scores and hint totals without a paired contrast.
        entry["results"] = [
            {"metric": "team_score_and_hints", "unit": "team points", "direction": "higher",
             "hints_unit": "hints", "hints_direction": "descriptive",
             "comparison": "descriptive team outcome", **row}
            for row in entry["results"]
        ]
    entry = capabilities.get("cooperation", {})
    if pilot == "hanabi" and entry.get("status") == "measured":
        entry["results"] = [
            {"metric": "team_score", "direction": "higher", **row}
            for row in entry["results"]
        ]
    return capabilities


def _live_evidence(source, report):
    pilot = source["pilot"]
    shared = report.get("shared", report)
    game = next((row for row in shared["games"] if row["game"] == pilot), None)
    if game is None:
        raise ValueError(f"Report {source['report_id']} has no saved {pilot} pilot summary")
    source.update(
        bootstrap=shared["bootstrap"],
        scheduled_games=game["scheduled_games"],
        completed_games=game["completed_games"],
        incomplete_games=game["incomplete_games"],
        timing=report.get("timing"),
        operating=game["operating"],
        operating_by_game=game["operating_by_game"],
        ordered_pairings=game.get("ordered_pairings", []),
    )
    if "outcome_consistency" in game:
        source["outcome_consistency"] = game["outcome_consistency"]
    outcome_metric = {
        "metric": "team_score" if pilot == "hanabi" else "faction_win_fraction",
        "unit": game["unit"], "direction": game["direction"],
    }
    profiles = {row["model"]: row for row in shared["capability_profile"] if row["game"] == pilot}
    for model in shared["models"]:
        details = profiles.get(model, {})
        forecasts = [row for row in game["forecasts"] if row["model"] == model]
        discussion = [
            {key: value for key, value in row.items() if key != "joined_ballots"}
            for row in game["discussion"] if row["model"] == model
        ]
        operating = [row for row in game["operating_by_model"] if row["model"] == model]
        comparisons = [
            {**outcome_metric, "role": group["role"], "faction": group["faction"],
             "partner": group["partner"], **row}
            for group in game["outcomes"] for row in _paired_for(group["paired_differences"], model)
        ]
        comparisons.extend({
            **outcome_metric, "metric": "cooperation", **row,
        } for row in _paired_for(game.get("cooperation_headline", ()), model))
        comparisons.extend(_paired_for(game.get("communication_efficiency", ()), model))
        comparisons.extend({
            "unit": "mean binary Brier", "comparison": "left minus right", **row,
        } for row in _paired_for(report.get("matched_beliefs", ()), model))
        if "reveal_revisions" in report:
            revisions = report["reveal_revisions"]
            comparisons.extend({
                "metric": "faction_reveal_belief_revision", "unit": "mean binary Brier",
                "direction": "lower change indicates improved accuracy",
                "comparison": revisions["attribution"], **row,
            } for row in revisions["by_model_role"] if row["model"] == model)
        yield model, {
            "returned_models": sorted({
                *report.get("model_versions", {}).get(model, ()), *_returned_models(operating),
            }),
            "outcomes": [{**outcome_metric, **row} for row in details.get("outcomes", ())],
            "forecasts": forecasts, "discussion": discussion,
            "probe_coverage": [row for row in report.get("probe_coverage", ()) if row["model"] == model],
            "proposal_metrics": [
                row for row in report.get("proposal_metrics", ()) if row["model"] == model
            ],
            "comparisons": comparisons, "operating": operating,
            "capabilities": _annotate_live_capabilities(
                pilot, dict(details.get("capabilities", {})), forecasts,
            ),
        }


def build_profile(db, report_ids):
    """Read selected report IDs in order and preserve their evidence independently.

    Model entries list every pilot and carry source-specific outcomes and measures.
    Offline and development evidence cannot establish a candidate capability.
    """
    report_ids = tuple(report_ids)
    if not report_ids or any(type(report_id) is not int or report_id < 1 for report_id in report_ids):
        raise ValueError("Select at least one positive scoring report ID")
    if len(set(report_ids)) != len(report_ids):
        raise ValueError("Select each scoring report ID only once")

    sources, models = {}, {}
    for report_id in report_ids:
        stored = db.execute(
            """SELECT reports.*, runs.snapshot FROM reports
               JOIN runs ON runs.id=reports.run_id WHERE reports.id=?""", (report_id,),
        ).fetchone()
        if stored is None:
            raise ValueError(f"Unknown scoring report ID {report_id}")
        row = decoded(stored, "report", "settings", "snapshot")
        snapshot, report = row["snapshot"], row["report"]
        # The original Avalon fixture stored its configuration under "replay".
        if snapshot.get("mode") == "replay" and row["scorer_version"] == "avalon-replay-scorer-v1":
            legacy_replay = snapshot.get("replay")
            if legacy_replay is not None:
                snapshot = row["snapshot"] = {
                    "experiment": "avalon_replay", **legacy_replay, **snapshot,
                }
        source = sources[str(report_id)] = _source(row)
        requested = _requested_models(db, row)
        returned_model_origin = source["provider"]
        if source["evidence_kind"] == "offline":
            returned_model_origin = (
                None if "provider" in source["metadata_conflicts"] else "offline_adapter"
            )
        for model in snapshot["models"]:
            models.setdefault(model, {})

        build_evidence = _replay_evidence if source["pilot"] == "avalon_replay" else _live_evidence
        for model, evidence in build_evidence(source, report):
            results = models.setdefault(model, {}).setdefault(source["pilot"], [])
            requested_model, requested_origin = requested.get(model, (None, None))
            results.append({
                "report_id": report_id, "evidence_kind": source["evidence_kind"], **evidence,
                "requested_model": requested_model, "requested_model_origin": requested_origin,
                "returned_model_origin": returned_model_origin if evidence["returned_models"] else None,
            })

    return {
        "schema_version": 1, "sources": sources,
        "models": {
            model: {pilot: _model_pilot(results.get(pilot, [])) for pilot in PILOTS}
            for model, results in models.items()
        },
    }


def _model_pilot(evidence):
    capabilities = {}
    for capability in CAPABILITIES:
        measured = [
            row for row in evidence
            if row["capabilities"].get(capability, {}).get("status") == "measured"
        ]
        candidates = [row["report_id"] for row in measured if row["evidence_kind"] == "candidate"]
        capabilities[capability] = {
            "status": "measured" if candidates else "unmeasured",
            "candidate_report_ids": candidates,
            "other_report_ids": [
                row["report_id"] for row in measured if row["evidence_kind"] != "candidate"
            ],
        }
    return {"capabilities": capabilities, "evidence": evidence}
