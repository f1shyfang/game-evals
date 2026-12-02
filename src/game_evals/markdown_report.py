"""Render one immutable scoring pass as a readable Markdown report."""

import json

from .markdown_common import table
from .saved_report import evidence_metadata, load_score_report


def _setting(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def render_score_report(db, report_id):
    row = load_score_report(db, report_id)
    snapshot, report = row["snapshot"], row["report"]
    if snapshot.get("mode") == "replay" and snapshot.get("experiment") == "avalon_replay":
        from .markdown_replay import render
        title = "Recorded Avalon"
    elif snapshot.get("format") == "tournament" and snapshot.get("game") == "avalon":
        from .markdown_avalon import render
        title = "Five-player Avalon tournament"
    elif snapshot.get("format") == "tournament" and snapshot.get("game") == "hanabi":
        from .markdown_hanabi import render
        title = "Two-player Hanabi tournament"
    else:
        raise ValueError(f"Report {report_id} is outside the recorded Avalon and tournament formats")

    metadata, conflicts, kind = evidence_metadata(snapshot, report)
    if kind == "candidate" and "provenance" in report:
        coverage = report["provenance"].get("coverage", {})
        sources = [source for source in coverage.values() if source.get("selected_games") != 0]
        if any(source.get("experiment_status") == "development" for source in sources):
            kind = "includes_development"
        elif not sources or any(source.get("provider") != "openai" for source in sources):
            kind = "unknown"
    labels = {
        "offline": "Offline fixture results",
        "development": "Development results",
        "candidate": "Candidate results",
        "includes_development": "Includes development games",
        "unknown": "Evidence source unverified",
    }
    settings = [
        ("Scoring report ID", report_id), ("Run ID", row["run_id"]),
        ("Scored at (UTC)", row["created"]), ("Scorer", row["scorer_version"]),
        ("Scoring settings", _setting(row["settings"])), ("Provider", metadata["provider"]),
    ]
    for key in ("split", "status"):
        if metadata[key] is not None:
            settings.append((key.capitalize(), metadata[key]))
    for key in ("experiment", "dataset_revision", "manifest_sha256", "prompt_version", "prompt_sha256",
                "rules_version", "requested_models", "reasoning_effort", "max_output_tokens", "repeats",
                "deal_seeds", "discussion_rounds", "word_limit"):
        if key in snapshot:
            settings.append((key.replace("_", " ").capitalize(), _setting(snapshot[key])))
    if snapshot.get("mode") == "replay":
        report = {**report, "split": metadata["split"]}
        decision = snapshot.get("repeat_decision") or report.get("held_out_repeat_selection")
        if decision:
            settings.extend([
                ("Repeat selection rule", decision.get("rule")),
                ("Repeat selection development run", decision.get("development_run_id")),
                ("Selected held-out repeats", decision.get("repeats")),
            ])
    if conflicts:
        settings.append(("Conflicting source metadata", _setting(conflicts)))
    return "\n\n".join([
        f"# {title}", f"**{labels[kind]}**", table(("Source", "Value"), settings), render(report).strip(),
    ]).rstrip() + "\n"
