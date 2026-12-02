"""Render one immutable scoring pass as a readable Markdown report."""

import json

from . import markdown_avalon, markdown_hanabi, markdown_replay
from . import markdown_pilot_avalon, markdown_pilot_hanabi, markdown_pilot_werewolf
from .markdown_common import table
from .markdown_operating import render_operating
from .saved_report import evidence_metadata, load_score_report


LIVE_FORMATS = {
    ("pilot", "avalon"): ("Six-player Avalon pilot", markdown_pilot_avalon.render),
    ("pilot", "hanabi"): ("Two-player Hanabi pilot", markdown_pilot_hanabi.render),
    ("pilot", "werewolf"): ("Seven-player Werewolf pilot", markdown_pilot_werewolf.render),
    ("tournament", "avalon"): ("Five-player Avalon tournament", markdown_avalon.render),
    ("tournament", "hanabi"): ("Two-player Hanabi tournament", markdown_hanabi.render),
}


def _setting(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def render_score_report(db, report_id):
    row = load_score_report(db, report_id)
    snapshot, report = row["snapshot"], row["report"]
    mode, game = snapshot.get("mode"), snapshot.get("game")
    format_name = snapshot.get("format", report.get("format", "pilot"))
    live_pilot = mode == "live" and format_name == "pilot"
    if mode == "replay" and snapshot.get("experiment") == "avalon_replay":
        title, render = "Recorded Avalon", markdown_replay.render
    elif (format_name, game) in LIVE_FORMATS and (
        mode == "live" or (mode is None and format_name == "tournament")
    ):
        title, render = LIVE_FORMATS[format_name, game]
    else:
        raise ValueError(f"Report {report_id} is outside the supported benchmark formats")

    if live_pilot and "shared" in report:
        # Older live scorers nested the cross-game summary under this key.
        report = {**report["shared"], **report}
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
    if live_pilot:
        for key in ("seed", "set_count", "checkpoints", "runoff_defense_rounds",
                    "partner_history_probe", "pre_discussion_tasks", "post_discussion_tasks"):
            if key in snapshot:
                settings.append((key.replace("_", " ").capitalize(), _setting(snapshot[key])))
    if mode == "replay":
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
    sections = [
        f"# {title}", f"**{labels[kind]}**", table(("Source", "Value"), settings), render(report).strip(),
    ]
    if live_pilot:
        sections.append(render_operating(report, game))
    return "\n\n".join(sections).rstrip() + "\n"
