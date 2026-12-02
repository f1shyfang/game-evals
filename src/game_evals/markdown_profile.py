"""Publish model profiles from selected immutable scoring passes."""

from . import markdown_profile_avalon, markdown_profile_hanabi, markdown_profile_werewolf
from .markdown_common import joined_values, literal, number, table
from .markdown_operating import operating_tables
from .profile import PILOTS
from .scoring.pilot import CAPABILITIES


PILOT_LABELS = {
    "avalon_replay": "Recorded Avalon", "avalon": "Live Avalon",
    "hanabi": "Hanabi", "werewolf": "Werewolf",
}
BODY = {
    "avalon_replay": markdown_profile_avalon.render, "avalon": markdown_profile_avalon.render,
    "hanabi": markdown_profile_hanabi.render, "werewolf": markdown_profile_werewolf.render,
}
EVIDENCE_LABELS = {
    "candidate": "Candidate", "offline": "Offline fixture", "development": "Development",
    "unknown": "Unverified source",
}


def _matrix_cell(result):
    text = result["status"].capitalize()
    if result["candidate_report_ids"]:
        text += f" ({joined_values(result['candidate_report_ids'])})"
    if result["other_report_ids"]:
        text += f" · Other evidence ({joined_values(result['other_report_ids'])})"
    return text


def _source_rows(sources):
    for source in sources.values():
        settings = source["scoring_settings"]
        yield (
            source["report_id"], PILOT_LABELS[source["pilot"]], EVIDENCE_LABELS[source["evidence_kind"]],
            source["provider"], source["split"] or source["status"], source["run_id"],
            source["scorer_version"], settings.get("bootstrap_samples"), settings.get("bootstrap_seed"),
            source.get("scheduled_games"), source.get("completed_games"),
        )


def _operating(model, pilot, evidence):
    operating = evidence["operating"]
    if pilot != "avalon_replay":
        scopes = [((model, row.get("role"), row.get("partner")), row) for row in operating]
        return operating_tables(scopes, heading_level=5)
    rows = [
        (condition, usage.get("requests"), usage.get("attempts"), usage.get("retried_requests"),
         usage.get("requests_with_complete_cost"), number(usage.get("cost_usd"), 6),
         number(usage.get("cost_usd_per_scored_prediction"), 6))
        for condition, usage in operating.items()
    ]
    return "\n\n".join([
        "##### Forecast requests and cost",
        table(("Condition", "Requests", "Attempts", "Retried requests", "Fully priced requests",
               "Recorded USD", "USD per scored prediction"), rows),
    ])


def render_profile(profile):
    sections = [
        "# Model capability profiles", "## Selected scoring reports",
        table(("Report", "Game", "Evidence", "Provider", "Split or status", "Run ID", "Scorer",
               "Bootstrap samples", "Bootstrap seed", "Scheduled games", "Completed games"),
              _source_rows(profile["sources"])),
        "Each matrix shows candidate measurement status. Report IDs identify the scoring passes "
        "that supplied each measure. Other evidence includes offline, development and unverified "
        "sources. Each scoring pass retains its own estimates and uncertainty.",
    ]
    settings_rows = []
    for source in profile["sources"].values():
        settings = source["experiment_settings"]
        settings_rows.append((
            source["report_id"], settings.get("prompt_version"), settings.get("reasoning_effort"),
            settings.get("repeats"), settings.get("rules_version"), settings.get("dataset_revision"),
            joined_values(settings.get("deal_seeds")), settings.get("seed"), settings.get("set_count"),
        ))
    sections.extend([
        "### Frozen experiment settings",
        table(("Report", "Prompt version", "Reasoning effort", "Repeats", "Rules version",
               "Dataset revision", "Deal seeds", "Seed", "Matched sets"), settings_rows),
    ])
    conflicts = [
        (source["report_id"], field, values["snapshot"], values["report"])
        for source in profile["sources"].values()
        for field, values in source["metadata_conflicts"].items()
    ]
    if conflicts:
        sections.extend(["### Conflicting source metadata",
                         table(("Report", "Field", "Frozen setting", "Scored setting"), conflicts)])
    for model, games in profile["models"].items():
        sections.extend([
            f"## {literal(model)}",
            table(("Capability", *(PILOT_LABELS[pilot] for pilot in PILOTS)), (
                (capability.capitalize(), *(_matrix_cell(games[pilot]["capabilities"][capability])
                                            for pilot in PILOTS))
                for capability in CAPABILITIES
            )),
        ])
        for pilot in PILOTS:
            evidence_rows = games[pilot]["evidence"]
            if evidence_rows:
                sections.append(f"### {PILOT_LABELS[pilot]}")
            for evidence in evidence_rows:
                sections.extend([
                    f"#### Report {evidence['report_id']} · {EVIDENCE_LABELS[evidence['evidence_kind']]}",
                    table(("Requested model", "Requested ID source", "Returned model IDs", "Returned ID source"), [(
                        evidence.get("requested_model"), evidence.get("requested_model_origin"),
                        joined_values(evidence["returned_models"]) if evidence["returned_models"] else None,
                        evidence.get("returned_model_origin"),
                    )]),
                    BODY[pilot](pilot, evidence), _operating(model, pilot, evidence),
                ])
    return "\n\n".join(section.strip() for section in sections if section.strip()) + "\n"
