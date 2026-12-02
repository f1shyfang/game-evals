"""Render the saved results of a five-player Avalon tournament."""

from .markdown_common import interval, joined_values, number, table


def _roles(assignments):
    if assignments is not None:
        return joined_values([f"{seat['model']} ({seat['role']})" for seat in assignments])
    return None


def _estimate(metric):
    metric = metric or {}
    mean = metric.get("mean")
    if mean is None:
        return None
    return f"{number(mean)} ({interval(metric.get('ci95')) or '—'})"


def _composition_key(row):
    return (
        row.get("composition"), joined_values(row.get("models"), " / "), _roles(row.get("opposition")),
    )


def _composition_tables(report, faction):
    compositions = [row for row in report.get("compositions") or [] if row.get("faction") == faction]
    if not compositions:
        return ["No saved composition outcomes."]

    outcomes = []
    contrasts = []
    for row in compositions:
        key = _composition_key(row)
        win_rate = row.get("win_rate") or {}
        outcomes.append((
            *key, row.get("eligible_games"), win_rate.get("n"), row.get("incomplete_games"),
            win_rate.get("deals"), number(win_rate.get("mean")), interval(win_rate.get("ci95")),
        ))
        composition = row.get("composition") or ""
        if "A" in composition and "B" in composition:
            difference = row.get("difference_pp") or {}
            contrasts.append((
                *key, row.get("eligible_matched_sets"), difference.get("n"),
                row.get("incomplete_matched_sets"), difference.get("deals"),
                _estimate(row.get("matched_win")), _estimate(row.get("first_reference")),
                _estimate(row.get("last_reference")), _estimate(row.get("weighted_reference")),
                _estimate(difference),
            ))

    lineup = ("Composition", "Models A / B", "Opposition by role")
    sections = [table(
        (*lineup, "Scheduled games", "Completed games", "Incomplete games", "Deals",
         "Win fraction", "95% CI"),
        outcomes,
    )]
    if contrasts:
        sections.extend([
            f"#### Matched mixed-team comparisons ({faction})",
            "Each complete set includes every seat assignment of the mixed composition and both "
            "homogeneous teams on the same deal against the same opposition. "
            "The reference weights the two homogeneous win fractions by their share of the mixed "
            "team's seats. The difference is mixed minus weighted reference in percentage points "
            "(pp). Cells with estimates show the mean followed by its deal-bootstrap 95% interval.",
            table(
                (*lineup, "Scheduled sets", "Complete sets", "Incomplete sets", "Deals",
                 "Matched mixed win fraction", "Matched all-A reference", "Matched all-B reference",
                 "Weighted reference", "Difference (pp)"),
                contrasts,
            ),
        ])
    return sections


def _prediction_tables(report, faction):
    checkpoints = []
    gains = []
    for matchup in report.get("matchup_proposal_metrics") or []:
        if matchup.get("compared_faction") != faction:
            continue
        for observer in matchup.get("observer_metrics") or []:
            identity = (
                *_composition_key(matchup), observer.get("model"), observer.get("role"),
                observer.get("scheduled_games"),
            )
            for stage, score in (observer.get("checkpoints") or {}).items():
                metric = score.get("brier") or {}
                checkpoints.append((
                    *identity, stage, score.get("status"), score.get("eligible_games"),
                    score.get("scored_games"), score.get("eligible"), metric.get("n"),
                    score.get("missing"), metric.get("deals"), _estimate(metric),
                    _estimate(score.get("uniform_brier")), _estimate(score.get("quest_brier")),
                ))
            gain = observer.get("discussion_gain")
            if gain is not None:
                gains.append((*identity, gain.get("n"), gain.get("deals"), _estimate(gain)))

    identity_headings = (
        "Composition", "Models A / B", "Opposition by role", "Observer model", "Observer role",
        "Scheduled games",
    )
    sections = [f"#### Loyal observers' spy predictions ({faction} composition)"]
    if not checkpoints:
        return [*sections, "No saved role-prediction scores."]
    sections.extend([
        "Lower binary Brier scores indicate better forecasts. Estimates show the mean followed "
        "by its deal-bootstrap 95% interval.",
        table(
            (*identity_headings, "Checkpoint", "Status", "Eligible games", "Scored games",
             "Eligible forecasts", "Scored forecasts", "Missing forecasts", "Deals", "Brier",
             "Uniform baseline Brier", "Quest baseline Brier"),
            checkpoints,
        ),
    ])
    if gains:
        sections.extend([
            "Paired discussion gain is before-discussion Brier minus after-discussion Brier.",
            table((*identity_headings, "Paired forecasts", "Deals", "Brier gain"), gains),
        ])
    return sections


def _field_tables(report):
    sections = ["## Fixed-reference and current fields"]
    membership = [
        (field, joined_values(details.get("members")), joined_values(details.get("unscheduled_members")))
        for field, details in (report.get("fields") or {}).items()
    ]
    if membership:
        sections.append(table(("Field", "Members", "Unscheduled members"), membership))

    scores = []
    matchups = []
    self_play = []
    for row in report.get("field_scores") or []:
        identity = (row.get("model"), row.get("faction"), row.get("role"))
        for field, details in (row.get("fields") or {}).items():
            complete = details.get("complete_deal_estimate") or {}
            scores.append((
                field, *identity, details.get("candidate_in_field"), details.get("eligible_matchups"),
                details.get("matchups_missing_completed_games"), number(details.get("equal_matchup_score")),
                interval(details.get("equal_matchup_ci95")), complete.get("clusters"),
                number(complete.get("estimate")), interval(complete.get("interval_95")),
            ))
            matchups.extend(
                (field, *identity, *_field_matchup(cell)) for cell in details.get("matchups") or []
            )
        self_play.extend((*identity, *_field_matchup(cell)) for cell in row.get("self_play") or [])

    identity_headings = ("Candidate", "Faction", "Role")
    matchup_headings = (
        *identity_headings, "Partners by role", "Opposition by role", "Scheduled games",
        "Completed games", "Deals", "Win fraction", "95% CI", "Scheduled game IDs",
        "Completed game IDs",
    )
    if scores:
        sections.extend([
            "The headline win fraction gives each eligible role-specific matchup equal weight. "
            "The complete-deal estimate uses deals with every contributing lineup completed.",
            table(
                ("Field", *identity_headings, "Candidate in field", "Eligible matchups",
                 "Matchups with no completed games", "Equal-matchup win fraction", "95% CI",
                 "Complete deals", "Complete-deal win fraction", "Complete-deal 95% CI"),
                scores,
            ),
        ])
    else:
        sections.append("No saved field scores.")
    if matchups:
        sections.extend(["### Field matchups", table(("Field", *matchup_headings), matchups)])
    if self_play:
        sections.extend(["### Self-play controls", table(matchup_headings, self_play)])
    return sections


def _field_matchup(row):
    metric = row.get("win_rate") or {}
    return (
        _roles(row.get("partners")), _roles(row.get("opposition")), row.get("scheduled_games"),
        row.get("completed_games"), metric.get("deals"), number(metric.get("mean")),
        interval(metric.get("ci95")), joined_values(row.get("game_ids")), joined_values(row.get("complete_game_ids")),
    )


def _schedule_row(entry, result):
    lineup = None
    if entry.get("lineup") is not None and entry.get("roles") is not None:
        lineup = joined_values(
            f"{seat} {model} ({role})"
            for seat, (model, role) in enumerate(zip(entry["lineup"], entry["roles"], strict=True))
        )
    return (
        entry.get("game_id"), entry.get("deal_id"), entry.get("match_id"), entry.get("repeat"),
        entry.get("seed"), result.get("faction"), result.get("composition"), lineup,
        joined_values(entry.get("compared_seats")), joined_values(entry.get("speaking_order")),
        result.get("status"), result.get("winner"),
    )


def _schedule_tables(report):
    sections = []
    bootstrap = report.get("bootstrap") or {}
    field_bootstrap = report.get("field_bootstrap") or {}
    experiment = report.get("experiment_settings") or {}
    settings = [
        ("Rules version", experiment.get("rules_version")),
        ("Discussion rounds", experiment.get("discussion_rounds")),
        ("Discussion word limit", experiment.get("word_limit")),
        ("Checkpoints", joined_values(experiment.get("checkpoints"))),
        ("Pre-discussion tasks", joined_values(experiment.get("pre_discussion_tasks"))),
        ("Post-discussion tasks", joined_values(experiment.get("post_discussion_tasks"))),
        ("Bootstrap unit", bootstrap.get("unit")),
        ("Bootstrap samples", bootstrap.get("samples")),
        ("Bootstrap seed", bootstrap.get("seed")),
        ("Field bootstrap unit", field_bootstrap.get("unit")),
        ("Field bootstrap strata", field_bootstrap.get("strata")),
        ("Minimum stratum deals per field matchup", field_bootstrap.get("minimum_stratum_deals_per_matchup")),
        ("Bot versions", joined_values(report.get("bot_versions"))),
    ]
    if any(value is not None for _, value in settings):
        sections.extend(["## Frozen settings", table(("Setting", "Value"), settings)])

    if versions := report.get("model_versions"):
        sections.extend([
            "### Returned model versions",
            table(("Model", "Returned versions"), ((model, joined_values(names)) for model, names in versions.items())),
        ])

    if schedule := report.get("deal_schedule"):
        results = {row["game_id"]: row for row in report.get("game_results") or []}
        sections.extend([
            "### Saved deal schedule",
            table(
                ("Game", "Deal", "Match", "Repeat", "Seed", "Compared faction", "Composition",
                 "Lineup by seat and role", "Compared seats", "Speaking order", "Status", "Winner"),
                (_schedule_row(entry, results.get(entry.get("game_id"), entry)) for entry in schedule),
            ),
        ])
    return sections


def render(report: dict) -> str:
    """Render saved tournament estimates without recalculating measurements."""
    sections = _field_tables(report)
    sections.append("## Faction outcomes and role predictions")
    for faction in ("loyal", "spy"):
        sections.append(f"### {faction.capitalize()} compositions")
        sections.extend(_composition_tables(report, faction))
        sections.extend(_prediction_tables(report, faction))
    sections.extend(_schedule_tables(report))
    return "\n\n".join(sections)
