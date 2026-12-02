"""Render the saved Hanabi tournament scores and their coverage."""

from .markdown_common import interval, joined_values, number, table


ESTIMATE_COLUMNS = ("Estimate", "95% interval", "Deals", "Cases")
OUTCOME_COLUMNS = ("Scheduled", "Completed", "Incomplete", *ESTIMATE_COLUMNS, "Hints used", "Hints 95% interval")
DIFFERENCE_COLUMNS = (
    "Difference", "95% interval", "Matched deals", "Matched cases",
    "Left eligible", "Right eligible", "Left excluded", "Right excluded", "Ordering",
)
ORDERING = {"left_higher": "Left higher", "right_higher": "Right higher", "unresolved": "Unresolved"}
AGREEMENT = {
    "same_direction": "Same direction", "opposite_directions": "Opposite directions", "unresolved": "Unresolved",
}


def _estimate(values):
    values = values or {}
    return (
        number(values.get("estimate")), interval(values.get("interval_95")),
        values.get("clusters"), values.get("cases"),
    )


def _difference(row):
    ordering = row.get("ordering")
    return (
        *_estimate(row),
        row.get("left_eligible"), row.get("right_eligible"),
        row.get("left_excluded"), row.get("right_excluded"), ORDERING.get(ordering, ordering),
    )


def _counts(counts):
    if counts is None:
        return None
    return joined_values(f"{name} ({count if count is not None else '—'})" for name, count in counts.items())


def _outcome(row):
    hints = row.get("hints_used") or {}
    return (
        row.get("scheduled_games"), row.get("completed_games"), row.get("incomplete_games"),
        *_estimate(row.get("outcome")), number(hints.get("estimate")), interval(hints.get("interval_95")),
    )


def _seat(lineup, seat):
    return lineup[seat] if lineup and seat < len(lineup) else None


def _direction_rows(rows):
    for row in rows:
        for seat in row.get("by_seat") or ():
            yield row.get("left"), row.get("right"), row.get("partner"), seat.get("candidate_seat"), *_difference(seat)


def _comparison_rows(rows):
    for row in rows:
        yield row.get("left"), row.get("right"), row.get("partner"), *_difference(row)


def _bot_comparison_rows(rows):
    for row in rows:
        agreement = row.get("direction_agreement")
        for control, key in (("Bot", "bot_difference"), ("Model partner", "partner_difference")):
            values = row.get(key) or {}
            yield (
                row.get("left"), row.get("right"), row.get("bot"), row.get("partner"), control,
                AGREEMENT.get(agreement, agreement), *_difference(values),
                values.get("left_setups_outside_common"), values.get("right_setups_outside_common"),
            )


def _add_table(sections, heading, columns, rows):
    if rows := list(rows):
        sections.append(f"{heading}\n\n{table(columns, rows)}")


def _render_fields(sections, fields):
    _add_table(sections, "### Field membership", ("Field", "Members"), (
        (name, joined_values(field.get("members"))) for name, field in fields.items()
    ))
    _add_table(sections, "### Equal-partner cross-play", (
        "Field", "Candidate", "Equal-partner score", "Complete-deal estimate", *ESTIMATE_COLUMNS[1:],
        "Eligible partners", "Partners missing a completed direction", "Excluded cases by partner",
    ), (
        (
            name, model, number(row.get("equal_partner_score")), *_estimate(row.get("complete_deal_estimate")),
            joined_values(row.get("eligible_partners")), joined_values(row.get("partners_missing_completed_directions")),
            _counts(row.get("excluded_deals_by_partner")),
        )
        for name, field in fields.items() for model, row in (field.get("models") or {}).items()
    ))


def _render_comparisons(sections, report):
    paired = report.get("paired_differences") or ()
    field = report.get("field_differences") or ()
    bot = report.get("bot_partner_comparisons") or ()
    if not (paired or field or bot):
        return

    sections.append("### Matched comparisons\n\nDifferences are left minus right in team points.")
    _add_table(sections, "#### Seat-balanced partner comparisons", (
        "Left", "Right", "Partner", *DIFFERENCE_COLUMNS,
    ), _comparison_rows(paired))
    _add_table(sections, "#### Partner comparisons by candidate seat", (
        "Left", "Right", "Partner", "Candidate seat", *DIFFERENCE_COLUMNS,
    ), _direction_rows(paired))
    _add_table(sections, "#### Field comparisons", (
        "Field", "Left", "Right", "Eligible partners", *DIFFERENCE_COLUMNS,
    ), (
        (row.get("field"), row.get("left"), row.get("right"), joined_values(row.get("eligible_partners")),
         *_difference(row)) for row in field
    ))
    _add_table(sections, "#### Bot and shared model partner on common setups", (
        "Left", "Right", "Bot", "Model partner", "Control", "Direction agreement", *DIFFERENCE_COLUMNS,
        "Left outside common setups", "Right outside common setups",
    ), _bot_comparison_rows(bot))


def _render_first_encounter(sections, first_encounter):
    if not first_encounter:
        return

    models = first_encounter.get("models") or {}
    _add_table(sections, "### First-encounter field", ("Development field", "Held-out partners"), [
        (joined_values(first_encounter.get("development_field")), joined_values(first_encounter.get("held_out_partners"))),
    ])
    _add_table(sections, "#### First-encounter scores across held-out partners", (
        "Candidate", *ESTIMATE_COLUMNS, "Partners missing matched cases", "Excluded matched cases by partner",
    ), (
        (candidate, *_estimate(row.get("equal_partner_outcome")), joined_values(row.get("partners_missing_matched_cases")),
         _counts(row.get("excluded_matched_cases_by_partner")))
        for candidate, row in models.items()
    ))
    _add_table(sections, "#### First-encounter scores by partner", (
        "Candidate", "Partner", *ESTIMATE_COLUMNS, "Unmatched completed games by seat",
    ), (
        (candidate, row.get("partner"), *_estimate(row.get("seat_balanced_outcome")),
         joined_values(row.get("unmatched_completed_games_by_seat"), " / "))
        for candidate, model in models.items() for row in model.get("partner_scores") or ()
    ))
    _add_table(sections, "#### First-encounter scores by candidate seat", (
        "Candidate", "Partner", "Candidate seat", *OUTCOME_COLUMNS,
    ), (
        (candidate, row.get("partner"), seat.get("candidate_seat"), *_outcome(seat))
        for candidate, model in models.items() for row in model.get("partner_scores") or ()
        for seat in row.get("by_seat") or ()
    ))
    paired = first_encounter.get("paired_differences") or ()
    _add_table(sections, "#### First-encounter differences by partner (left minus right)", (
        "Left", "Right", "Partner", *DIFFERENCE_COLUMNS,
    ), _comparison_rows(paired))
    _add_table(sections, "#### First-encounter differences by candidate seat (left minus right)", (
        "Left", "Right", "Partner", "Candidate seat", *DIFFERENCE_COLUMNS,
    ), _direction_rows(paired))
    _add_table(sections, "#### First-encounter field differences (left minus right)", (
        "Left", "Right", *DIFFERENCE_COLUMNS,
    ), (
        (row.get("left"), row.get("right"), *_difference(row))
        for row in first_encounter.get("field_differences") or ()
    ))


def _render_provenance(sections, report):
    bootstrap = report.get("bootstrap") or {}
    _add_table(sections, "### Schedule and scoring settings", ("Setting", "Value"), [
        ("Pairing scope", report.get("pairing_scope")),
        ("Bootstrap unit", bootstrap.get("unit")),
        ("Bootstrap samples", bootstrap.get("samples")),
        ("Bootstrap seed", bootstrap.get("seed")),
        ("Bot versions", joined_values(report.get("bot_versions"))),
    ])
    _add_table(sections, "#### Saved deal schedule", (
        "Deal", "Seed", "Starting seat", "Rules version", "Hint budget",
    ), (
        (row.get("deal_id"), row.get("seed"), row.get("starting_seat"), row.get("rules_version"), row.get("hint_budget"))
        for row in report.get("deal_schedule") or ()
    ))
    _add_table(sections, "#### Returned model versions", ("Model", "Returned versions"), (
        (model, joined_values(versions)) for model, versions in (report.get("model_versions") or {}).items()
    ))

    provenance = report.get("provenance")
    if not provenance:
        return

    _add_table(sections, "### Reused games", ("Setting", "Value"), [
        ("Selection rule", provenance.get("selection")),
        ("Overlapping games", provenance.get("overlapping_games")),
    ])
    _add_table(sections, "#### Source run coverage", (
        "Source", "Run ID", "Status", "Provider", "Pairing scope", "Pricing basis",
        "Scheduled", "Completed", "Selected", "Selected completed",
    ), (
        (
            name, row.get("run_id"), row.get("experiment_status"), row.get("provider"),
            row.get("pairing_scope"), row.get("pricing_basis"), row.get("scheduled_games"),
            row.get("completed_games"), row.get("selected_games"), row.get("selected_completed_games"),
        )
        for name, row in (provenance.get("coverage") or {}).items()
    ))
    _add_table(sections, "#### Selected games", (
        "Game", "Deal", "Repeat", "Seat 0", "Seat 1", "Selected run ID", "Status", "Available sources",
    ), (
        (
            row.get("game_id"), row.get("deal_id"), row.get("repeat"),
            _seat(row.get("lineup"), 0), _seat(row.get("lineup"), 1),
            row.get("source_run_id"), row.get("status"),
            joined_values(
                f"Run {source.get('run_id', '—')}, {source.get('game_id', '—')} ({source.get('status', '—')})"
                for source in row["available_sources"]
            ) if row.get("available_sources") is not None else None,
        )
        for row in provenance.get("games") or ()
    ))


def render(report: dict) -> str:
    """Format the tournament payload without recalculating scores or uncertainty."""
    sections = [
        "## Hanabi tournament",
        "Scores are in team points. Higher scores are better. Seat-balanced scores weight the saved directions "
        "equally, and field scores weight eligible partners equally. Complete-deal estimates and their intervals "
        "use only deals and repeats with all contributing results.",
    ]
    _add_table(sections, "### Ordered pairings", ("Seat 0", "Seat 1", *OUTCOME_COLUMNS), (
        (_seat(row.get("lineup"), 0), _seat(row.get("lineup"), 1), *_outcome(row))
        for row in report.get("ordered_pairings") or ()
    ))
    formats = {"cross_play": "Cross-play", "self_play": "Self-play", "bot_control": "Bot control"}
    _add_table(sections, "### Cross-play, self-play, and bot controls", (
        "Candidate", "Partner", "Format", "Ordered lineups", "Scheduled by direction",
        "Completed by direction", "Seat-balanced score", "Complete-deal estimate", *ESTIMATE_COLUMNS[1:],
    ), (
        (
            row.get("candidate"), row.get("partner"), formats.get(row.get("format"), row.get("format")),
            joined_values((joined_values(lineup, " → ") for lineup in row["ordered_pairs"]), " / ")
            if row.get("ordered_pairs") is not None else None,
            joined_values(row.get("scheduled_games_by_direction"), " / "),
            joined_values(row.get("completed_games_by_direction"), " / "),
            number(row.get("score")), *_estimate(row.get("complete_deal_estimate")),
        )
        for row in report.get("candidate_partner_scores") or ()
    ))
    _render_fields(sections, report.get("fields") or {})
    _render_comparisons(sections, report)
    _render_first_encounter(sections, report.get("first_encounter"))
    _render_provenance(sections, report)
    return "\n\n".join(sections)
