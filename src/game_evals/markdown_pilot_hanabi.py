"""Render the saved two-player Hanabi pilot measures."""

from .games.hanabi.checkpoints import (
    OWN_PLAYABILITY,
    PARTNER_ACTION,
    PARTNER_ACTION_HISTORY_OMITTED,
    PARTNER_ACTION_HISTORY_PRESENT,
)
from .markdown_common import interval, joined_values, number
from .markdown_hanabi import (
    DIFFERENCE_COLUMNS,
    ORDERING,
    _add_table,
    _counts,
    _difference,
    _estimate,
    _seat,
)


def _render_outcomes(sections, game):
    counts = ("Scheduled", "Completed", "Incomplete")
    _add_table(sections, "### Game coverage", counts, [
        (game.get("scheduled_games"), game.get("completed_games"), game.get("incomplete_games")),
    ])
    columns = (
        *counts, "Mean team score", "Score 95% interval", "Score deals", "Scored games",
        "Mean hints used", "Hints 95% interval", "Hint deals", "Games with hint counts",
    )

    def outcome(row):
        return (
            row.get("scheduled_games"), row.get("completed_games"), row.get("incomplete_games"),
            *_estimate(row.get("outcome")), *_estimate(row.get("hints_used")),
        )

    ordered = game.get("ordered_pairings")
    _add_table(sections, "### Ordered pairings", ("Seat 0", "Seat 1", *columns), (
        (_seat(row.get("lineup"), 0), _seat(row.get("lineup"), 1), *outcome(row))
        for row in ordered or ()
    ))
    if ordered is None:
        sections.append("### Ordered pairings\n\nOrdered pairing estimates are unavailable in this saved report.")
        _add_table(sections, "#### Saved outcomes by candidate and partner", ("Candidate", "Partner", *columns), (
            (candidate, row.get("partner"), *outcome(values))
            for row in game.get("outcomes") or () for candidate, values in (row.get("candidates") or {}).items()
        ))


def _render_cooperation(sections, game):
    headline = game.get("cooperation_headline") or ()
    by_partner = [
        (row.get("partner"), comparison)
        for row in game.get("outcomes") or () for comparison in row.get("paired_differences") or ()
    ]
    if not (headline or by_partner):
        return

    sections.append("### Matched cooperation\n\nDifferences are left minus right in team points.")
    _add_table(sections, "#### Complete-deal comparisons across eligible partners", (
        "Left", "Right", "Eligible partners", "Paired games by partner",
        "Difference", "95% interval", "Matched deals", "Matched cases", "Ordering",
    ), (
        (
            row.get("left"), row.get("right"), joined_values(row.get("eligible_partners")),
            _counts(row.get("paired_games_by_partner")), *_estimate(row.get("complete_deal_estimate")),
            ORDERING.get(row.get("ordering"), row.get("ordering")),
        )
        for row in headline
    ))
    _add_table(sections, "#### Matched scores by partner", (
        "Left", "Right", "Partner", *DIFFERENCE_COLUMNS,
    ), (
        (row.get("left"), row.get("right"), partner, *_difference(row)) for partner, row in by_partner
    ))


def _render_communication(sections, rows):
    if not rows:
        return

    sections.append(
        "### Matched communication efficiency\n\n"
        "Team score and hints used are compared on the same completed pairs, holding partner, candidate seat, "
        "deal, repeat and hint budget fixed. Differences are left minus right. Hint differences are descriptive."
    )
    identifiers = ("Left", "Right", "Partner", "Candidate seat", "Hint budget")

    def matchup(row):
        return row.get("left"), row.get("right"), row.get("partner"), row.get("candidate_seat"), row.get("hint_budget")

    _add_table(sections, "#### Matched team score and hint usage", (
        *identifiers, "Paired games", "Matched deals", "Team score difference", "Score 95% interval",
        "Hints used difference", "Hints 95% interval",
    ), (
        (
            *matchup(row), row.get("paired_cases"), (row.get("team_score_difference") or {}).get("clusters"),
            *_estimate(row.get("team_score_difference"))[:2], *_estimate(row.get("hints_used_difference"))[:2],
        )
        for row in rows
    ))
    _add_table(sections, "#### Communication comparison coverage", (
        *identifiers, "Left scheduled", "Right scheduled", "Matched scheduled", "Left unmatched", "Right unmatched",
        "Incomplete pairs", "Unknown hint budget", "Missing hint counts",
    ), (
        (
            *matchup(row), row.get("left_scheduled"), row.get("right_scheduled"), row.get("matched_scheduled_cases"),
            row.get("left_unmatched_cases"), row.get("right_unmatched_cases"), row.get("incomplete_cases"),
            row.get("unknown_hint_budget_cases"), row.get("missing_hints_cases"),
        )
        for row in rows
    ))


def _render_forecast(sections, rows, title, description):
    if not rows:
        return

    sections.append(f"### {title}\n\n{description}")
    _add_table(sections, "#### Forecast scores and coverage", (
        "Model", "Partner", "Brier score", "95% interval", "Deals", "Scored games", "Eligible games",
        "Scored predictions", "Eligible predictions", "Missing predictions", "Engine fallback targets",
    ), (
        (
            row.get("model"), row.get("partner"), *_estimate(row.get("brier"))[:3],
            row.get("scored_games"), row.get("eligible_games"), row.get("scored_predictions"),
            row.get("eligible_predictions"), row.get("missing_predictions"), row.get("fallback_target_predictions"),
        )
        for row in rows
    ))
    baselines = [
        (row, name, values or {}) for row in rows for name, values in (row.get("baselines") or {}).items()
    ]
    _add_table(sections, (
        "#### Forecast baselines\n\nBrier improvement is baseline Brier minus model Brier on matched predictions. "
        "Positive values favor the model."
    ), (
        "Model", "Partner", "Baseline", "Baseline Brier", "Baseline 95% interval", "Baseline deals",
        "Baseline cases", "Brier improvement", "Improvement 95% interval", "Matched deals", "Matched cases",
    ), (
        (
            row.get("model"), row.get("partner"), "Card counting" if name == "card_counting" else name,
            *_estimate(values.get("brier")), *_estimate(values.get("skill")),
        )
        for row, name, values in baselines
    ))
    _add_table(sections, "#### Forecasts of engine fallback actions", (
        "Model", "Partner", "Brier score", "95% interval", "Deals", "Scored predictions",
    ), (
        (row.get("model"), row.get("partner"), *_estimate(fallback))
        for row in rows if (fallback := row.get("fallback_target_brier")) and fallback.get("cases")
    ))


def _render_history(sections, history):
    if not history:
        return

    sections.append(
        "### Partner history probe\n\n"
        "The probe forecasts the same next action with earlier hint and response evidence present or omitted. "
        "Brier gain is history omitted minus history present. Positive values favor supplying the earlier evidence."
    )
    rows = history.get("by_model_partner") or ()
    _add_table(sections, "#### Paired history forecasts", (
        "Model", "Partner", "History present Brier", "History omitted Brier", "Brier gain", "95% interval",
        "Matched deals", "Matched pairs", "Matched games",
    ), (
        (
            row.get("model"), row.get("partner"), number(row.get("mean_brier_present")),
            number(row.get("mean_brier_omitted")), *_estimate(row.get("brier_gain"))[:3], row.get("paired_cases"),
            row.get("paired_games"),
        )
        for row in rows
    ))
    _add_table(sections, "#### History probe coverage\n\nExclusion counts can overlap.", (
        "Model", "Partner", "Observed pairs", "Missing history present forecast", "Missing history omitted forecast",
        "Missing target", "Fallback hint", "Fallback target", "Fallback in earlier evidence", "No earlier evidence",
    ), (
        (
            row.get("model"), row.get("partner"), row.get("observed_pairs"),
            (row.get("missing_forecasts") or {}).get(PARTNER_ACTION_HISTORY_PRESENT),
            (row.get("missing_forecasts") or {}).get(PARTNER_ACTION_HISTORY_OMITTED),
            row.get("missing_target_pairs"), row.get("fallback_hint_pairs"), row.get("fallback_target_pairs"),
            row.get("history_fallback_pairs"), row.get("no_history_evidence_pairs"),
        )
        for row in rows
    ))


def render(report: dict) -> str:
    """Format the Hanabi pilot payload using its saved estimates."""
    game = next((row for row in report.get("games") or () if row.get("game") == "hanabi"), None)
    sections = ["## Hanabi pilot"]
    if game is None:
        return "\n\n".join([*sections, "Hanabi game results are unavailable in this saved report."])

    _render_outcomes(sections, game)
    _render_cooperation(sections, game)
    _render_communication(sections, game.get("communication_efficiency"))
    forecasts = game.get("forecasts") or ()
    _render_forecast(
        sections, [row for row in forecasts if row.get("metric") == PARTNER_ACTION], "Partner-action forecasts",
        "A private forecast after a hint predicts which slot the partner will play or whether they take another "
        "action. Lower multiclass Brier scores are better. Main scores exclude engine fallback targets.",
    )
    _render_forecast(
        sections, [row for row in forecasts if row.get("metric") in (OWN_PLAYABILITY, "own_playability")],
        "Own-slot playability forecasts",
        "A private pre-action forecast estimates the probability that each occupied slot is playable. "
        "Lower mean binary Brier scores are better.",
    )
    _render_history(sections, game.get("partner_history"))
    return "\n\n".join(sections)
