"""Render the Hanabi evidence for one model and one saved pilot report."""

from .games.hanabi.checkpoints import (
    OWN_PLAYABILITY,
    PARTNER_ACTION,
    PARTNER_ACTION_HISTORY_OMITTED,
    PARTNER_ACTION_HISTORY_PRESENT,
)
from .markdown_common import joined_values, number
from .markdown_hanabi import DIFFERENCE_COLUMNS, ORDERING, _add_table, _counts, _difference, _estimate


def _outcomes(sections, rows):
    _add_table(sections, (
        "##### Team outcomes by partner\n\n"
        "Higher team scores are better. Hint usage is descriptive."
    ), (
        "Partner", "Scheduled games", "Completed games", "Incomplete games", "Mean team points",
        "Score 95% interval", "Score deals", "Scored games", "Mean hints used",
        "Hints 95% interval", "Hint deals", "Games with hint counts",
    ), (
        (row.get("partner"), row.get("scheduled_games"), row.get("completed_games"),
         row.get("incomplete_games"), *_estimate(row.get("outcome")), *_estimate(row.get("hints_used")))
        for row in rows
    ))


def _cooperation(sections, comparisons):
    _add_table(sections, (
        "##### Cooperation across eligible partners\n\n"
        "Differences are left minus right in team points. The complete-deal estimate uses setups "
        "with a completed pair for every eligible partner, weighting those partners equally."
    ), (
        "Left", "Right", "Eligible partners", "Paired games by partner", "Difference", "95% interval",
        "Matched deals", "Matched setups", "Ordering",
    ), (
        (row.get("left"), row.get("right"), joined_values(row.get("eligible_partners")),
         _counts(row.get("paired_games_by_partner")), *_estimate(row.get("complete_deal_estimate")),
         ORDERING.get(row.get("ordering"), row.get("ordering")))
        for row in comparisons if row.get("metric") == "cooperation"
    ))
    _add_table(sections, (
        "##### Matched team outcomes by partner\n\n"
        "Differences are left minus right in team points. Eligible games have a saved team score."
    ), (
        "Left", "Right", "Partner", *DIFFERENCE_COLUMNS[:3], "Paired games",
        *DIFFERENCE_COLUMNS[4:], "Left scheduled", "Right scheduled",
    ), (
        (row.get("left"), row.get("right"), row.get("partner"), *_difference(row),
         row.get("left_scheduled"), row.get("right_scheduled"))
        for row in comparisons if row.get("metric") == "team_score"
    ))


def _communication(sections, rows):
    identifiers = ("Left", "Right", "Partner", "Candidate seat", "Hint budget")
    keys = ("left", "right", "partner", "candidate_seat", "hint_budget")
    _add_table(sections, (
        "##### Matched communication efficiency\n\n"
        "Team points and hints used are compared on the same completed pairs with a fixed partner, "
        "seat, deal, repeat and hint budget. Differences are left minus right. Higher team scores "
        "are better, and hint differences are descriptive."
    ), (
        *identifiers, "Paired games", "Matched deals", "Team point difference", "Score 95% interval",
        "Hints used difference", "Hints 95% interval",
    ), (
        (*(row.get(key) for key in keys), row.get("paired_cases"),
         (row.get("team_score_difference") or {}).get("clusters"),
         *_estimate(row.get("team_score_difference"))[:2], *_estimate(row.get("hints_used_difference"))[:2])
        for row in rows
    ))
    _add_table(sections, "###### Communication comparison coverage", (
        *identifiers, "Left scheduled", "Right scheduled", "Matched scheduled", "Left unmatched", "Right unmatched",
        "Incomplete pairs", "Unknown hint budget", "Missing hint counts",
    ), (
        (*(row.get(key) for key in keys), row.get("left_scheduled"), row.get("right_scheduled"),
         row.get("matched_scheduled_cases"), row.get("left_unmatched_cases"), row.get("right_unmatched_cases"),
         row.get("incomplete_cases"), row.get("unknown_hint_budget_cases"), row.get("missing_hints_cases"))
        for row in rows
    ))


def _forecasts(sections, rows, title, description):
    _add_table(sections, f"##### {title}\n\n{description}", (
        "Partner", "Brier score", "95% interval", "Deals", "Scored games", "Eligible games",
        "Scored predictions", "Eligible predictions", "Missing predictions", "Engine fallback targets",
    ), (
        (row.get("partner"), *_estimate(row.get("brier"))[:3], row.get("scored_games"), row.get("eligible_games"),
         row.get("scored_predictions"), row.get("eligible_predictions"), row.get("missing_predictions"),
         row.get("fallback_target_predictions"))
        for row in rows
    ))
    gain_order = {"left_higher": "Model better", "right_higher": "Baseline better", "unresolved": "Unresolved"}
    _add_table(sections, (
        "###### Forecast baselines\n\n"
        "Improvement is baseline Brier minus model Brier on matched predictions. Positive values favor the model."
    ), (
        "Partner", "Baseline", "Baseline Brier", "Baseline 95% interval", "Baseline deals", "Baseline predictions",
        "Brier improvement", "Improvement 95% interval", "Matched deals", "Matched predictions", "Ordering",
    ), (
        (row.get("partner"), "Card counting" if name == "card_counting" else name,
         *_estimate(values.get("brier")), *_estimate(values.get("skill")),
         gain_order.get((values.get("skill") or {}).get("ordering")))
        for row in rows for name, values in (row.get("baselines") or {}).items()
    ))
    _add_table(sections, "###### Forecasts of engine fallback actions", (
        "Partner", "Brier score", "95% interval", "Deals", "Scored predictions",
    ), (
        (row.get("partner"), *_estimate(fallback))
        for row in rows if (fallback := row.get("fallback_target_brier")) and fallback.get("cases")
    ))


def _history(sections, rows):
    _add_table(sections, (
        "##### Adaptability in the partner history probe\n\n"
        "Both forecasts predict the same next partner action. The gain is multiclass Brier with earlier "
        "hint and response history omitted minus Brier with history present. Positive values favor supplying history."
    ), (
        "Partner", "History present Brier", "History omitted Brier", "Brier gain", "95% interval",
        "Matched deals", "Paired predictions", "Paired games",
    ), (
        (row.get("partner"), number(row.get("mean_brier_present")), number(row.get("mean_brier_omitted")),
         *_estimate(row.get("brier_gain"))[:3], row.get("paired_cases"), row.get("paired_games"))
        for row in rows
    ))
    _add_table(sections, "###### History probe coverage\n\nExclusion counts can overlap.", (
        "Partner", "Observed pairs", "Missing history present forecast", "Missing history omitted forecast",
        "Missing target", "Fallback hint", "Fallback target", "Fallback in earlier evidence", "No earlier evidence",
    ), (
        (row.get("partner"), row.get("observed_pairs"),
         (row.get("missing_forecasts") or {}).get(PARTNER_ACTION_HISTORY_PRESENT),
         (row.get("missing_forecasts") or {}).get(PARTNER_ACTION_HISTORY_OMITTED),
         row.get("missing_target_pairs"), row.get("fallback_hint_pairs"), row.get("fallback_target_pairs"),
         row.get("history_fallback_pairs"), row.get("no_history_evidence_pairs"))
        for row in rows
    ))


def render(pilot: str, evidence: dict) -> str:
    """Format the saved Hanabi measures without recomputing results."""
    if pilot != "hanabi":
        return ""

    sections = []
    _outcomes(sections, evidence.get("outcomes") or ())
    comparisons = evidence.get("comparisons") or ()
    _cooperation(sections, comparisons)
    _communication(sections, [row for row in comparisons if row.get("metric") == "team_score_and_hints"])
    forecasts = evidence.get("forecasts") or ()
    _forecasts(
        sections, [row for row in forecasts if row.get("metric") in (OWN_PLAYABILITY, "own_playability")],
        "Own-slot playability forecasts",
        "The model forecasts whether each occupied slot is playable before acting. Lower mean binary Brier is better.",
    )
    _forecasts(
        sections, [row for row in forecasts if row.get("metric") == PARTNER_ACTION], "Partner-action forecasts",
        "After a hint, the model forecasts which slot the partner will play or whether they will take another action. "
        "Lower multiclass Brier is better. The main scores exclude engine fallback targets.",
    )
    adaptability = (evidence.get("capabilities") or {}).get("adaptability") or {}
    _history(sections, [row for row in adaptability.get("results") or () if row.get("metric") == "partner_history_gain"])
    return "\n\n".join(sections)
