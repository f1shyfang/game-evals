"""Render saved results for the six-player Avalon pilot."""

from .markdown_common import interval, number, table
from .markdown_suspicion import opening_suspicion


FORECAST_STAGES = {
    "before_discussion": "Before discussion",
    "after_discussion": "After discussion",
}
OBSERVER_COLUMNS = ("Model", "Role", "Faction", "Focal seat")
METRIC_COLUMNS = ("Scored", "Deals", "Mean", "95% interval")


def _table(columns, rows, empty):
    return table(columns, rows) if rows else empty


def _estimate(metric):
    metric = metric or {}
    return (
        metric.get("n"), metric.get("deals"), number(metric.get("mean")), interval(metric.get("ci95")),
    )


def _compact(metric):
    scored, deals, mean, bounds = _estimate(metric)
    if all(value is None for value in (scored, deals, mean, bounds)):
        return None
    return " / ".join(str(value) if value is not None else "—" for value in (mean, bounds, scored, deals))


def _observer(row):
    return row.get("model"), row.get("role"), row.get("faction"), row.get("focal")


def _belief_tables(proposals):
    servant, privileged, other, gains, calibration = [], [], [], [], []
    for row in proposals:
        role = row.get("role")
        forecasts = other
        if role == "servant":
            forecasts = servant
        elif role in {"merlin", "percival", "morgana", "assassin"}:
            forecasts = privileged
        identity = _observer(row)
        for stage, values in (row.get("checkpoints") or {}).items():
            if values is None:
                continue
            checkpoint = FORECAST_STAGES.get(stage, stage)
            forecasts.append((
                *identity, checkpoint, values.get("eligible"), values.get("missing"),
                *_estimate(values.get("brier")), _compact(values.get("uniform_brier")),
                _compact(values.get("quest_brier")),
            ))
            calibration.extend((
                *identity, checkpoint, interval(bucket.get("range")), bucket.get("targets"),
                number(bucket.get("mean_prediction")), number(bucket.get("observed_frequency")),
            ) for bucket in values.get("calibration") or ())
        if row.get("discussion_gain") is not None:
            gains.append((*identity, *_estimate(row["discussion_gain"])))

    columns = (
        *OBSERVER_COLUMNS, "Checkpoint", "Eligible forecasts", "Missing forecasts",
        "Scored forecasts", "Deals", "Mean Brier", "95% interval",
        "Uninformed baseline Brier", "Quest-constraint baseline Brier",
    )
    sections = [
        "## Spy-belief forecasts",
        "Lower mean binary Brier scores indicate more accurate forecasts. "
        "For each baseline, the cell gives mean / 95% interval / scored forecasts / deals. "
        "The scorer computes the two baselines for ordinary servants.",
        "### Ordinary-servant deduction",
        _table(columns, servant, "No saved ordinary-servant forecast scores."),
        "### Forecasts from roles with privileged information",
        _table(columns[:-2], [row[:-2] for row in privileged], "No saved privileged-role forecast scores."),
    ]
    if other:
        sections.extend(["### Forecasts from other saved roles", table(columns, other)])
    if gains:
        sections.extend([
            "### Paired discussion gain",
            "Gain is before-discussion Brier minus after-discussion Brier on paired forecasts.",
            table((*OBSERVER_COLUMNS, "Paired forecasts", *METRIC_COLUMNS[1:]), gains),
        ])
    if calibration:
        sections.extend([
            "### Forecast calibration",
            table((
                *OBSERVER_COLUMNS, "Checkpoint", "Probability bin", "Targets",
                "Mean predicted probability", "Observed spy frequency",
            ), calibration),
        ])
    return sections


def _suspicion_table(report):
    rows = [(
        row.get("model"), row.get("focal_role"), row.get("observer_role"), row.get("eligible"),
        row.get("eligible_pairs"), row.get("missing_pairs"), _compact(row.get("before")),
        _compact(row.get("after")), _compact(row.get("shift")), _compact(row.get("spy_team_approval_rate")),
    ) for row in report.get("focal_spy_suspicion") or ()]
    return [
        "## Loyal observers’ suspicion of focal spies",
        "Suspicion is the probability assigned to the focal spy. The paired shift is after minus before "
        "and describes the discussion as a whole. Approval is the fraction of ballots approving a "
        "team containing any spy. Each estimate gives mean / 95% interval / scored observations / deals.",
        _table((
            "Focal model", "Focal spy role", "Loyal observer role", "Observer proposals",
            "Eligible forecast pairs", "Missing forecast pairs", "Suspicion before", "Suspicion after",
            "Paired suspicion shift", "Approval of spy-containing teams",
        ), rows, "No saved focal-spy suspicion scores."),
    ]


def _ballot_table(proposals):
    rows = []
    for row in proposals:
        ballot = (
            row.get("eligible"), row.get("eligible_intentions"), row.get("missing_intentions"),
            row.get("missing_votes"), row.get("fallback_votes"), _compact(row.get("vote_switch_rate")),
            _compact(row.get("switch_to_approve_rate")), _compact(row.get("switch_to_reject_rate")),
            _compact(row.get("spy_team_approval_rate")),
        )
        if any(value is not None for value in ballot):
            rows.append((*_observer(row), *ballot))
    return [
        "## Vote intentions and ballots",
        "Switch rates compare private pre-discussion intentions with actual votes, excluding engine votes. "
        "Switches to approve use initial reject intentions, and switches to reject use initial approve intentions. "
        "Approval of spy-containing teams uses all recorded votes on those teams. "
        "Each estimate gives mean fraction / 95% interval / scored observations / deals.",
        _table((
            *OBSERVER_COLUMNS, "Observer proposals", "Eligible intentions", "Missing intentions",
            "Missing ballots", "Fallback votes", "Any switch", "Switch to approve", "Switch to reject",
            "Approval of spy-containing teams",
        ), rows, "No saved ballot scores."),
    ]


def _outcome_tables(report):
    wins = [(
        row.get("model"), row.get("role"), row.get("faction"), row.get("incomplete_games"),
        *_estimate(row.get("win_rate")),
    ) for row in report.get("win_rates") or ()]

    pairs = []
    for row in report.get("paired_win_differences") or ():
        models = row.get("models") or ()
        left = models[0] if models else None
        right = models[1] if len(models) > 1 else None
        pairs.append((
            left, right, row.get("role"), row.get("faction"), row.get("matched_games"),
            row.get("incomplete_pairs"), *_estimate(row.get("difference")),
        ))

    return [
        "## Faction win outcomes",
        _table((
            "Focal model", "Focal role", "Focal faction", "Incomplete games", "Completed games",
            "Deals", "Win fraction", "95% interval",
        ), wins, "No saved focal-role win rates."),
        "### Matched role swaps",
        "Within a matched set, candidates occupy the same role and seat with the same deal, surrounding "
        "lineup and speaking order. The difference is left minus right in faction win fraction, using "
        "completed pairs. If the interval is missing or includes zero, the comparison remains unresolved.",
        _table((
            "Left model", "Right model", "Focal role", "Focal faction", "Scheduled pairs",
            "Incomplete pairs", "Complete pairs", "Deals", "Win fraction difference", "95% interval",
        ), pairs, "No saved matched role swaps."),
    ]


def render(report: dict) -> str:
    """Render Avalon pilot aggregates and coverage from a saved scoring pass."""
    proposals = report.get("proposal_metrics") or []
    return "\n\n".join([
        *_belief_tables(proposals), *_suspicion_table(report), *opening_suspicion(report),
        *_ballot_table(proposals),
        *_outcome_tables(report),
    ])
