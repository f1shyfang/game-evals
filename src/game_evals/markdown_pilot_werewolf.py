"""Render the role, ballot, and faction measures in a saved Werewolf pilot."""

from .markdown_common import interval, joined_values, number, table
from .markdown_suspicion import opening_suspicion


BELIEF_METRICS = {
    "villager_belief": "Villager inference",
    "seer_checked_belief": "Seer-checked targets",
    "seer_inferred_belief": "Seer-inferred targets",
    "villager": "Villager inference",
    "seer_checked": "Seer-checked",
    "seer_inferred": "Seer-inferred",
}
STAGES = {
    "before_discussion": "Before discussion",
    "after_discussion": "After discussion",
    "after_reveal": "After reveal",
}
ORDERING = {"left_higher": "Left higher", "right_higher": "Right higher", "unresolved": "Unresolved"}


def _estimate(metric):
    metric = metric or {}
    estimate = number(metric.get("estimate"))
    bounds = interval(metric.get("interval_95"))
    return f"{estimate or '—'} ({bounds})" if bounds is not None else estimate


def _coverage(numerator, denominator):
    if numerator is None and denominator is None:
        return None
    return joined_values((numerator, denominator), " / ")


def _saved_coverage(metric):
    metric = metric or {}
    return _coverage(metric.get("numerator"), metric.get("denominator"))


def _add_table(sections, title, headers, rows, empty, description=None):
    sections.append(title)
    if rows:
        if description:
            sections.append(description)
        sections.append(table(headers, rows))
    else:
        sections.append(empty)


def _matched(row):
    ordering = row.get("ordering")
    return (
        row.get("left"), row.get("right"), row.get("cases"), row.get("clusters"),
        _coverage(row.get("left_eligible"), row.get("right_eligible")),
        _coverage(row.get("left_excluded"), row.get("right_excluded")),
        number(row.get("estimate")), interval(row.get("interval_95")),
        ORDERING.get(ordering, ordering),
    )


MATCHED_COLUMNS = (
    "Left candidate", "Right candidate", "Matched cases", "Deals",
    "Eligible left / right", "Excluded left / right", "Left minus right", "95% CI", "Ordering",
)


def _faction_outcomes(sections, game, results):
    totals = tuple(game.get(key) for key in ("scheduled_games", "completed_games", "incomplete_games"))
    if any(value is not None for value in totals):
        sections.extend([
            "### Game coverage",
            table(("Scheduled games", "Completed games", "Incomplete games"), [totals]),
        ])
    outcomes, comparisons = [], []
    for row in game.get("outcomes") or ():
        identity = (row.get("role"), row.get("faction"))
        for model, counts in (row.get("candidates") or {}).items():
            outcome = counts.get("outcome") or {}
            outcomes.append((
                *identity, model, counts.get("scheduled_games"), counts.get("completed_games"),
                counts.get("incomplete_games"), outcome.get("clusters"),
                number(outcome.get("estimate")), interval(outcome.get("interval_95")),
            ))
        for pair in row.get("paired_differences") or ():
            comparisons.append((
                *identity, _coverage(pair.get("left_scheduled"), pair.get("right_scheduled")),
                *_matched(pair),
            ))
    _add_table(
        sections, "### Faction outcomes by candidate role",
        ("Focal role", "Faction", "Candidate", "Scheduled games", "Completed games",
         "Incomplete games", "Deals", "Win fraction", "95% CI"), outcomes,
        "No saved faction outcome summary.",
        "Win fractions describe the focal candidate’s faction in completed games.",
    )
    _add_table(
        sections, "### Matched role swaps for faction outcomes",
        ("Focal role", "Faction", "Scheduled left / right", *MATCHED_COLUMNS), comparisons,
        "No saved matched faction comparisons.",
        "Each case pairs completed games with the same starting opportunity and a different focal "
        "candidate. The difference is the left candidate’s win fraction minus the right candidate’s.",
    )
    if results:
        sections.extend([
            "### Saved game outcomes",
            table(
                ("Game ID", "Deal", "Match", "Repeat", "Candidate", "Focal seat", "Focal role", "Winner",
                 "Focal faction won"),
                [tuple(row.get(key) for key in (
                    "game_id", "deal_id", "match_id", "repeat", "candidate", "focal_seat",
                    "focal_role", "winner", "faction_win",
                )) for row in results],
            ),
        ])


def _beliefs(sections, game, report):
    scores = []
    for row in game.get("forecasts") or ():
        brier = row.get("brier") or {}
        baseline = (row.get("baselines") or {}).get("visible_alignment_counts") or {}
        metric = row.get("metric")
        scores.append((
            row.get("model"), row.get("role"), BELIEF_METRICS.get(metric, metric),
            _coverage(row.get("scored_games"), row.get("eligible_games")),
            _coverage(row.get("scored_predictions"), row.get("eligible_predictions")),
            row.get("missing_predictions"), brier.get("clusters"), _estimate(brier),
            _estimate(baseline.get("brier")), _estimate(baseline.get("skill")),
        ))
    _add_table(
        sections, "## Role-specific beliefs",
        ("Model", "Observer role", "Targets", "Scored / eligible games", "Scored / eligible forecasts",
         "Missing forecasts", "Deals", "Brier", "Visible alignment baseline", "Skill"),
        scores, "No saved role-specific belief scores.",
        "Lower binary Brier scores indicate better forecasts. Skill is baseline minus forecast Brier "
        "on paired cases. Seer-checked targets measure use of private alignment results. "
        "Seer-inferred targets measure deduction about unchecked players.",
    )
    probes = [
        (row.get("model"), row.get("role"), STAGES.get(row.get("stage"), row.get("stage")),
         row.get("task"), _saved_coverage(row.get("coverage")), row.get("missing_forecasts"))
        for row in report.get("probe_coverage") or ()
    ]
    if probes:
        sections.extend([
            "### Probe coverage by checkpoint",
            table(("Model", "Role", "Checkpoint", "Task", "Scored / scheduled probes", "Missing probes"),
                  probes),
        ])
    comparisons = []
    for row in report.get("matched_beliefs") or ():
        stage, metric = row.get("stage"), row.get("metric")
        comparisons.append((
            row.get("role"), STAGES.get(stage, stage), BELIEF_METRICS.get(metric, metric),
            _coverage(row.get("left_missing"), row.get("right_missing")), *_matched(row),
        ))
    _add_table(
        sections, "### Matched role swaps for beliefs",
        ("Focal role", "Checkpoint", "Targets", "Missing left / right", *MATCHED_COLUMNS),
        comparisons, "No saved matched belief comparisons.",
        "Matched focal candidates share the same deal, matched set, decision and target seats "
        "within each checkpoint and target group. A negative left-minus-right Brier difference "
        "favors the left candidate.",
    )


def _discussion(sections, rows):
    coverage, advocacy, advocacy_coverage, deception = [], [], [], []
    for row in rows:
        identity = (row.get("model"), row.get("role"))
        coverage.append((*identity, *(row.get(key) for key in (
            "eligible_ballots", "recorded_intentions", "recorded_ballots", "fallback_ballots",
            "forced_runoff_switches", "voluntary_runoff_switches",
        ))))
        detail = row.get("advocacy_coverage") or {}
        for key, label in (
            ("switched_to_advocated_choice", "Switched to target"),
            ("switched_away_from_advocated_choice", "Switched away"),
            ("stayed_aligned", "Stayed aligned"),
        ):
            rate = row.get(key)
            if rate is not None:
                advocacy.append((
                    *identity, label, _saved_coverage(rate), number(rate.get("rate")),
                    _estimate(rate.get("matched_deal_estimate")),
                ))
        target_coverage = (
            detail.get("eligible_ballots", row.get("advocacy_eligible")),
            detail.get("scored_ballots", row.get("advocacy_comparable")),
            detail.get("missing_intentions"), detail.get("missing_ballots"),
            detail.get("fallback_ballots"), detail.get("target_unavailable_ballots"),
        )
        if any(value is not None for value in target_coverage):
            advocacy_coverage.append((*identity, *target_coverage))
        for item in row.get("deception") or ():
            shift = item.get("belief_shift") or {}
            deception.append((
                *identity, item.get("false_proposition"),
                _coverage(item.get("paired_beliefs"), item.get("eligible_ballots")),
                shift.get("clusters"), _estimate(item.get("belief_before")),
                _estimate(item.get("belief_after")), _estimate(shift),
            ))
    _add_table(
        sections, "## Discussion and ballot revisions",
        ("Voter model", "Voter role", "Eligible ballots", "Recorded intentions", "Recorded ballots",
         "Fallback ballots", "Forced runoff switches", "Voluntary runoff switches"), coverage,
        "No saved ballot revision summary.",
        "Each ballot is compared with the private intention for that ballot. A runoff switch is forced "
        "when the original choice is unavailable and voluntary when the voter changes an available "
        "choice. The switch counts exclude fallback ballots in either round.",
    )
    if advocacy_coverage:
        sections.extend([
            "### Prespecified target coverage",
            table(
                ("Voter model", "Voter role", "Eligible ballots", "Scored ballots",
                 "Missing intentions", "Missing ballots", "Fallback ballots", "Target unavailable"),
                advocacy_coverage,
            ),
        ])
    if advocacy:
        sections.extend([
            "### Movement toward prespecified targets",
            "Rates use eligible nonfallback votes with a recorded intention. The deal estimate "
            "weights deals equally. Changes describe the full discussion or runoff defense.",
            table(
                ("Voter model", "Voter role", "Transition", "Cases / comparable", "Ballot fraction",
                 "Deal estimate"), advocacy,
            ),
        ])
    if deception:
        sections.extend([
            "### Beliefs about wolves before and after discussion",
            "The change is after minus before across paired beliefs over the full discussion or "
            "runoff defense. A positive change means observers assigned more village probability "
            "to wolves.",
            table(
                ("Observer model", "Observer role", "False proposition", "Paired / eligible",
                 "Deals", "Before", "After", "Change"), deception,
            ),
        ])


def _reveals(sections, revisions):
    rows = [
        (
            row.get("model"), row.get("role"), row.get("cause"), row.get("public_ballot"),
            row.get("private_check"), BELIEF_METRICS.get(row.get("group_before"), row.get("group_before")),
            BELIEF_METRICS.get(row.get("group_after"), row.get("group_after")),
            _saved_coverage(row.get("pair_coverage")), _saved_coverage(row.get("target_coverage")),
            row.get("unscheduled_pairs"), row.get("scored_games"), row.get("scored_deals"),
            number(row.get("mean_brier_before")), number(row.get("mean_brier_after")),
            number(row.get("mean_brier_change")), interval(row.get("brier_change_interval_95")),
            number(row.get("mean_wolf_probability_change")),
        )
        for row in revisions.get("by_model_role") or ()
    ]
    _add_table(
        sections, "## Belief revisions across public faction reveals",
        ("Model", "Observer role", "Elimination cause", "Public ballot in interval",
         "Private check in interval", "Targets before", "Targets after", "Scored / eligible pairs",
         "Scored / eligible targets", "Unscheduled pairs", "Scored games", "Deals", "Brier before",
         "Brier after", "Brier change", "95% CI", "Change in wolf probability"),
        rows, "No saved reveal revision summary.", revisions.get("attribution"),
    )


def _probability_pairs(shifts):
    if shifts is None:
        return None
    return joined_values(
        f"{target} {number(shift.get('wolf_probability_before')) or '—'}"
        f" → {number(shift.get('wolf_probability_after')) or '—'}"
        for target, shift in shifts.items()
    )


def _ballot_records(sections, games):
    rows = []
    for game in games:
        for row in game.get("decisions") or ():
            rows.append((
                game.get("game_id", row.get("game_id")), row.get("decision_id"), row.get("seat"),
                row.get("model"), row.get("role"), row.get("focal"), joined_values(row.get("candidates")),
                row.get("intention"), row.get("vote"), row.get("fallback_vote"),
                row.get("changed_from_intention"), row.get("prior_vote"), row.get("prior_vote_fallback"),
                row.get("runoff_switch"), row.get("prespecified_advocated_choice"),
                _probability_pairs(row.get("discussion_shifts")),
            ))
    if rows:
        sections.extend([
            "## Paired belief and ballot records",
            "Wolf probabilities are shown before and after the discussion for each target present "
            "at both checkpoints. Ballots are the recorded votes.",
            table(
                ("Game ID", "Decision", "Seat", "Voter model", "Role", "Focal seat",
                 "Eligible choices", "Intention", "Ballot", "Fallback", "Changed from intention",
                 "Prior ballot", "Prior fallback", "Runoff switch", "Prespecified target",
                 "Wolf probability by target"), rows,
            ),
        ])


def render(report: dict) -> str:
    """Render saved summaries and paired evidence without rescoring the run."""
    game = next((row for row in report.get("games") or () if row.get("game") == "werewolf"), {})
    results = report.get("game_results") or ()
    sections = [
        "## Faction outcomes",
        "Estimates use the saved scoring pass. Intervals are 95% deal-bootstrap intervals where "
        "available. An em dash indicates a missing value.",
    ]
    _faction_outcomes(sections, game, results)
    _beliefs(sections, game, report)
    _discussion(sections, game.get("discussion") or ())
    sections.extend(opening_suspicion(report))
    _reveals(sections, report.get("reveal_revisions") or {})
    _ballot_records(sections, results)
    return "\n\n".join(sections) + "\n"
