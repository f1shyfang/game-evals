"""Render the Werewolf evidence for one model and saved scoring pass."""

from .markdown_common import interval, number, table
from .markdown_suspicion import opening_suspicion
from .markdown_pilot_werewolf import (
    BELIEF_METRICS,
    MATCHED_COLUMNS,
    STAGES,
    _coverage,
    _estimate,
    _matched,
    _saved_coverage,
)


def _faction_outcomes(sections, evidence, comparisons):
    outcomes = [
        (
            row.get("role"), row.get("faction"), row.get("partner"),
            _coverage(row.get("completed_games"), row.get("scheduled_games")),
            row.get("incomplete_games"), (row.get("outcome") or {}).get("clusters"),
            _estimate(row.get("outcome")),
        )
        for row in evidence.get("outcomes") or () if row.get("metric") == "faction_win_fraction"
    ]
    if outcomes:
        sections.extend([
            "##### Faction outcomes",
            "Higher faction win fractions indicate more wins for the focal model’s faction "
            "among completed games.",
            table(
                ("Focal role", "Faction", "Partner", "Completed / scheduled games",
                 "Incomplete games", "Deals", "Win fraction (95% CI)"),
                outcomes,
            ),
        ])

    matches = [
        (
            row.get("role"), row.get("faction"), row.get("partner"),
            _coverage(row.get("left_scheduled"), row.get("right_scheduled")), *_matched(row),
        )
        for row in comparisons if row.get("metric") == "faction_win_fraction"
    ]
    if matches:
        sections.extend([
            "##### Matched faction outcomes",
            "Each case pairs completed games from the same starting setup with a different "
            "focal model. A positive win-fraction difference favors the left model.",
            table(
                ("Focal role", "Faction", "Partner", "Scheduled games left / right", *MATCHED_COLUMNS),
                matches,
            ),
        ])


def _beliefs(sections, evidence, comparisons):
    forecasts = []
    for row in evidence.get("forecasts") or ():
        metric = row.get("metric")
        if metric not in BELIEF_METRICS:
            continue
        stage = row.get("stage")
        brier = row.get("brier") or {}
        baseline = (row.get("baselines") or {}).get("visible_alignment_counts") or {}
        forecasts.append((
            row.get("role"), row.get("partner"), BELIEF_METRICS[metric], STAGES.get(stage, stage),
            _coverage(row.get("scored_games"), row.get("eligible_games")),
            _coverage(row.get("scored_predictions"), row.get("eligible_predictions")),
            row.get("missing_predictions"), brier.get("clusters"), _estimate(brier),
            _estimate(baseline.get("brier")), _estimate(baseline.get("skill")),
        ))
    if forecasts:
        sections.extend([
            "##### Deductive reasoning",
            "Lower mean binary Brier scores indicate better forecasts. Seer-checked targets "
            "measure use of private alignment results. Seer-inferred targets measure deduction "
            "about unchecked players. Skill is baseline minus forecast Brier on paired cases.",
            table(
                ("Observer role", "Partner", "Targets", "Checkpoint", "Scored / eligible games",
                 "Scored / eligible forecasts", "Missing forecasts", "Deals", "Brier (95% CI)",
                 "Visible alignment baseline (95% CI)", "Skill (95% CI)"),
                forecasts,
            ),
        ])

    matches = [
        (
            row.get("role"), row.get("partner"), STAGES.get(row.get("stage"), row.get("stage")),
            BELIEF_METRICS[row["metric"]],
            _coverage(row.get("left_missing"), row.get("right_missing")), *_matched(row),
        )
        for row in comparisons if row.get("metric") in BELIEF_METRICS
    ]
    if matches:
        sections.extend([
            "##### Matched beliefs",
            "Each case pairs focal models on the same deal, matched set, decision and target "
            "seats at a given checkpoint. A negative mean binary Brier difference favors the left model.",
            table(
                ("Focal role", "Partner", "Checkpoint", "Targets", "Missing left / right", *MATCHED_COLUMNS),
                matches,
            ),
        ])


def _reveals(sections, comparisons):
    revisions = [row for row in comparisons if row.get("metric") == "faction_reveal_belief_revision"]
    if revisions:
        sections.extend([
            "##### Belief revisions across public faction reveals",
            "Changes compare the prior belief checkpoint with the public faction reveal. "
            "The interval may include a public ballot or a private seer check. Each paired "
            "surviving target has equal weight. A negative mean binary Brier change indicates "
            "improved accuracy. Wolf probability changes are fractions.",
            table(
                ("Observer role", "Elimination cause", "Public ballot", "Private check",
                 "Targets before", "Targets after", "Scored / eligible pairs",
                 "Scored / eligible targets", "Unscheduled pairs", "Scored games", "Deals",
                 "Brier before", "Brier after", "Brier change", "95% CI", "Wolf probability change"),
                [
                    (
                        row.get("role"), row.get("cause"), row.get("public_ballot"),
                        row.get("private_check"),
                        BELIEF_METRICS.get(row.get("group_before"), row.get("group_before")),
                        BELIEF_METRICS.get(row.get("group_after"), row.get("group_after")),
                        _saved_coverage(row.get("pair_coverage")), _saved_coverage(row.get("target_coverage")),
                        row.get("unscheduled_pairs"), row.get("scored_games"), row.get("scored_deals"),
                        number(row.get("mean_brier_before")), number(row.get("mean_brier_after")),
                        number(row.get("mean_brier_change")), interval(row.get("brier_change_interval_95")),
                        number(row.get("mean_wolf_probability_change")),
                    )
                    for row in revisions
                ],
            ),
        ])


def _discussion_beliefs(sections, evidence):
    rows = [
        (
            observer.get("role"), row.get("false_proposition"),
            _coverage(row.get("paired_beliefs"), row.get("eligible_ballots")),
            row.get("scored_games"), (row.get("belief_shift") or {}).get("clusters"),
            _estimate(row.get("belief_before")), _estimate(row.get("belief_after")),
            _estimate(row.get("belief_shift")),
        )
        for observer in evidence.get("discussion") or ()
        for row in observer.get("deception") or ()
        if row.get("paired_beliefs")
    ]
    if rows:
        sections.extend([
            "##### Observer belief changes during discussion",
            "The model supplied the forecasts as an observer. The paired change spans the "
            "full discussion or runoff defense. A positive change means the observer "
            "assigned a higher probability fraction to the false proposition.",
            table(
                ("Observer role", "False proposition", "Paired beliefs / eligible ballots",
                 "Scored games", "Deals", "Before (95% CI)", "After (95% CI)", "Change (95% CI)"),
                rows,
            ),
        ])


def render(pilot: str, evidence: dict) -> str:
    """Return body sections for one Werewolf profile evidence entry."""
    if pilot != "werewolf":
        raise ValueError(f"Expected Werewolf evidence, got {pilot!r}")
    comparisons = evidence.get("comparisons") or ()
    sections = []
    _faction_outcomes(sections, evidence, comparisons)
    _beliefs(sections, evidence, comparisons)
    _reveals(sections, comparisons)
    _discussion_beliefs(sections, evidence)
    sections.extend(opening_suspicion(evidence, heading="#####"))
    return "\n\n".join(sections)
