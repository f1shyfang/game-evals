"""Render one model's saved Avalon evidence for the capability profile."""

from .markdown_common import interval, number, table
from .markdown_pilot_avalon import FORECAST_STAGES
from .markdown_suspicion import opening_suspicion


CONDITIONS = {
    "actions_only": "Public actions only",
    "with_dialogue": "With dialogue",
    "clue_omitted": "Earlier clue omitted",
    "clue_present": "Earlier clue present",
}
BASELINES = {"uniform": "Uniform baseline", "quest_constraints": "Quest-constraint baseline"}
REPLAY_COMPARISONS = {
    "dialogue_gain": "Dialogue gain",
    "earlier_evidence_gain": "Context retention (earlier evidence gain)",
    "with_dialogue_brier": "Matched models with dialogue",
}
ORDERINGS = {"left_higher": "Left higher", "right_higher": "Right higher", "unresolved": "Unresolved"}


def _estimate(score):
    return number(score.get("estimate")), interval(score.get("interval_95"))


def _proposal_estimate(score):
    return score.get("n"), score.get("deals"), number(score.get("mean")), interval(score.get("ci95"))


def _left_right(left, right):
    if left is None and right is None:
        return None
    return f"{left if left is not None else '—'} / {right if right is not None else '—'}"


def _section(heading, headers, rows, description=None):
    if rows:
        return [
            f"##### {heading}",
            *([description] if description else []),
            table(headers, rows),
        ]
    return []


def _replay(evidence):
    forecasts, baselines, comparisons = [], [], []
    for row in evidence.get("forecasts", ()):
        condition = CONDITIONS.get(row["condition"], row["condition"])
        forecasts.append((
            row["role"], condition, row.get("unit"), row.get("direction"),
            row.get("eligible_predictions"), row.get("scored_predictions"), row.get("missing_predictions"),
            row.get("eligible_cases"), row.get("scored_cases"),
            row.get("eligible_games"), row.get("scored_games"), *_estimate(row["brier"]),
        ))
        for name, baseline in row.get("baselines", {}).items():
            brier, skill = baseline["brier"], baseline["skill"]
            baselines.append((
                row["role"], condition, BASELINES.get(name, name), brier.get("cases"),
                brier.get("clusters"), *_estimate(brier), skill.get("paired_predictions"),
                skill.get("cases"), skill.get("clusters"), *_estimate(skill),
            ))
    for row in evidence.get("comparisons", ()):
        identity = row["metric"]
        left, right = row.get("left"), row.get("right")
        scheduled = row.get("scheduled_predictions")
        comparisons.append((
            REPLAY_COMPARISONS.get(identity, identity), row["role"], row.get("comparison"),
            CONDITIONS.get(left, left) if identity == "earlier_evidence_gain" else left,
            CONDITIONS.get(right, right) if identity == "earlier_evidence_gain" else right,
            row.get("unit"), row.get("direction"), _left_right(*scheduled) if scheduled else None,
            row.get("paired_predictions"),
            _left_right(row.get("left_predictions_excluded"), row.get("right_predictions_excluded")),
            row.get("cases"), row.get("clusters"), row.get("unpaired_predictions"), *_estimate(row),
            ORDERINGS.get(row.get("ordering"), row.get("ordering")),
        ))
    return [
        *_section("Recorded servant deduction", (
            "Role", "Condition", "Unit", "Better", "Eligible forecasts", "Scored forecasts",
            "Missing forecasts", "Eligible cases", "Scored cases", "Eligible games", "Scored games",
            "Score", "95% interval",
        ), forecasts, "Ordinary servants forecast which other players are spies."),
        *_section("Recorded forecast baselines", (
            "Role", "Condition", "Baseline", "Baseline cases", "Baseline games", "Baseline Brier",
            "Baseline 95% interval", "Paired forecasts", "Paired cases", "Paired games",
            "Brier gain", "Gain 95% interval",
        ), baselines, "Scores use mean binary Brier (lower is better). Higher paired gain favors the "
                     "model. Gain is baseline Brier minus model Brier."),
        *_section("Recorded forecast comparisons", (
            "Metric", "Role", "Contrast", "Left", "Right", "Unit", "Better", "Scheduled forecasts (L / R)",
            "Paired forecasts", "Excluded scored forecasts (L / R)", "Paired cases", "Paired games",
            "Unpaired clue forecasts", "Difference", "95% interval", "Ordering",
        ), comparisons),
    ]


def _live_forecasts(evidence):
    proposals, forecasts, baselines = [], [], []
    for row in evidence.get("proposal_metrics", ()):
        role = row["role"]
        focus = {True: "Focal", False: "Non-focal"}.get(row.get("focal"))
        for stage, values in row.get("checkpoints", {}).items():
            checkpoint = FORECAST_STAGES.get(stage, stage)
            proposals.append((
                role, focus, checkpoint, "Spy-belief Brier", "Lower", values.get("eligible"),
                values.get("missing"), *_proposal_estimate(values["brier"]),
            ))
            for key, label, direction in (
                ("uniform_brier", "Uniform baseline Brier", "Lower"),
                ("quest_brier", "Quest-constraint baseline Brier", "Lower"),
                ("uniform_gain", "Gain over uniform baseline", "Higher"),
                ("quest_gain", "Gain over quest-constraint baseline", "Higher"),
            ):
                if values.get(key) is not None and (role == "servant" or values[key].get("n")):
                    proposals.append((
                        role, focus, checkpoint, label, direction, None, None,
                        *_proposal_estimate(values[key]),
                    ))
        if (gain := row.get("discussion_gain")) is not None:
            proposals.append((
                role, focus, "Paired discussion", "Before minus after Brier", "Higher",
                None, None, *_proposal_estimate(gain),
            ))

    for row in evidence.get("forecasts", ()):
        stage = row.get("stage")
        key = (row["role"], row.get("partner"), FORECAST_STAGES.get(stage, stage), row["metric"])
        forecasts.append((
            *key, row.get("unit"), row.get("direction"), row.get("eligible_predictions"),
            row.get("scored_predictions"), row.get("missing_predictions"), row.get("eligible_games"),
            row.get("scored_games"), row["brier"].get("clusters"), *_estimate(row["brier"]),
        ))
        for name, baseline in row.get("baselines", {}).items():
            brier, skill = baseline["brier"], baseline["skill"]
            baselines.append((
                *key, BASELINES.get(name, name), brier.get("cases"), brier.get("clusters"),
                *_estimate(brier), skill.get("cases"), skill.get("clusters"), *_estimate(skill),
            ))

    return [
        *_section("Live servant deduction and other role forecasts", (
            "Observer role", "Seat", "Checkpoint", "Metric", "Better", "Eligible forecasts",
            "Missing forecasts", "Scored observations", "Deals", "Estimate", "95% interval",
        ), proposals, "Scores use mean binary Brier. Ordinary-servant rows measure deduction. "
                       "Baseline gains subtract the model Brier from the baseline Brier on paired forecasts."),
        *_section("Live forecast scores by role and partner", (
            "Role", "Partner", "Checkpoint", "Metric", "Unit", "Better", "Eligible forecasts",
            "Scored forecasts", "Missing forecasts", "Eligible games", "Scored games", "Deals",
            "Score", "95% interval",
        ), forecasts),
        *_section("Live forecast baselines by role and partner", (
            "Role", "Partner", "Checkpoint", "Metric", "Baseline", "Scored forecasts", "Deals",
            "Baseline Brier", "Baseline 95% interval", "Paired forecasts", "Paired deals",
            "Brier gain", "Gain 95% interval",
        ), baselines, "Scores use mean binary Brier (lower is better). Higher paired gain favors the model. "
                      "Gain is baseline Brier minus model Brier."),
    ]


def _deception(evidence):
    rows = []
    for row in evidence.get("capabilities", {}).get("deception", {}).get("results", ()):
        for key, label, direction in (
            ("before", "Suspicion before discussion", None),
            ("after", "Suspicion after discussion", None),
            ("shift", "Paired suspicion shift", row.get("direction")),
            ("spy_team_approval_rate", "Approval of spy-containing teams", None),
        ):
            if (estimate := row.get(key)) is not None:
                rows.append((
                    row["focal_role"], row["observer_role"], label, direction, row.get("eligible"),
                    row.get("eligible_pairs") if key == "shift" else None,
                    row.get("missing_pairs") if key == "shift" else None, *_proposal_estimate(estimate),
                ))
    return _section("Focal-spy deception", (
        "Focal spy role", "Loyal observer role", "Metric", "Better", "Observer proposals",
        "Eligible pairs", "Missing pairs", "Scored observations", "Deals", "Estimate", "95% interval",
    ), rows, "Suspicion is the probability fraction assigned to the focal spy. The paired shift "
             "is after minus before across the whole discussion. Approval is the fraction of "
             "recorded ballots approving a spy-containing team.")


def _live_outcomes(evidence):
    outcomes, matched_outcomes, matched_forecasts = [], [], []
    for row in evidence.get("outcomes", ()):
        score = row["outcome"]
        outcomes.append((
            row["role"], row["faction"], row.get("partner"), row.get("unit"), row.get("direction"),
            row.get("scheduled_games"), row.get("completed_games"), row.get("incomplete_games"),
            score.get("clusters"), *_estimate(score),
        ))
    for row in evidence.get("comparisons", ()):
        stage = row.get("stage")
        matchup = row.get("left"), row.get("right")
        counts = (
            _left_right(row.get("left_eligible"), row.get("right_eligible")),
            _left_right(row.get("left_excluded"), row.get("right_excluded")),
            row.get("cases"), row.get("clusters"),
        )
        score = (*_estimate(row), ORDERINGS.get(row.get("ordering"), row.get("ordering")))
        if row["metric"] == "faction_win_fraction":
            matched_outcomes.append((
                row["role"], row["faction"], row.get("partner"), *matchup,
                _left_right(row.get("left_scheduled"), row.get("right_scheduled")), *counts, *score,
            ))
        elif all(matchup):
            matched_forecasts.append((
                row.get("role"), row.get("partner"), FORECAST_STAGES.get(stage, stage),
                row["metric"], row.get("unit"), row.get("direction"), *matchup, *counts, *score,
            ))
    return [
        *_section("Live faction outcomes", (
            "Role", "Faction", "Partner", "Unit", "Better", "Scheduled games", "Completed games",
            "Incomplete games", "Deals", "Estimate", "95% interval",
        ), outcomes),
        *_section("Live matched faction outcomes", (
            "Role", "Faction", "Partner", "Left model", "Right model", "Scheduled games (L / R)",
            "Completed games (L / R)", "Excluded completed games (L / R)", "Game pairs", "Deals",
            "Difference", "95% interval", "Ordering",
        ), matched_outcomes, "Differences use left model minus right model. Higher faction win fraction "
                             "is better."),
        *_section("Live matched forecast comparisons", (
            "Role", "Partner", "Checkpoint", "Metric", "Unit", "Better", "Left model", "Right model",
            "Scored forecasts (L / R)", "Excluded scored forecasts (L / R)", "Paired cases", "Deals",
            "Difference", "95% interval", "Ordering",
        ), matched_forecasts, "Differences use left model minus right model."),
    ]


def render(pilot: str, evidence: dict) -> str:
    """Render the body for one model, pilot and saved report."""
    if pilot == "avalon_replay":
        sections = _replay(evidence)
    elif pilot == "avalon":
        sections = [*_live_forecasts(evidence), *_deception(evidence), *_live_outcomes(evidence)]
        sections.extend(opening_suspicion(evidence, heading="#####"))
    else:
        raise ValueError(f"Unknown Avalon profile pilot {pilot!r}")
    return "\n\n".join(sections)
