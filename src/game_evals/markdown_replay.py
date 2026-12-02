"""Render saved Avalon replay scores as Markdown."""

from .markdown_common import interval, number, table


CONDITIONS = {
    "actions_only": "Actions only",
    "with_dialogue": "With dialogue",
    "clue_omitted": "Clue omitted",
    "clue_present": "Clue present",
}
BASELINES = {"uniform": "Uniform", "quest_constraints": "Quest constraints"}
ORDERING = {"left_higher": "Left higher", "right_higher": "Right higher",
            "unresolved": "Unresolved"}


def _paired(metric):
    return (
        number(metric.get("estimate")), interval(metric.get("interval_95")),
        metric.get("paired_predictions"), metric.get("cases"), metric.get("clusters"),
    )


def _section(title, headers, rows, *, intro=None):
    parts = [f"### {title}"]
    if intro:
        parts.append(intro)
    parts.append(table(headers, rows) if rows else "No saved results.")
    return "\n\n".join(parts)


def _budget_sections(budget):
    if not budget:
        return []
    condition = budget.get("condition")
    if condition == "legacy_uncapped":
        return ["### Output-token budget\n\nThis replay used an uncapped output-token budget."]
    if condition != "per_attempt_output_token_cap":
        return []

    cap = budget.get("max_output_tokens")
    description = (
        f"The saved output-token cap was {cap} per attempt." if cap is not None
        else "The saved per-attempt output-token cap is unavailable."
    )
    sections = [f"### Output-token budget\n\n{description}"]
    coverage_rows = []
    for model, conditions in (budget.get("coverage_by_model") or {}).items():
        for condition, coverage in conditions.items():
            counts = coverage.get("unscored_reason_counts")
            reasons = None
            if counts is not None:
                reasons = ", ".join(
                    f"{reason.replace('_', ' ')} ({count})" for reason, count in sorted(counts.items())
                ) or "None"
            coverage_rows.append((
                model, CONDITIONS.get(condition, condition),
                coverage.get("scheduled_predictions"), coverage.get("saved_predictions"),
                coverage.get("scored_predictions"), coverage.get("unscored_predictions"), reasons,
            ))
    if coverage_rows:
        sections.append(_section(
            "Scheduled coverage under the cap",
            ("Model", "Condition", "Scheduled", "Saved", "Scored", "Unscored", "Unscored reasons"),
            coverage_rows,
        ))
    matched_rows = []
    for condition, matched in (budget.get("matched_cases") or {}).items():
        for model, brier in (matched.get("brier_by_model") or {}).items():
            brier = brier or {}
            matched_rows.append((
                model, CONDITIONS.get(condition, condition), number(brier.get("estimate")),
                interval(brier.get("interval_95")), matched.get("matched_predictions"), matched.get("matched_cases"),
                matched.get("matched_games"),
            ))
    if matched_rows:
        sections.append(_section(
            "Brier scores on predictions shared by all models",
            ("Model", "Condition", "Brier", "95% interval", "Matched predictions", "Matched cases",
             "Matched games"),
            matched_rows,
        ))
    return sections


def render(report: dict) -> str:
    """Render the replay body from a saved report payload."""
    split = {"development": "Development split", "held_out": "Held-out split"}.get(
        report.get("split"), "Split unavailable",
    )
    scores, baselines, usage, dialogue, clues = [], [], [], [], []
    for model, results in (report.get("models") or {}).items():
        results = results or {}
        dialogue.append((model, *_paired(results.get("dialogue_gain") or {})))
        if results.get("earlier_evidence_gain") is not None:
            clues.append((model, *_paired(results["earlier_evidence_gain"])))
        for condition, label in CONDITIONS.items():
            if condition not in results:
                continue
            result = results[condition] or {}
            score = result.get("brier") or {}
            scores.append((
                model, label, number(score.get("estimate")), interval(score.get("interval_95")),
                result.get("scored_predictions"), result.get("eligible_predictions"),
                result.get("missing_predictions"), score.get("cases"), score.get("clusters"),
            ))
            for baseline, metrics in (result.get("baselines") or {}).items():
                metrics = metrics or {}
                brier = metrics.get("brier") or {}
                baselines.append((
                    model, label, BASELINES.get(baseline, baseline), number(brier.get("estimate")),
                    interval(brier.get("interval_95")), *_paired(metrics.get("skill") or {}),
                ))
            recorded = result.get("usage") or {}
            usage.append((
                model, label, recorded.get("requests"), recorded.get("attempts"),
                recorded.get("retried_requests"), recorded.get("cost_usd_attempts_reported"),
                recorded.get("requests_with_complete_cost"), number(recorded.get("cost_usd"), 6),
                number(recorded.get("cost_usd_per_scored_prediction"), 6),
            ))

    paired_counts = ("Paired predictions", "Paired cases", "Paired games")
    paired_headers = ("Model", "Brier gain", "95% interval", *paired_counts)
    sections = [
        f"## {split}",
        _section(
            "Scores and coverage",
            ("Model", "Condition", "Brier", "95% interval", "Scored predictions",
             "Eligible predictions", "Missing predictions", "Scored cases", "Scored games"),
            scores,
            intro="Lower mean binary Brier scores are better. Intervals use whole-game bootstrap "
                  "resampling. An em dash means the value is unavailable.",
        ),
        _section(
            "Baselines",
            ("Model", "Condition", "Baseline", "Baseline Brier", "Brier 95% interval", "Brier gain",
             "Gain 95% interval", *paired_counts),
            baselines,
            intro="Gain is the baseline Brier score minus the model Brier score on paired predictions.",
        ),
        _section(
            "Paired dialogue gain", paired_headers, dialogue,
            intro="Gain is the actions-only Brier score minus the with-dialogue Brier score "
                  "on paired predictions. Positive gain favors forecasts with dialogue.",
        ),
    ]
    if clues:
        sections.append(_section(
            "Paired earlier evidence gain", paired_headers, clues,
            intro="Gain is the clue-omitted Brier score minus the clue-present Brier score "
                  "on paired predictions.",
        ))
    comparisons = report.get("with_dialogue_differences") or []
    if comparisons:
        sections.append(_section(
            "Paired model comparisons with dialogue",
            ("Left model", "Right model", "Brier difference (left minus right)", "95% interval",
             *paired_counts, "Ordering"),
            [
                (pair.get("left"), pair.get("right"), *_paired(pair), ORDERING.get(pair.get("ordering")))
                for pair in comparisons
            ],
        ))
    sections.append(_section(
        "Retries and cost",
        ("Model", "Condition", "Requests", "Attempts", "Retried requests", "Attempts with recorded cost",
         "Requests with complete cost", "Recorded cost (USD)", "Cost per scored prediction (USD)"),
        usage,
        intro="Recorded cost includes retries and failed predictions and may be partial. "
              "Cost per scored prediction requires complete cost coverage and at least one scored prediction.",
    ))
    sections.extend(_budget_sections(report.get("budget")))
    return "\n\n".join(sections) + "\n"
