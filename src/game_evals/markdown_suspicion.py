"""Render saved matched comparisons of opening-discussion beliefs."""

from .markdown_common import interval, number, table


def opening_suspicion(report, heading="##"):
    comparisons = report.get("matched_opening_suspicion")
    if comparisons is None:
        return []
    title = f"{heading} Matched changes in suspicion across the opening discussion"
    if not comparisons:
        return [title, "No eligible focal-adversary comparisons in this scoring pass."]
    headers = ["Focal role", "Observer role"]
    knowledge = any("knowledge_group" in row for row in comparisons)
    if knowledge:
        headers.append("Observer knowledge")
    headers.extend((
        "Left candidate", "Right candidate", "Scheduled left", "Scheduled right", "Scored left",
        "Scored right", "Matched opportunities", "Scored observer pairs", "Deals", "Difference in probability change",
        "95% interval",
    ))
    rows = []
    for row in comparisons:
        cells = [row["focal_role"], row["observer_role"]]
        if knowledge:
            cells.append(row.get("knowledge_group"))
        rows.append((
            *cells, row["left"], row["right"], row["left_scheduled"], row["right_scheduled"],
            row["left_eligible"], row["right_eligible"], row["matched_scheduled_cases"],
            row["cases"], row["clusters"],
            number(row["estimate"]), interval(row["interval_95"]),
        ))
    return [
        title,
        "Each observer assigns a probability to the focal player being an adversary. "
        "The estimate subtracts the right candidate’s change in that probability from the "
        "left candidate’s change, using the same observer seat and matched setup. "
        "Positive values mean suspicion rose more, or fell less, with the left candidate. "
        "Each deal receives equal weight. The comparison covers the whole opening discussion.",
        table(headers, rows),
    ]
