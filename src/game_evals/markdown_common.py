"""Formatting shared by saved-score Markdown tables."""

import html
import re


def number(value, digits=3):
    return None if value is None else f"{value:.{digits}f}"


def interval(bounds):
    if not bounds or len(bounds) != 2 or None in bounds:
        return None
    return f"[{number(bounds[0])}, {number(bounds[1])}]"


def joined_values(items, separator=", "):
    if items is None:
        return None
    return separator.join("—" if item is None else str(item) for item in items) or "None"


def literal(value):
    """Escape saved data for a Markdown cell or inline heading text."""
    if value is None:
        return "—"
    value = html.escape(str(value), quote=False)
    # Literal data may contain Markdown delimiters or embedded newlines.
    value = re.sub(r"([\\|`*_\[\]~])", r"\\\1", value)
    return "<br>".join(value.splitlines())


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(literal(cell) for cell in cells) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])
