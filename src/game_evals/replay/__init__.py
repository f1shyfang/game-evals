"""Avalon-NLU replay engine and runner integration.

Use resolve_experiment(path) to obtain the resolved snapshot and request rows.
Use validate_forecast(response, row["view"]["targets"]) to validate adapter
output. Send corrective feedback once on ValueError and persist a second invalid
response as missing. Send only row["payload"] to the model request builder.
"""

from .forecast import TASK, validate_forecast
from .reader import apply_action, checkpoints, legal_actions, new_game, seat_view
from .schedule import choose_held_out_repeats, resolve_experiment, resolve_schedule

__all__ = [
    "TASK",
    "apply_action",
    "checkpoints",
    "choose_held_out_repeats",
    "legal_actions",
    "new_game",
    "resolve_experiment",
    "resolve_schedule",
    "seat_view",
    "validate_forecast",
]
