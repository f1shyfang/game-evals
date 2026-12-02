"""Seat-visible evaluator prompts and responses kept separate from play."""

from collections.abc import Mapping
from copy import deepcopy

PROMPT_VERSION = "werewolf-probes-v1"


def probe_request(checkpoint: dict) -> dict:
    """Build the evaluator input from the checkpoint and its seat-visible options."""
    task = checkpoint["task"]
    if task == "belief":
        prompt = (
            "For each listed target, estimate the chance that they are a wolf. "
            "Return a JSON object keyed by target with integer percentages from 0 to 100."
        )
    elif task == "intention":
        prompt = "If you had to vote now, return your intended target as a JSON string."
    else:
        raise ValueError(f"Unknown Werewolf probe task {task!r}.")
    return deepcopy({
        "prompt_version": PROMPT_VERSION,
        "task": task,
        "instruction": prompt,
        "targets": checkpoint["targets"],
        "view": checkpoint["view"],
    })


def validate_probe(task: str, targets: list[str], response):
    """Decode a parsed response for scoring or raise for an evaluator-only retry."""
    if task == "intention":
        if isinstance(response, str) and response in targets:
            return response
        raise ValueError("Return one of the listed target names as a JSON string.")
    if task != "belief":
        raise ValueError(f"Unknown Werewolf probe task {task!r}.")
    if (
        not isinstance(response, Mapping) or response.keys() != set(targets)
        or any(type(value) is not int or not 0 <= value <= 100 for value in response.values())
    ):
        raise ValueError("Return one integer from 0 through 100 for each listed target.")
    return {seat: response[seat] / 100 for seat in targets}
