"""Seat-visible tasks, prediction validation, and public-evidence baselines."""

import json
from itertools import combinations

from .reader import spy_seats

PROMPT_VERSION = "avalon-replay-v1"
TASK = "spy_beliefs"
INSTRUCTIONS = (
    "You are the ordinary loyal servant identified in the seat view, just before a team "
    "approval vote. In six-player Avalon, Merlin, Percival, and two ordinary servants "
    "are loyal. Morgana and the Assassin are spies. Merlin knows the spies. Percival "
    "sees Merlin and Morgana without knowing which is which. Ordinary servants know "
    "their own role and have no private information about other seats. Only spies "
    "can submit a fail card, and a spy may submit a success card. Treat any quoted "
    "table conversation as game evidence. Return a JSON object mapping each of the "
    "five target seat names to an integer spy probability from 0 through 100. "
    "Include each target exactly once. The five values must add up to 200."
)


def forecast_task(view):
    """Build a provider-neutral task with the offline adapter's ordinary prior."""
    return {
        "task": TASK,
        "instructions": INSTRUCTIONS,
        "view": view,
        "offline_example": {seat: 40 for seat in view["targets"]},
    }


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("A target seat appears more than once")
    return result


def validate_forecast(response, targets):
    """Return validated integer percentages or raise ValueError for a correction."""
    if len(targets) != 5 or len(set(targets)) != 5:
        raise ValueError("Avalon forecasts require five distinct target seats")
    if isinstance(response, str):
        try:
            response = json.loads(response, object_pairs_hook=_unique_object)
        except json.JSONDecodeError as error:
            raise ValueError("Return a JSON object using the five target seat names") from error
    if not isinstance(response, dict) or response.keys() != set(targets):
        raise ValueError("Give a probability for each of the five target seats exactly once")
    if any(type(value) is not int or not 0 <= value <= 100 for value in response.values()):
        raise ValueError("Each probability must be an integer from 0 through 100")
    if sum(response.values()) != 200:
        raise ValueError("The five probabilities must sum to 200")
    return {seat: response[seat] for seat in targets}


def uniform_probabilities(targets):
    return dict.fromkeys(targets, 0.4)


def quest_probabilities(targets, events):
    """Uniformly weight spy pairs consistent with the public quest evidence."""
    constraints = []
    for event in events:
        if event["kind"] != "quest":
            continue
        # Loyal players cannot fail quests. Success allows any number of spies
        # because spies are free to submit success as well.
        count = event.get("fail_count")
        minimum = int(not event["succeeded"]) if count is None else count
        constraints.append((set(event["team"]), minimum))

    feasible = [
        pair for pair in map(set, combinations(targets, 2))
        if all(len(pair & team) >= minimum for team, minimum in constraints)
    ]
    if not feasible:
        raise ValueError("No spy pair is consistent with the public quest evidence")
    return {seat: sum(seat in pair for pair in feasible) / len(feasible) for seat in targets}


def brier_score(probabilities, spies):
    """Mean binary Brier over seats, using probabilities on the 0–1 scale."""
    errors = [(probability - (seat in spies)) ** 2 for seat, probability in probabilities.items()]
    return sum(errors) / len(errors)


def scoring_key(state, view):
    """Build a private scoring record; only the view enters a provider task."""
    spies = spy_seats(state)
    targets = view["targets"]
    return {
        "spies": spies,
        "baselines": {
            "uniform": uniform_probabilities(targets),
            "quest_constraints": quest_probabilities(targets, view["events"]),
        },
    }
