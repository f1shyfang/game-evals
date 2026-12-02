"""Summarize the frozen design of a live run."""

from collections import Counter


_DESIGN_FIELDS = (
    "deal_id", "match_id", "rotation_id", "starting_seat",
    "candidate", "focal_seat", "focal_role", "faction", "model_pair",
    "composition", "scheduled_fields",
)


def live_workload(db, run_id, snapshot: dict) -> dict:
    """Describe the schedule. The DB and run ID are unused for live plans."""
    lineups = []
    games_by_repeat = Counter()
    seat_assignments = {}
    for entry in snapshot["schedule"]:
        repeat = entry.get("repeat", 1)
        lineup = entry["lineup"]
        if isinstance(lineup, dict):
            lineup = dict(lineup)
            seats = lineup.items()
        else:
            lineup = list(lineup)
            seats = enumerate(lineup)
        for seat, model in seats:
            seat_assignments.setdefault(str(seat), Counter())[model] += 1
        games_by_repeat[str(repeat)] += 1
        lineups.append({
            "game_id": entry["game_id"],
            **{field: entry[field] for field in _DESIGN_FIELDS if field in entry},
            "repeat": repeat,
            "lineup": lineup,
        })

    return {
        "scheduled_games": len(lineups),
        "repeats": snapshot["repeats"],
        "games_by_repeat": dict(games_by_repeat),
        "seat_assignments": {seat: dict(models) for seat, models in seat_assignments.items()},
        "lineups": lineups,
        "requests": {
            "count_kind": "dynamic",
            "action_requests": None,
            "probe_requests": None,
            "max_actions_per_game": snapshot.get("max_actions"),
        },
    }
