"""Summarize a frozen replay schedule by request identity."""

from collections import Counter, defaultdict


def replay_workload(db, run_id, snapshot):
    """Count persisted logical requests, with checkpoints and seats scoped to each game."""
    by_game = Counter()
    by_model = Counter()
    by_condition = Counter()
    by_repeat = Counter()
    checkpoint_seats = defaultdict(set)
    rows = db.execute(
        """SELECT game, checkpoint, seat, model, condition, repeat
           FROM requests WHERE run_id=?""",
        (run_id,),
    )
    for game, checkpoint, seat, model, condition, repeat in rows:
        by_game[game] += 1
        by_model[model] += 1
        by_condition[condition] += 1
        by_repeat[repeat] += 1
        checkpoint_seats[game].add((checkpoint, seat))

    games = {
        game: {
            "logical_requests": by_game[game],
            "checkpoints": len({checkpoint for checkpoint, _ in checkpoint_seats[game]}),
            "seats": len({seat for _, seat in checkpoint_seats[game]}),
            "checkpoint_seats": len(checkpoint_seats[game]),
        }
        for game in sorted(by_game)
    }
    return {
        "logical_requests": sum(by_game.values()),
        "checkpoints": sum(game["checkpoints"] for game in games.values()),
        "seats": sum(game["seats"] for game in games.values()),
        "checkpoint_seats": sum(game["checkpoint_seats"] for game in games.values()),
        "by_game": games,
        "by_model": dict(sorted(by_model.items())),
        "by_condition": dict(sorted(by_condition.items())),
        "by_repeat": {str(repeat): count for repeat, count in sorted(by_repeat.items())},
    }
