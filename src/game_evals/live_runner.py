"""Execute live games using durable actions, private requests, and engine replay."""

import json
from time import monotonic

from .experiment import positive_int
from .live_games import binding, legal_fallback, parse_json, request_for_action, rules_version
from .providers import OfflineAdapter, model_request
from .runner import execute_request
from .store import add_request, encode


def freeze_live(snapshot, _directory):
    live = binding(snapshot)
    snapshot.setdefault("rules_version", live.engine.RULES_VERSION)
    snapshot.setdefault("prompt_version", live.prompt_version)
    rules_version(live, snapshot)
    default_models = {model: model for model in snapshot["models"]}
    requested = snapshot.setdefault("requested_models", default_models)
    if not isinstance(requested, dict) or requested.keys() != default_models.keys() or any(
        not isinstance(model, str) or not model for model in requested.values()
    ):
        raise ValueError("Requested model IDs must cover the complete live lineup")
    schedule = live.schedule(snapshot)
    if snapshot["repeats"] > 1:
        schedule = [
            {
                **entry, "game_id": f"{entry['game_id']}/repeat-{repeat}",
                "match_id": f"{entry['match_id']}/repeat-{repeat}", "repeat": repeat,
            }
            for entry in schedule
            for repeat in range(1, snapshot["repeats"] + 1)
        ]
    if not schedule:
        raise ValueError("Live schedule is empty")
    ids = {item["game_id"] for item in schedule}
    if len(ids) != len(schedule):
        raise ValueError("Live schedule game IDs must be unique")
    if "max_actions" in snapshot and not positive_int(snapshot["max_actions"]):
        raise ValueError("max_actions must be a positive integer")
    states = [(entry["game_id"], encode(live.new_game(entry))) for entry in schedule]

    def persist(db, run_id):
        db.executemany(
            "INSERT INTO live_games(run_id, game, initial_state) VALUES (?, ?, ?)",
            ((run_id, game, state) for game, state in states),
        )

    return {**snapshot, "schedule": schedule}, persist


def advance(game, state, seat, action):
    offset = len(state.get("random_outcomes", ()))
    after = game.engine.apply_action(state, seat, action)
    return after, after.get("random_outcomes", [])[offset:]


def restore_game(db, run_id, entry, game):
    game_id = entry["game_id"]
    initial = db.execute(
        "SELECT initial_state FROM live_games WHERE run_id=? AND game=?", (run_id, game_id)
    ).fetchone()
    state = json.loads(initial["initial_state"])
    log = db.execute(
        """SELECT a.*, r.seat, r.scoring_key FROM live_actions a JOIN requests r
           ON a.request_id=r.id WHERE a.run_id=? AND a.game=? ORDER BY a.position""",
        (run_id, game_id),
    ).fetchall()
    for event in log:
        seat = next(seat for seat in game.active_seats(state) if str(seat) == event["seat"])
        state, outcomes = advance(game, state, seat, json.loads(event["action"]))
        if outcomes != json.loads(event["random_outcome"])["engine"]:
            raise ValueError(f"Live random outcome diverged when replaying {game_id}")
    return state, log


def status_for_position(state, game, snapshot, position):
    if not game.active_seats(state):
        return "completed"
    limit = snapshot.get("max_actions")
    if limit is not None and position >= limit:
        return "limit"
    return "pending"


def save_probes(db, run_id, state, entry, game, snapshot, cursor):
    with db:
        for probe in game.probes(state, cursor, entry, snapshot):
            model = lineup_for(entry, probe.seat)
            request = model_request(
                snapshot["requested_models"].get(model, model),
                {**probe.request, "offline_example": probe.example},
                reasoning_effort=snapshot["reasoning_effort"], provider=snapshot["provider"],
            )
            add_request(
                db, run_id, game=entry["game_id"], seat=probe.seat,
                checkpoint=probe.checkpoint, task=probe.task, condition="probe", model=model,
                repeat=entry.get("repeat", 1), view={
                    **probe.request["view"], "event_cutoff": probe.cutoff,
                },
                request=request, scoring_key=probe.key,
            )


def lineup_for(entry, seat):
    return entry["lineup"][seat]


def action_request(db, run_id, state, entry, game, snapshot, position, seat):
    model = lineup_for(entry, seat)
    bot = model == entry.get("bot_version")
    task, view = request_for_action(
        game, state, seat, snapshot, local=bot or snapshot["provider"] == "offline",
    )
    request = model_request(
        snapshot["requested_models"].get(model, model),
        task, reasoning_effort=snapshot["reasoning_effort"],
        provider="offline" if bot else snapshot["provider"],
    )
    with db:
        return add_request(
            db, run_id, game=entry["game_id"], seat=seat, checkpoint=f"action-{position}",
            task="action", condition="live", model=model, repeat=entry.get("repeat", 1),
            view={**view, "event_cutoff": len(view["events"])}, request=request,
            scoring_key=game.action_key(state),
        )


def set_status(db, run_id, game_id, status):
    with db:
        db.execute(
            "UPDATE live_games SET status=? WHERE run_id=? AND game=?", (status, run_id, game_id)
        )


def play_game(db, run_id, entry, game, snapshot, adapter, budget):
    game_id = entry["game_id"]
    state, log = restore_game(db, run_id, entry, game)
    position = len(log)
    # Catch a process exit after committing an action and before scheduling its probes.
    save_probes(db, run_id, state, entry, game, snapshot, 0)
    processed = 0
    while (status := status_for_position(state, game, snapshot, position)) == "pending":
        seat = game.active_seats(state)[0]
        row = action_request(db, run_id, state, entry, game, snapshot, position, seat)
        next_state = None

        def validate(response):
            nonlocal next_state
            action = parse_json(response)
            next_state = advance(game, state, seat, action)
            return action

        result = row["status"]
        if result == "pending":
            bot = row["model"] == entry.get("bot_version")
            result = execute_request(
                db, row, snapshot, OfflineAdapter() if bot else adapter, validate, action=True,
                no_charge=bot,
            )
        if result == "paused":
            status = result
            break

        fallback = result == "fallback"
        if fallback:
            # Shared seed within a matched deal where the same decision is reached.
            seed = f"{entry.get('seed', 0)}:{entry['deal_id']}:{seat}:{position}"
            options = game.engine.legal_actions(state, seat)
            action = legal_fallback(options, seed)
            next_state = advance(game, state, seat, action)
        else:
            seed = None
            saved = db.execute("SELECT response FROM requests WHERE id=?", (row["id"],)).fetchone()
            action = json.loads(saved["response"])
            if next_state is None:
                next_state = advance(game, state, seat, action)
        following, random_outcomes = next_state
        with db:
            db.execute(
                """INSERT INTO live_actions(run_id, game, position, request_id, action, author,
                   random_outcome) VALUES(?, ?, ?, ?, ?, ?, ?)""",
                (run_id, game_id, position, row["id"], encode(action),
                 "engine" if fallback else "seat",
                 encode({"fallback_seed": seed, "engine": random_outcomes})),
            )
        cursor = game.probe_cursor(state)
        state = following
        position += 1
        save_probes(db, run_id, state, entry, game, snapshot, cursor)
        processed += 1
        if budget is not None and processed >= budget:
            status = status_for_position(state, game, snapshot, position)
            break
    set_status(db, run_id, game_id, status)
    return processed, status


def run_probes(db, run_id, entry, game, snapshot, adapter, budget):
    processed = 0
    rows = db.execute(
        """SELECT * FROM requests WHERE run_id=? AND game=? AND condition='probe'
           AND status='pending' ORDER BY id""",
        (run_id, entry["game_id"]),
    ).fetchall()
    for row in rows:
        if budget is not None and processed >= budget:
            break
        key = json.loads(row["scoring_key"])
        # A versioned reference bot has no forecasting policy. Its eligible rows
        # remain in the coverage denominator without a network request.
        if row["model"] == entry.get("bot_version"):
            with db:
                db.execute("UPDATE requests SET status='missing' WHERE id=?", (row["id"],))
        else:
            execute_request(
                db, row, snapshot, adapter,
                lambda response: game.validate_probe(row["task"], key, parse_json(response)),
            )
        processed += 1
    return processed


def run_live(db, run_id, snapshot, adapter, stop_after):
    game = binding(snapshot)
    rules_version(game, snapshot)
    processed = 0
    for entry in snapshot["schedule"]:
        game_id = entry["game_id"]
        status = db.execute(
            "SELECT status FROM live_games WHERE run_id=? AND game=?", (run_id, game_id),
        ).fetchone()["status"]
        started = monotonic()
        evaluation_started = None
        before = processed
        try:
            if status not in {"completed", "limit"}:
                count, status = play_game(
                    db, run_id, entry, game, snapshot, adapter,
                    None if stop_after is None else stop_after - processed,
                )
                processed += count
            if stop_after is not None and processed >= stop_after:
                break
            evaluation_started = monotonic()
            processed += run_probes(
                db, run_id, entry, game, snapshot, adapter,
                None if stop_after is None else stop_after - processed,
            )
            if stop_after is not None and processed >= stop_after:
                break
        finally:
            if before != processed or status not in {"completed", "limit"}:
                finished = monotonic()
                evaluator_seconds = finished - evaluation_started if evaluation_started else 0.0
                with db:
                    db.execute(
                        """INSERT INTO live_sessions(run_id, game, wall_seconds, evaluator_seconds)
                           VALUES (?, ?, ?, ?)""",
                        (run_id, game_id, finished - started, evaluator_seconds),
                    )
    states = db.execute(
        "SELECT status, COUNT(*) FROM live_games WHERE run_id=? GROUP BY status", (run_id,),
    ).fetchall()
    counts = {state: count for state, count in states}
    queued = db.execute(
        "SELECT COUNT(*) FROM requests WHERE run_id=? AND status='pending'", (run_id,),
    ).fetchone()[0]
    status = "completed"
    if counts.get("paused"):
        status = "paused"
    elif counts.get("pending") or queued:
        status = "interrupted"
    elif counts.get("limit"):
        status = "incomplete"
    return {"status": status, "processed": processed, "games": counts, "queued_requests": queued}


def live_report(db, run_id, snapshot, settings):
    from .live_reporting import build_live_report
    return build_live_report(db, run_id, snapshot, settings)
