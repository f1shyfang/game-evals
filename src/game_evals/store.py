"""Durable run records. Each dispatch is preceded by a committed attempt."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    snapshot TEXT NOT NULL,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS replay_games (
    run_id TEXT NOT NULL REFERENCES runs(id),
    game TEXT NOT NULL,
    events TEXT NOT NULL,
    PRIMARY KEY(run_id, game)
);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    game TEXT NOT NULL,
    seat TEXT NOT NULL,
    checkpoint TEXT NOT NULL,
    task TEXT NOT NULL,
    condition TEXT NOT NULL,
    model TEXT NOT NULL,
    repeat INTEGER NOT NULL,
    view TEXT NOT NULL,
    request TEXT NOT NULL,
    scoring_key TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    response TEXT,
    UNIQUE(run_id, game, seat, checkpoint, task, condition, model, repeat)
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY,
    request_id INTEGER NOT NULL REFERENCES requests(id),
    number INTEGER NOT NULL,
    request TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'dispatching',
    result TEXT,
    started TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished TEXT,
    UNIQUE(request_id, number)
);
CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id),
    scorer_version TEXT NOT NULL,
    settings TEXT NOT NULL,
    report TEXT NOT NULL,
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS live_games (
    run_id TEXT NOT NULL REFERENCES runs(id),
    game TEXT NOT NULL,
    initial_state TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    PRIMARY KEY(run_id, game)
);
CREATE TABLE IF NOT EXISTS live_sessions (
    run_id TEXT NOT NULL,
    game TEXT NOT NULL,
    wall_seconds REAL NOT NULL,
    evaluator_seconds REAL NOT NULL,
    FOREIGN KEY(run_id, game) REFERENCES live_games(run_id, game)
);
CREATE TABLE IF NOT EXISTS live_actions (
    run_id TEXT NOT NULL,
    game TEXT NOT NULL,
    position INTEGER NOT NULL,
    request_id INTEGER NOT NULL UNIQUE REFERENCES requests(id),
    action TEXT NOT NULL,
    author TEXT NOT NULL,
    random_outcome TEXT,
    PRIMARY KEY(run_id, game, position),
    FOREIGN KEY(run_id, game) REFERENCES live_games(run_id, game)
);
"""


@contextmanager
def open_store(path):
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA journal_mode = WAL")
        db.executescript(SCHEMA)
        yield db
    finally:
        db.close()


def add_request(db, run_id, *, game, seat, checkpoint, task, condition, model,
                repeat, view, request, scoring_key=None):
    identity = (run_id, game, str(seat), checkpoint, task, condition, model, repeat)
    db.execute(
        """INSERT INTO requests(run_id, game, seat, checkpoint, task, condition,
           model, repeat, view, request, scoring_key) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(run_id, game, seat, checkpoint, task, condition, model, repeat)
           DO NOTHING""",
        (*identity, encode(view), encode(request), encode(scoring_key)),
    )
    return db.execute(
        """SELECT * FROM requests WHERE run_id=? AND game=? AND seat=?
           AND checkpoint=? AND task=? AND condition=? AND model=? AND repeat=?""",
        identity,
    ).fetchone()


def recover_attempts(db, run_id):
    with db:
        db.execute(
            """UPDATE attempts SET status='unknown', finished=CURRENT_TIMESTAMP
               WHERE status='dispatching' AND request_id IN
               (SELECT id FROM requests WHERE run_id=?)""",
            (run_id,),
        )


def start_attempt(db, request_id, request):
    with db:
        return db.execute(
            """INSERT INTO attempts(request_id, number, request)
               SELECT ?, COALESCE(MAX(number), 0) + 1, ? FROM attempts
               WHERE request_id=?""",
            (request_id, encode(request), request_id),
        ).lastrowid


def finish_attempt(db, attempt_id, status, result, request_status=None, response=None):
    with db:
        db.execute(
            "UPDATE attempts SET status=?, result=?, finished=CURRENT_TIMESTAMP WHERE id=?",
            (status, encode(result), attempt_id),
        )
        if request_status is not None:
            db.execute(
                """UPDATE requests SET status=?, response=?
                   WHERE id=(SELECT request_id FROM attempts WHERE id=?)""",
                (request_status, encode(response), attempt_id),
            )


def decoded(row, *fields):
    result = dict(row)
    for field in fields:
        if result[field] is not None:
            result[field] = json.loads(result[field])
    return result
