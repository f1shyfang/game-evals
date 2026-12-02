"""Freeze a held-out repeat decision from a saved Avalon development run."""

import argparse
import json
import sqlite3
from pathlib import Path

from ..runner import get_snapshot
from ..store import decoded, open_store
from .schedule import choose_held_out_repeats


def main():
    parser = argparse.ArgumentParser(prog="python -m game_evals.replay")
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--development-run", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if not args.db.is_file():
            raise ValueError(f"Run database does not exist at {args.db}")
        with open_store(args.db) as db:
            snapshot = get_snapshot(db, args.development_run)
            rows = [
                decoded(row, "view", "scoring_key", "response")
                for row in db.execute(
                    "SELECT * FROM requests WHERE run_id = ? ORDER BY id", (args.development_run,)
                )
            ]
        if any(row["status"] not in ("completed", "missing") for row in rows):
            raise ValueError("Finish the development run before selecting held-out repeats")
        responses = {
            (row["game"], row["seat"], row["checkpoint"], row["model"], row["repeat"]): row["response"]
            for row in rows if row["condition"] == "with_dialogue"
        }
        selection = choose_held_out_repeats(
            snapshot, rows, responses, development_run_id=args.development_run,
        )
        with args.output.open("x") as output:
            json.dump(selection, output, indent=2)
            output.write("\n")
        print(f"Saved {selection['repeats']} held-out repeats to {args.output}")
    except (KeyError, OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
