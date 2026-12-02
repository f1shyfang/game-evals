"""Freeze a held-out repeat decision from a saved Avalon development run."""

import argparse
import json
import sqlite3
from pathlib import Path

from ..runner import get_snapshot
from ..replay_runner import replay_report
from ..store import open_store
from .schedule import validate_development_snapshot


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
            validate_development_snapshot(snapshot)
            _, report = replay_report(
                db, args.development_run, snapshot, {"bootstrap_samples": 1, "bootstrap_seed": 0},
            )
            selection = report.get("held_out_repeat_selection")
            if selection is None:
                raise ValueError("A finished development run with verified settings is required")
        with args.output.open("x") as output:
            json.dump(selection, output, indent=2)
            output.write("\n")
        print(f"Saved {selection['repeats']} held-out repeats to {args.output}")
    except (KeyError, OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
