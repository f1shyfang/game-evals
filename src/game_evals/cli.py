"""Command-line entry point for experiment execution, inspection, and scoring."""

import argparse
import json
import os
import sqlite3
import sys

from .experiment import create_run
from .runner import execute_run, inspect_run, run_lock, save_report, score_run
from .store import open_store


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parser():
    command = argparse.ArgumentParser(prog="game-evals")
    command.add_argument(
        "--db", default=os.environ.get("GAME_EVALS_DB", ".game-evals.sqlite3"),
        help="SQLite path (default: .game-evals.sqlite3 or GAME_EVALS_DB)",
    )
    sub = command.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan", help="Preview the resolved experiment schedule offline")
    plan.add_argument("experiment")
    start = sub.add_parser("run", help="Freeze a TOML experiment and execute it")
    start.add_argument("experiment")
    resume = sub.add_parser("resume", help="Continue a run using its frozen experiment")
    resume.add_argument("run_id")
    for execute in (start, resume):
        execute.add_argument(
            "--stop-after", type=positive, metavar="N",
            help="Stop after N logical requests finish during this invocation",
        )
    inspect = sub.add_parser("inspect", help="Show saved requests and reports as JSON")
    inspect.add_argument("run_id")
    inspect.add_argument("--game")
    inspect.add_argument("--seat")
    inspect.add_argument("--checkpoint")
    score = sub.add_parser("score", help="Append an offline scoring report")
    score.add_argument("run_id")
    tournament = sub.add_parser(
        "score-hanabi-tournament", help="Append a combined report to a saved Hanabi tournament",
    )
    tournament.add_argument("pilot_run_id")
    tournament.add_argument("tournament_run_id")
    for scorer in (score, tournament):
        scorer.add_argument("--bootstrap-samples", type=positive, default=2000)
        scorer.add_argument("--bootstrap-seed", type=int, default=0)
    profile = sub.add_parser("profile", help="Combine saved pilot scoring reports by model and game")
    profile.add_argument("report_ids", type=positive, nargs="+", metavar="REPORT_ID")
    profile.add_argument("--format", choices=("json", "markdown"), default="json", help="Output format (default: json)")
    export = sub.add_parser("export-report", help="Print a saved scoring report as Markdown")
    export.add_argument("report_id", type=positive)
    selection = sub.add_parser(
        "export-repeat-selection", help="Save a development report’s held-out repeat decision",
    )
    selection.add_argument("report_id", type=positive)
    selection.add_argument("path", help="Destination JSON file used by the held-out experiment")
    return command


def emit(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "plan":
            from .plan import plan_experiment
            emit(plan_experiment(args.experiment))
            return 0
        with open_store(args.db) as db:
            if args.command == "export-report":
                from .markdown_report import render_score_report
                sys.stdout.write(render_score_report(db, args.report_id))
                return 0
            if args.command == "profile":
                from .profile import build_profile
                profile = build_profile(db, args.report_ids)
                if args.format == "markdown":
                    from .markdown_profile import render_profile
                    sys.stdout.write(render_profile(profile))
                else:
                    emit(profile)
                return 0
            if args.command == "export-repeat-selection":
                from .repeat_export import export_repeat_selection
                emit(export_repeat_selection(db, args.report_id, args.path))
                return 0
            if args.command == "inspect":
                emit(inspect_run(
                    db, args.run_id, game=args.game, seat=args.seat, checkpoint=args.checkpoint
                ))
                return 0
            if args.command == "score":
                with run_lock(args.db, args.run_id):
                    emit(score_run(db, args.run_id, {
                        "bootstrap_samples": args.bootstrap_samples,
                        "bootstrap_seed": args.bootstrap_seed,
                    }))
                return 0
            if args.command == "score-hanabi-tournament":
                from .hanabi_reuse import score_hanabi_tournament
                settings = {
                    "bootstrap_samples": args.bootstrap_samples, "bootstrap_seed": args.bootstrap_seed,
                }
                with run_lock(args.db, args.tournament_run_id):
                    result = score_hanabi_tournament(db, args.pilot_run_id, args.tournament_run_id, settings)
                    saved = save_report(
                        db, args.tournament_run_id, result["scorer_version"], settings, result["report"],
                    )
                emit({**saved, "pilot_run_id": args.pilot_run_id, "tournament_run_id": args.tournament_run_id})
                return 0
            run_id = create_run(db, args.experiment) if args.command == "run" else args.run_id
            print(f"Run {run_id}", file=sys.stderr, flush=True)
            with run_lock(args.db, run_id):
                result = execute_run(db, run_id, stop_after=args.stop_after)
                emit({"run_id": run_id, **result})
            return 2 if result["status"] == "paused" else 0
    except KeyboardInterrupt:
        print("Interrupted. Resume by run ID.", file=sys.stderr)
        return 130
    except (ImportError, OSError, sqlite3.Error, ValueError) as error:
        print(f"game-evals: {error}", file=sys.stderr)
        return 1
