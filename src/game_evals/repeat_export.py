"""Export the held-out repeat choice from a saved Avalon development report."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .replay.reader import CONDITIONS
from .replay.schedule import validate_development_snapshot, validate_repeat_selection
from .replay_runner import BUDGET_SCORER_VERSION, SCORER_VERSION
from .store import encode

REPEAT_SELECTION_SCORER_VERSIONS = {
    "avalon-replay-scorer-v1", "avalon-replay-scorer-v3", "avalon-replay-scorer-v5",
    SCORER_VERSION, BUDGET_SCORER_VERSION,
}


def export_repeat_selection(db, report_id, path):
    """Publish the saved decision atomically, preserving any existing choice."""
    if type(report_id) is not int or report_id <= 0:
        raise ValueError("Report ID must be a positive integer")
    row = db.execute(
        """SELECT reports.run_id, reports.scorer_version, reports.report, runs.snapshot
           FROM reports JOIN runs ON runs.id = reports.run_id WHERE reports.id = ?""",
        (report_id,),
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown report {report_id}")

    report = json.loads(row["report"])
    snapshot = json.loads(row["snapshot"])
    selection = report.get("held_out_repeat_selection")
    if (
        row["scorer_version"] not in REPEAT_SELECTION_SCORER_VERSIONS
        or snapshot.get("mode") != "replay"
        or report.get("split") != "development"
        or report.get("provider") != "openai"
        or not isinstance(selection, dict)
    ):
        raise ValueError(f"Report {report_id} has no eligible saved development repeat selection")
    validate_development_snapshot(snapshot)
    repeats = validate_repeat_selection(
        selection, snapshot["dataset"], snapshot["requested_models"],
        max_output_tokens=snapshot.get("max_output_tokens"),
    )
    if (
        selection["development_run_id"] != row["run_id"]
        or selection["eligible_development_predictions"] * len(CONDITIONS) != snapshot["request_count"]
    ):
        raise ValueError(f"Report {report_id} repeat selection does not match its development run")

    path = Path(path)
    if not _same_selection(path, selection):
        _write_selection(path, selection)
    return {"report_id": report_id, "run_id": row["run_id"], "path": str(path), "repeats": repeats}


def _write_selection(path, selection):
    content = json.dumps(selection, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
    )
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content + "\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        # Publishing with a hard link succeeds only while the destination is absent.
        os.link(temporary_path, path)
    except FileExistsError:
        if not _same_selection(path, selection):
            raise ValueError(f"A conflicting repeat selection already exists at {path}") from None
    finally:
        temporary_path.unlink()


def _same_selection(path, selection):
    if path.is_symlink() or not path.is_file():
        return False
    try:
        return encode(json.loads(path.read_text(encoding="utf-8"))) == encode(selection)
    except ValueError:
        return False
