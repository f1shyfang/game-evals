"""Read a specific scoring pass and classify its source evidence."""

from .store import decoded


def load_score_report(db, report_id):
    stored = db.execute(
        """SELECT reports.*, runs.snapshot FROM reports
           JOIN runs ON runs.id=reports.run_id WHERE reports.id=?""", (report_id,),
    ).fetchone()
    if stored is None:
        raise ValueError(f"Unknown scoring report ID {report_id}")
    row = decoded(stored, "report", "settings", "snapshot")
    snapshot = row["snapshot"]
    # The original Avalon fixture stored its configuration under "replay".
    if snapshot.get("mode") == "replay" and row["scorer_version"] == "avalon-replay-scorer-v1":
        legacy_replay = snapshot.get("replay")
        if legacy_replay is not None:
            row["snapshot"] = {
                "experiment": "avalon_replay", **legacy_replay, **snapshot,
            }
    return row


def evidence_metadata(snapshot, report):
    metadata, conflicts = {}, {}
    for key in ("provider", "split", "status"):
        frozen, scored = snapshot.get(key), report.get(key)
        if frozen is not None and scored is not None and frozen != scored:
            conflicts[key] = {"snapshot": frozen, "report": scored}
            metadata[key] = None
        else:
            metadata[key] = frozen if frozen is not None else scored

    if "offline" in (snapshot.get("provider"), report.get("provider")) or (
        snapshot.get("mode") == "replay" and snapshot.get("fixture")
    ):
        kind = "offline"
    elif any(
        record.get(key) == "development"
        for record in (snapshot, report) for key in ("split", "status")
    ):
        kind = "development"
    elif not conflicts and metadata["provider"] == "openai" and (
        snapshot.get("mode") != "replay" or metadata["split"] == "held_out"
    ):
        kind = "candidate"
    else:
        kind = "unknown"
    return metadata, conflicts, kind
