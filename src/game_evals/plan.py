"""Preview the same resolved schedule that run would persist."""

from .experiment import create_run
from .runner import get_snapshot
from .store import open_store


def plan_experiment(path):
    with open_store(":memory:") as db:
        run_id = create_run(db, path)
        snapshot = get_snapshot(db, run_id)
        if snapshot["mode"] == "replay":
            from .plan_replay import replay_workload as workload
        else:
            from .plan_live import live_workload as workload
        settings = (
            "experiment", "mode", "game", "format", "split", "status", "provider",
            "active_models", "requested_models", "reasoning_effort", "repeats",
            "dataset_revision", "rules_version", "prompt_version", "max_output_tokens",
            "checkpoint_rule", "checkpoints", "discussion_rounds", "word_limit",
            "service", "pricing",
        )
        return {
            "settings": {key: snapshot[key] for key in settings if key in snapshot},
            "workload": workload(db, run_id, snapshot),
        }
