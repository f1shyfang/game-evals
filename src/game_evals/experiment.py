"""Validate and freeze the checked-in experiment and its resolved work."""

import math
import tomllib
import uuid
from pathlib import Path

from .store import encode

def positive_int(value):
    return type(value) is int and value > 0


def nonnegative_number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def validate_max_output_tokens(config):
    if "max_output_tokens" not in config:
        return
    if config.get("mode", "replay") != "replay":
        raise ValueError("max_output_tokens requires replay mode")
    if not positive_int(config["max_output_tokens"]):
        raise ValueError("max_output_tokens must be a positive integer")


def load_experiment(path):
    with Path(path).open("rb") as file:
        snapshot = tomllib.load(file)
    name = snapshot.get("experiment")
    if name == "avalon_replay":
        snapshot.setdefault("mode", "replay")
    if name == "werewolf":
        snapshot.setdefault("mode", "live")
        snapshot.setdefault("game", "werewolf")
        snapshot.setdefault("provider", "offline")
    if name in {"live_avalon", "live_avalon_tournament"}:
        snapshot.setdefault("mode", "live")
        snapshot.setdefault("game", "avalon")
        snapshot.setdefault("provider", "offline")
    snapshot.setdefault("schema_version", 1)
    if type(snapshot["schema_version"]) is not int or snapshot["schema_version"] != 1:
        raise ValueError("Experiment schema_version must be 1")
    if snapshot.get("mode") not in {"replay", "live"}:
        raise ValueError("Experiment mode must be replay or live")
    validate_max_output_tokens(snapshot)
    if "partner_history_probe" in snapshot and (
        snapshot["mode"] != "live" or snapshot.get("game") != "hanabi"
    ):
        raise ValueError("partner_history_probe requires a live Hanabi experiment")
    if "pairing_scope" in snapshot and (
        snapshot["mode"] != "live" or snapshot.get("game") != "hanabi"
    ):
        raise ValueError("pairing_scope requires a Hanabi tournament")
    models = snapshot.get("models", [])
    if not isinstance(models, list) or not models or any(
        not isinstance(model, str) or not model for model in models
    ) or len(models) != len(set(models)):
        raise ValueError("Expected distinct, nonempty model identifiers")
    snapshot.setdefault("reasoning_effort", "medium")
    if snapshot["reasoning_effort"] != "medium":
        raise ValueError("This benchmark uses medium reasoning effort")
    if snapshot.get("provider") not in {"offline", "openai"}:
        raise ValueError("Experiment provider must be offline or openai")
    snapshot.setdefault("repeats", 1)
    if not positive_int(snapshot["repeats"]):
        raise ValueError("Experiment repeats must be a positive integer")
    service = {"retries": 2, "backoff_seconds": 0.5, "timeout_seconds": 120}
    overrides = snapshot.get("service", {})
    if not isinstance(overrides, dict) or overrides.keys() - service.keys():
        raise ValueError("Unknown or invalid service settings")
    service.update(overrides)
    if type(service["retries"]) is not int or not 0 <= service["retries"] <= 10:
        raise ValueError("Expected between 0 and 10 service retries")
    if not nonnegative_number(service["backoff_seconds"]) or not (
        nonnegative_number(service["timeout_seconds"]) and service["timeout_seconds"] > 0
    ):
        raise ValueError("Invalid service timeout or backoff")
    snapshot["service"] = service
    pricing = snapshot.get("pricing")
    if snapshot["provider"] == "openai" and (
        not isinstance(pricing, dict) or not pricing.get("basis")
    ):
        raise ValueError("OpenAI experiments must freeze a pricing basis")
    if snapshot["provider"] == "openai":
        for model in models:
            rates = pricing.get("models", {}).get(model, {})
            for field in ("input_per_million", "output_per_million"):
                if not nonnegative_number(rates.get(field)):
                    raise ValueError(f"Missing or invalid pricing {field} for {model}")
            if not nonnegative_number(rates.get("cached_input_per_million", 0)):
                raise ValueError(f"Invalid cached input pricing for {model}")
    return snapshot


def create_run(db, path):
    snapshot = load_experiment(path)
    if snapshot["mode"] == "replay":
        from .replay_runner import freeze_replay as freeze
    else:
        from .live_runner import freeze_live as freeze
    resolved, persist = freeze(snapshot, Path(path).resolve().parent)
    run_id = str(uuid.uuid4())
    with db:
        db.execute("INSERT INTO runs(id, snapshot) VALUES(?, ?)", (run_id, encode(resolved)))
        persist(db, run_id)
    return run_id
