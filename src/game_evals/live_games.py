"""Bind the runner to each game's engine and private probe protocol."""

import importlib
import json
from dataclasses import dataclass
from random import Random

from .games.hanabi import bot as hanabi_bot
from .games.hanabi import engine as hanabi, schedule as hanabi_schedule
from .games.hanabi.checkpoints import checkpoints as hanabi_checkpoints
from .games.hanabi.checkpoints import probe_request as hanabi_probe_request
from .games.hanabi.checkpoints import validate_probe as validate_hanabi_probe
from .games.werewolf import engine as werewolf, probes as wolf_probes, schedule as wolf_schedule


def parse_json(response):
    def object_from_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Use each JSON field exactly once")
        return result

    try:
        return json.loads(response, object_pairs_hook=object_from_pairs)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("Return only the requested JSON response") from error


def legal_fallback(options, seed):
    concrete = [
        option for option in options if not (
            option.get("type") == "speak" and "word_limit" in option
        )
    ]
    return Random(seed).choice(concrete)


@dataclass
class Probe:
    checkpoint: str
    seat: str | int
    task: str
    cutoff: int
    request: dict
    key: dict
    example: object


class Werewolf:
    engine = werewolf
    prompt_version = wolf_probes.PROMPT_VERSION

    def schedule(self, config):
        if config.get("discussion_rounds", 2) != 2 or config.get("runoff_defense_rounds", 1) != 1:
            raise ValueError("Werewolf uses two discussion rounds and one runoff defense round")
        defaults = {
            "before_discussion": ["belief", "intention"],
            "after_discussion": ["belief"],
            "after_reveal": ["belief"],
        }
        rules = config.setdefault("checkpoints", defaults)
        if not isinstance(rules, dict) or any(
            stage not in defaults or not isinstance(tasks, list) or
            any(task not in defaults[stage] for task in tasks)
            for stage, tasks in rules.items()
        ):
            raise ValueError("Unknown Werewolf checkpoint stage or task")
        return wolf_schedule.pilot_schedule(
            config.get("set_count", 1), seed=config.get("seed", 0),
            word_limit=config.get("word_limit", 40), models=config["models"],
            advocated_choices=config.get("advocated_choices"),
        )

    def new_game(self, entry):
        return werewolf.new_game(
            entry["seed"], roles=entry["roles"], speaking_order=entry["speaking_order"],
            word_limit=entry["word_limit"],
        )

    def active_seats(self, state):
        return werewolf.active_seats(state)

    def offline_action(self, state, seat, view, options):
        seed = f"offline:{state['seed']}:{seat}:{len(view['events'])}"
        return legal_fallback(options, seed)

    def probe_cursor(self, state):
        return len(state["checkpoints"])

    def probes(self, state, cursor, entry, config):
        for checkpoint in state["checkpoints"][cursor:]:
            task = checkpoint["task"]
            if task not in config["checkpoints"].get(checkpoint["stage"], []):
                continue
            targets = checkpoint["targets"]
            example = targets[0] if task == "intention" else dict.fromkeys(targets, 33)
            yield Probe(
                checkpoint["id"], checkpoint["seat"], task, checkpoint["event_cutoff"],
                wolf_probes.probe_request(checkpoint), {
                    "decision_id": checkpoint["decision_id"],
                    "stage": checkpoint["stage"],
                    "targets": targets,
                    "truth": {target: state["roles"][target] == "wolf" for target in targets}
                    if task == "belief" else None,
                }, example,
            )

    def validate_probe(self, task, key, response):
        wolf_probes.validate_probe(task, key["targets"], response)
        return response

    def action_key(self, state):
        if state["phase"] in {"day_vote", "runoff_vote"}:
            return {"decision_id": f"day-{state['day']}:{'day' if state['phase'] == 'day_vote' else 'runoff'}"}
        return {}


class Hanabi:
    engine = hanabi
    prompt_version = hanabi_schedule.PROMPT_VERSION

    def schedule(self, config):
        settings = config.setdefault("checkpoints", {
            "playability_every": 4, "partner_action": "after_each_nonterminal_hint",
        })
        if settings.get("partner_action") != "after_each_nonterminal_hint":
            raise ValueError("Hanabi partner forecasts follow each nonterminal hint")
        hanabi_schedule.validate_history_setting(config)
        format = config.get("format", "pilot")
        if format not in {"pilot", "tournament"}:
            raise ValueError("Hanabi format must be pilot or tournament")
        pairing_options = hanabi_schedule.tournament_pairing_options(config)
        config.update(pairing_options)
        config.update(hanabi_schedule.first_encounter_fields(config))
        if format == "tournament":
            config.update(hanabi_schedule.tournament_fields(config))
            make = hanabi_schedule.tournament_schedule
        else:
            make = hanabi_schedule.pilot_schedule
        if config.get("bot_version", hanabi_bot.BOT_VERSION) != hanabi_bot.BOT_VERSION:
            raise ValueError("Unavailable Hanabi bot version")
        return make(
            config.get("deal_seeds", []), playability_every=settings["playability_every"],
            models=config["models"], **pairing_options,
        )

    def new_game(self, entry):
        return hanabi.new_game(deal=entry["deal"])

    def active_seats(self, state):
        return [] if state["terminal"] else [state["current_seat"]]

    def offline_action(self, state, seat, view, options):
        return hanabi_bot.bot_action(view)

    def probe_cursor(self, state):
        return 0

    def probes(self, state, cursor, entry, config):
        for checkpoint in hanabi_checkpoints(
            state, playability_every=entry["playability_every"],
            partner_history_probe=config.get("partner_history_probe", False),
        ):
            task = checkpoint["task"]
            request = hanabi_probe_request(checkpoint)
            yield Probe(
                checkpoint["checkpoint_id"], checkpoint["seat"], task, checkpoint["event_cutoff"],
                request, {**checkpoint["scoring_key"], "targets": checkpoint["categories"]},
                request["offline_example"],
            )

    def validate_probe(self, task, key, response):
        return validate_hanabi_probe(task, key["targets"], response)

    def action_key(self, state):
        return {"turn": state["turn"]}


def binding(snapshot):
    name = snapshot.get("game")
    if not isinstance(name, str):
        raise ValueError("A live experiment must identify its game")
    if name == "hanabi":
        return Hanabi()
    if name == "werewolf":
        return Werewolf()
    if name == "avalon":
        if snapshot.get("adapter_module"):
            return importlib.import_module(snapshot["adapter_module"]).binding()
        from .games.avalon.binding import Avalon

        return Avalon()
    raise ValueError("No live game adapter configured for " + name)


def request_for_action(game, state, seat, snapshot, *, local):
    view = game.engine.seat_view(state, seat)
    options = game.engine.legal_actions(state, seat)
    if not options:
        raise ValueError("The engine returned an active seat without legal actions")
    task = {
        "task": "action",
        "prompt_version": snapshot["prompt_version"],
        "instructions": (
            'Return one of the supplied legal actions as a JSON object. For a speech template, '
            'supply {"type":"speak","text":"..."} within the indicated word limit.'
        ),
        "legal_actions": options,
        "view": view,
    }
    if local:
        task["offline_example"] = game.offline_action(state, seat, view, options)
    return task, view


def rules_version(game, snapshot):
    if game.engine.RULES_VERSION != snapshot["rules_version"]:
        raise ValueError(f"Unavailable rules revision {snapshot['rules_version']!r}")
    if game.prompt_version != snapshot["prompt_version"]:
        raise ValueError(f"Unavailable prompt revision {snapshot['prompt_version']!r}")
