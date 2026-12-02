"""Bind native Avalon to the live runner and its private evaluation requests."""

from random import Random

from ...experiment import positive_int
from ...live_games import Probe, legal_fallback
from . import engine
from .probes import AFTER, BEFORE, BELIEFS, INTENTION, _probabilities, probe_requests
from .schedule import pilot_schedule, tournament_fields, tournament_schedule

PROMPT_VERSION = "avalon-seat-and-probes-v1"


def _native_deals(seeds, roles):
    size = len(roles)
    seats = list(range(size))
    for index, seed in enumerate(seeds):
        offset = index % size
        # Rotate one shuffled deal across all seats in each block. Shuffle the
        # speaking order independently while balancing each block's first speakers.
        if offset == 0:
            block = Random(f"{engine.RULES_VERSION}:setup:{seed}")
            base_roles = block.sample(roles, size)
            opening_speakers = block.sample(seats, size)
        deal_roles = base_roles[offset:] + base_roles[:offset]
        first = opening_speakers[offset]
        order = Random(f"{engine.RULES_VERSION}:speakers:{seed}").sample(
            [seat for seat in seats if seat != first], size - 1,
        )
        yield {
            "deal_id": f"avalon-{size}-{seed}",
            "roles": deal_roles,
            "spy_seats": [
                seat for seat, role in enumerate(deal_roles) if role in engine.SPY_ROLES
            ],
            "speaking_order": [first, *order],
            "rules_version": engine.RULES_VERSION,
        }


class Avalon:
    engine = engine
    prompt_version = PROMPT_VERSION

    def schedule(self, config):
        format_name = config.setdefault(
            "format", "tournament" if config.get("experiment") == "live_avalon_tournament" else "pilot",
        )
        if format_name not in ("pilot", "tournament"):
            raise ValueError("Avalon format must be pilot or tournament")
        rounds = config.setdefault("discussion_rounds", 2)
        if type(rounds) is not int or rounds != 2:
            raise ValueError("Avalon uses two discussion rounds")
        word_limit = config.setdefault("word_limit", 40)
        if not positive_int(word_limit):
            raise ValueError("Avalon word_limit must be a positive integer")
        for field, expected in (
            ("checkpoints", [BEFORE, AFTER]),
            ("pre_discussion_tasks", [BELIEFS, INTENTION]),
            ("post_discussion_tasks", [BELIEFS]),
        ):
            if config.setdefault(field, expected) != expected:
                raise ValueError(f"Avalon {field} must be {expected!r}")
        seeds = config.get("deal_seeds")
        if not isinstance(seeds, list) or not seeds or any(type(seed) is not int for seed in seeds):
            raise ValueError("Avalon deal_seeds must be a nonempty list of integers")
        if len(set(seeds)) != len(seeds):
            raise ValueError("Avalon deal seeds must be distinct")
        roles = engine.ROLES[6 if format_name == "pilot" else 5]
        deals = list(_native_deals(seeds, roles))
        if format_name == "pilot":
            schedule = pilot_schedule(deals, config["models"])
        else:
            fields = tournament_fields(config)
            config.update(fields)
            schedule = tournament_schedule(deals, config["models"], **fields)
        seed_by_deal = {deal["deal_id"]: seed for deal, seed in zip(deals, seeds, strict=True)}
        return [
            {**entry, "seed": seed_by_deal[entry["deal_id"]], "word_limit": word_limit}
            for entry in schedule
        ]

    def new_game(self, entry):
        return engine.new_game(entry)

    def active_seats(self, state):
        return engine.active_seats(state)

    def offline_action(self, state, seat, view, options):
        return legal_fallback(options, f"avalon:{state['seed']}:{seat}:{len(view['events'])}")

    def probe_cursor(self, state):
        return engine.checkpoint(state)

    def probes(self, state, cursor, entry, config):
        checkpoint = engine.checkpoint(state)
        if checkpoint is None or checkpoint == cursor:
            return
        proposal_id, stage = checkpoint
        seats = range(len(entry["roles"]))
        views = [engine.seat_view(state, seat) for seat in seats]
        for record in probe_requests(entry["game_id"], proposal_id, stage, views, len(state["events"])):
            seat, task = record["seat"], record["task"]
            request = {
                "task": task,
                "prompt_version": self.prompt_version,
                "instructions": record["prompt"],
                "view": record["seat_view"],
            }
            key = {"proposal_id": proposal_id, "stage": stage}
            if task == BELIEFS:
                targets = [target for target in seats if target != seat]
                total = 100 if record["seat_view"]["faction"] == "spy" else 200
                key.update(targets=targets, total=total)
                request.update(targets=targets, total=total)
                share, remainder = divmod(total, len(targets))
                example = {str(target): share + (i < remainder) for i, target in enumerate(targets)}
            else:
                example = True
            yield Probe(
                f"{proposal_id}/{stage}", seat, task, record["event_cutoff"], request, key, example,
            )

    def validate_probe(self, task, key, response):
        if task == INTENTION:
            if type(response) is not bool:
                raise ValueError("Return a JSON boolean indicating whether you would approve")
        elif task == BELIEFS:
            targets, total = key["targets"], key["total"]
            if _probabilities(response, targets, total) is None:
                raise ValueError(
                    f"Return one integer probability from 0 through 100 for each of seats {targets}, "
                    f"with a total of {total}"
                )
        else:
            raise ValueError(f"Unknown Avalon probe task {task!r}")
        return response

    def action_key(self, state):
        if state["phase"] == "team_vote":
            return {"proposal_id": state["proposals"][-1]["proposal_id"]}
        return {}

    def score(self, db, run_id, snapshot, settings):
        from .report import score

        return score(db, run_id, snapshot, settings)
