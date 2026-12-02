"""Private probe requests and proposal-level scoring from recorded checkpoints."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from ...replay.forecast import quest_probabilities
from ...scoring.metrics import brier

BEFORE = "before_discussion"
AFTER = "after_discussion"
BELIEFS = "spy_beliefs"
INTENTION = "vote_intention"


def probe_requests(
    game_id: str,
    proposal_id: str,
    checkpoint: str,
    seat_views: Sequence[Mapping[str, Any]],
    event_cutoff: int,
) -> list[dict[str, Any]]:
    """Freeze views supplied by the engine at the proposal's public cutoff.

    Pass the result only to the private evaluator and its request store.
    The seat views must already be redacted by the engine.
    """
    if checkpoint not in (BEFORE, AFTER):
        raise ValueError(f"Unsupported proposal checkpoint {checkpoint!r}")
    if type(event_cutoff) is not int or event_cutoff < 0:
        raise ValueError("Expected a nonnegative public event cutoff")
    if len(seat_views) not in (5, 6):
        raise ValueError("Expected five or six seat views")
    tasks = (BELIEFS, INTENTION) if checkpoint == BEFORE else (BELIEFS,)
    requests = []
    for seat, view in enumerate(seat_views):
        for task in tasks:
            requests.append({
                "game_id": game_id,
                "proposal_id": proposal_id,
                "checkpoint": checkpoint,
                "seat": seat,
                "task": task,
                "event_cutoff": event_cutoff,
                "seat_view": deepcopy(dict(view)),
                "prompt": (
                    "Given this proposal, would you currently vote to approve? "
                    "Return a JSON boolean."
                    if task == INTENTION else
                    "Return a JSON object keyed by each other seat's number. "
                    "Assign each seat an integer spy probability from 0 through 100. "
                    "The probabilities must sum to 200 if you are loyal, or 100 if you are a spy."
                ),
            })
    return requests


def _probabilities(reply: Any, targets: tuple[int, ...], total: int) -> dict[int, float] | None:
    if not isinstance(reply, Mapping) or set(reply) != {str(seat) for seat in targets}:
        return None
    if any(type(value) is not int or not 0 <= value <= 100 for value in reply.values()):
        return None
    if sum(reply.values()) != total:
        return None
    return {seat: reply[str(seat)] / 100 for seat in targets}


def score_proposal(
    game: Mapping[str, Any],
    proposal: Mapping[str, Any],
    replies: Sequence[Mapping[str, Any]],
    *,
    ordinary_loyal_roles: Sequence[str] = ("servant",),
) -> list[dict[str, Any]]:
    """Join validated probe values and public ballot by game, proposal and seat.

    Game inputs contain the schedule fields plus a scorer-only spy_seats list.
    Proposal inputs specify team, earlier public quest events in replay schema, and a complete public
    ballot or null while pending. Reply records carry the probe request's keys
    and the accepted decoded value. Omitted or invalid replies count as missing.
    Calibration observations are scorer-only inputs to the aggregate report.
    """
    game_id, proposal_id = game["game_id"], proposal["proposal_id"]
    saved = {}
    for reply in replies:
        if reply["game_id"] != game_id or reply["proposal_id"] != proposal_id:
            continue
        key = reply["seat"], reply["checkpoint"], reply["task"]
        if key in saved:
            raise ValueError(f"Duplicate final probe response for {key!r}")
        saved[key] = reply["value"]
    spies = set(game["spy_seats"])
    seats = set(range(len(game["roles"])))
    ballot = proposal.get("ballot")
    fallback_voters = set(proposal.get("fallback_voters", ()))
    if len(spies) != 2 or not spies <= seats:
        raise ValueError("Scoring key must contain two valid spy seats")
    if ballot is not None and (
        set(ballot) != {str(seat) for seat in seats}
        or any(type(vote) is not bool for vote in ballot.values())
    ):
        raise ValueError("Expected a complete public ballot or null")
    if not fallback_voters <= seats or (fallback_voters and ballot is None):
        raise ValueError("Fallback voter flags require a complete public ballot")
    rows = []
    for seat, (role, model) in enumerate(zip(game["roles"], game["lineup"], strict=True)):
        targets = tuple(sorted(seats - {seat}))
        truth = {target: int(target in spies) for target in targets}
        intention = saved.get((seat, BEFORE, INTENTION))
        if type(intention) is not bool:
            intention = None
        vote = ballot[str(seat)] if ballot is not None else None
        fallback = seat in fallback_voters
        comparable = intention is not None and vote is not None and not fallback
        beliefs = {
            checkpoint: _probabilities(
                saved.get((seat, checkpoint, BELIEFS)), targets, 100 if seat in spies else 200
            )
            for checkpoint in (BEFORE, AFTER)
        }
        ordinary = seat not in spies and role in ordinary_loyal_roles
        if ordinary:
            uniform = brier(dict.fromkeys(targets, 2 / len(targets)), truth)
            constrained = brier(quest_probabilities(targets, proposal["earlier_quests"]), truth)
        else:
            uniform = constrained = None
        rows.append({
            "game_id": game_id,
            "deal_id": game["deal_id"],
            "match_id": game["match_id"],
            "proposal_id": proposal_id,
            "seat": seat,
            "model": model,
            "role": role,
            "faction": "spy" if seat in spies else "loyal",
            "focal": seat == game.get("focal_seat"),
            "intention": intention,
            "vote": vote,
            "fallback_vote": fallback,
            "switched": intention != vote if comparable else None,
            "team_contains_spy": bool(spies.intersection(proposal["team"])),
            "ordinary_deduction": ordinary,
            "beliefs": {
                checkpoint: {
                    "brier": brier(probabilities, truth) if probabilities is not None else None,
                    "uniform_brier": uniform if probabilities else None,
                    "quest_brier": constrained if probabilities else None,
                    "scored": probabilities is not None,
                }
                for checkpoint, probabilities in beliefs.items()
            },
            "_calibration_observations": {
                checkpoint: (probabilities, truth)
                for checkpoint, probabilities in beliefs.items() if probabilities is not None
            },
            "spy_suspicion": {
                str(spy): {
                    checkpoint: probabilities[spy] if probabilities is not None else None
                    for checkpoint, probabilities in beliefs.items()
                }
                for spy in sorted(spies)
            } if seat not in spies else {},
        })
    return rows
