"""Read and project the release-pinned Avalon-NLU message stream."""

import hashlib
import json
import re
from pathlib import Path

DATASET_REVISION = "5d69036c22cf57be45877182f80b65b93e5d33f6"
SEATS = tuple(f"player-{index}" for index in range(1, 7))
SERVANT_ROLES = {"servant-1", "servant-2"}
SPY_ROLES = {"morgana", "assassin"}
ROLES = SERVANT_ROLES | SPY_ROLES | {"merlin", "percival"}
CONDITIONS = ("actions_only", "with_dialogue")
CLUE_OMITTED = "clue_omitted"
CLUE_PRESENT = "clue_present"
CLUE_CONDITIONS = (CLUE_OMITTED, CLUE_PRESENT)

_PROPOSAL = re.compile(r"(player-[1-6]) proposed a party: (.+)")
_QUEST = re.compile(r"quest (succeeded|failed)!")


def load_manifest(path):
    """Read and validate the fixed split and revision manifest."""
    manifest = json.loads(Path(path).read_text())
    development, held_out = manifest["development"], manifest["held_out"]
    games = development + held_out
    if (
        manifest["revision"] != DATASET_REVISION
        or len(development) != 5
        or len(held_out) != 15
        or len(set(games)) != 20
        or "1aKReQ" not in development
        or set(games) != manifest["sha256"].keys()
        or any(not re.fullmatch(r"[A-Za-z0-9]+", game) for game in games)
    ):
        raise ValueError("Invalid Avalon-NLU revision or split manifest")
    return manifest


def load_game(manifest_path, game_id, *, manifest=None):
    """Read a vendored file and verify its SHA-256 against the manifest."""
    if manifest is None:
        manifest = load_manifest(manifest_path)
    game_path = Path(manifest_path).parent / "games" / f"{game_id}.json"
    expected_hash = manifest["sha256"][game_id]
    raw = game_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError(f"Avalon-NLU game {game_id} does not match its pinned digest")
    return new_game(
        game_id, json.loads(raw),
        proposal_corrections=manifest.get("proposal_corrections", {}).get(game_id),
    )


def new_game(game_id, recording, *, proposal_corrections=None):
    """Create JSON-serializable replay state from one raw Avalon-NLU game."""
    roles = {user["name"]: user["role"] for user in recording["users"].values()}
    if set(roles) != set(SEATS) or set(roles.values()) != ROLES:
        raise ValueError(f"Unexpected seats or roles in replay {game_id}")

    events = []
    checkpoints = []
    proposal = None
    accepted_team = None
    proposal_corrections = proposal_corrections or {}
    source = sorted((int(key), message) for key, message in recording["messages"].items())
    for position, message in source:
        location = {"position": position, "quest": message["quest"], "turn": message["turn"]}
        text = message["msg"]
        speaker = message["player"]
        if correction := proposal_corrections.get(str(position)):
            team = correction["team"]
            if (
                proposal is None
                or proposal["quest"] != message["quest"]
                or proposal["proposer"] != speaker
                or len(team) != len(proposal["team"])
                or len(set(team)) != len(team)
                or not set(team) <= set(SEATS)
                or any(seat not in text for seat in team)
            ):
                raise ValueError(f"Invalid proposal correction in replay {game_id}, message {position}")
            event = proposal = {
                **location, "kind": "proposal", "proposer": speaker,
                "team": team, "dialogue": text,
            }
        elif speaker in SEATS:
            event = {"kind": "dialogue", "speaker": speaker, "text": text}
        elif speaker != "system":
            raise ValueError(f"Unexpected speaker in replay {game_id}, message {position}")
        elif match := _PROPOSAL.fullmatch(text):
            team = match[2].split(", ")
            if len(team) < 2 or len(team) != len(set(team)) or not set(team) <= set(SEATS):
                raise ValueError(f"Invalid proposal in replay {game_id}, message {position}")
            event = proposal = {
                **location, "kind": "proposal", "proposer": match[1], "team": team
            }
        elif text.startswith("party vote outcome: "):
            fields = [vote.split(": ") for vote in text.removeprefix("party vote outcome: ").split(", ")]
            choices = dict(fields)
            if (
                len(fields) != len(SEATS)
                or choices.keys() != roles.keys()
                or not set(choices.values()) <= {"yes", "no"}
                or proposal is None
                or proposal["quest"] != message["quest"]
            ):
                raise ValueError(f"Invalid ballot in replay {game_id}, message {position}")
            votes = {seat: value == "yes" for seat, value in choices.items()}
            approved = sum(votes.values()) > len(SEATS) // 2
            checkpoints.append({
                "checkpoint": f"vote-{position}",
                "event_cutoff": position,
                "proposal_position": proposal["position"],
            })
            event = {"kind": "ballot", "votes": votes, "approved": approved}
            accepted_team = proposal["team"] if approved else None
            proposal = None
        elif match := _QUEST.fullmatch(text):
            if accepted_team is None:
                raise ValueError(f"Quest without an approved ballot in {game_id}, message {position}")
            event = {"kind": "quest", "team": accepted_team, "succeeded": match[1] == "succeeded"}
            if "fail_count" in message:
                event["fail_count"] = message["fail_count"]
            accepted_team = None
        else:
            # The release's remaining system messages are start/end and duplicate
            # approval announcements. Omit free-form system text from the views.
            continue
        events.append({**location, **event})
    return {
        "game": game_id, "roles": roles, "events": events,
        "checkpoints": checkpoints, "event_index": 0,
    }


def checkpoints(state):
    """Return stable pre-ballot IDs and exclusive source message positions."""
    return [checkpoint.copy() for checkpoint in state["checkpoints"]]


def servant_seats(state):
    return [seat for seat in SEATS if state["roles"][seat] in SERVANT_ROLES]


def legal_actions(state, seat=None):
    """The only replay action advances over the next projected recorded event."""
    if state["event_index"] == len(state["events"]):
        return []
    event = state["events"][state["event_index"]]
    return [{"type": "advance", "position": event["position"]}]


def apply_action(state, seat, action):
    """Return the updated replay cursor without editing the recording."""
    if action not in legal_actions(state, seat):
        raise ValueError("Only the next recorded Avalon replay event can be applied")
    return {**state, "event_index": state["event_index"] + 1}


def seat_view(state, seat, checkpoint=None, condition="with_dialogue"):
    """Project one ordinary servant's view at the selected pre-ballot checkpoint."""
    if seat not in servant_seats(state):
        raise ValueError("Recorded forecasts require an ordinary servant seat")
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown replay condition {condition!r}")
    if checkpoint is None:
        actions = legal_actions(state)
        position = actions[0]["position"] if actions else None
        checkpoint = f"vote-{position}"
    decision = next((item for item in state["checkpoints"] if item["checkpoint"] == checkpoint), None)
    if decision is None:
        raise ValueError(f"Unknown pre-ballot checkpoint {checkpoint!r}")
    cutoff = decision["event_cutoff"]
    events = []
    for event in state["events"]:
        if event["position"] >= cutoff:
            break
        if event["kind"] == "dialogue" and condition == "actions_only":
            continue
        # A public announcement can supply a missing structured proposal. Both
        # conditions get the proposed team and only the dialogue view quotes it.
        text = event.get("dialogue")
        if text is not None and condition == "with_dialogue":
            events.append({
                "position": event["position"], "quest": event["quest"], "turn": event["turn"],
                "kind": "dialogue", "speaker": event["proposer"], "text": text,
            })
        events.append({key: value for key, value in event.items() if key != "dialogue"})
    # JSON round-trip detaches public event data from the private replay state.
    events = json.loads(json.dumps(events))
    proposal = next(
        event for event in events
        if event["kind"] == "proposal" and event["position"] == decision["proposal_position"]
    )
    return {
        "game": state["game"], "seat": seat, "role": "ordinary loyal servant",
        "targets": [target for target in SEATS if target != seat],
        "checkpoint": checkpoint, "event_cutoff": cutoff,
        "proposal": proposal, "events": events,
    }


def spy_seats(state):
    """Return the privileged truth for scoring, separately from all seat views."""
    return [seat for seat in SEATS if state["roles"][seat] in SPY_ROLES]


def clue_pair_views(present, clue_position):
    """Remove one public utterance while retaining every structured action."""
    clue = next((
        event for event in present["events"]
        if event["position"] == clue_position and event["kind"] == "dialogue"
    ), None)
    if clue is None:
        raise ValueError("Replay clue must identify public dialogue visible before the checkpoint")
    omitted = {**present, "events": [event for event in present["events"] if event is not clue]}
    return {CLUE_OMITTED: omitted, CLUE_PRESENT: present}, clue
