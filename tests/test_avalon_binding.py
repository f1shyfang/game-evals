import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from game_evals.experiment import load_experiment
from game_evals.games.avalon.probes import AFTER, BEFORE, BELIEFS, INTENTION
from game_evals.games.avalon.schedule import MODELS
from game_evals.live_games import binding, parse_json, rules_version

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


@pytest.mark.parametrize(("suffix", "size", "total"), [("", 6, 108), ("_tournament", 5, 180)])
def test_native_profiles_freeze_balanced_matched_deals(suffix, size, total):
    snapshot = load_experiment(EXPERIMENTS / f"live_avalon{suffix}.toml")
    game = binding(snapshot)
    rules_version(game, snapshot)
    schedule = game.schedule(snapshot)
    assert len(schedule) == total
    assert schedule == game.schedule(snapshot)
    assert schedule == json.loads(json.dumps(schedule))
    deals = {entry["deal_id"]: entry for entry in schedule}
    role_positions = defaultdict(set)
    for entry in deals.values():
        assert len(entry["roles"]) == size
        assert len(entry["spy_seats"]) == 2
        assert entry["roles"].count("servant") == size - 4
        for seat, role in enumerate(entry["roles"]):
            role_positions[role].add(seat)
    seats = set(range(size))
    assert all(positions == seats for positions in role_positions.values())
    assert {entry["speaking_order"][0] for entry in deals.values()} == seats
    for entry in schedule:
        baseline = deals[entry["deal_id"]]
        for field in ("roles", "spy_seats", "speaking_order", "seed", "word_limit", "rules_version"):
            assert entry[field] == baseline[field]


def test_tournament_freezes_reference_assignments_across_new_entrants_and_current_fields():
    snapshot = load_experiment(EXPERIMENTS / "live_avalon_tournament.toml")
    baseline = binding(snapshot).schedule(snapshot)
    baseline_by_id = {entry["game_id"]: entry for entry in baseline}

    def freeze(entrant):
        config = {**snapshot, "models": [*MODELS, entrant], "current_field": [MODELS[-1], entrant]}
        schedule = binding(config).schedule(config)
        assert config["fixed_field"] == list(MODELS)
        assert config["current_field"] == [MODELS[-1], entrant]
        for entry in schedule:
            if "fixed_reference" in entry["scheduled_fields"]:
                assert set(entry["opposition"]) <= set(MODELS)
            if "current" in entry["scheduled_fields"]:
                assert set(entry["opposition"]) <= set(config["current_field"])

        assert {entry["game_id"] for entry in schedule} >= baseline_by_id.keys()
        for entry in schedule:
            if entry["game_id"] in baseline_by_id:
                assert entry["lineup"] == baseline_by_id[entry["game_id"]]["lineup"]
        return [
            (entry["deal_id"], entry["faction"], entry["roles"], entry["speaking_order"],
             ["entrant" if model == entrant else model for model in entry["lineup"]])
            for entry in schedule if "fixed_reference" in entry["scheduled_fields"]
            and entrant in entry["model_pair"]
        ]

    first = freeze("first")
    assert first and first == freeze("second")


def test_partial_reference_schedule_keeps_only_available_full_rotation_cells():
    snapshot = load_experiment(EXPERIMENTS / "live_avalon_tournament.toml")
    complete = {**snapshot, "models": [*MODELS, "candidate"]}
    roster = [*MODELS[1:], "candidate"]
    partial = {**snapshot, "models": roster}

    def reference_cells(schedule):
        return {
            (row["deal_id"], row["faction"], tuple(row["lineup"]))
            for row in schedule if "fixed_reference" in row["scheduled_fields"]
            and set(row["lineup"]) <= set(roster) and set(row["model_pair"]) <= set(roster)
        }

    expected = reference_cells(binding(complete).schedule(complete))
    schedule = binding(partial).schedule(partial)
    assert expected and reference_cells(schedule) == expected
    assert partial["fixed_field"] == list(MODELS)
    assert partial["current_field"] == roster
    assert any("current" in row["scheduled_fields"] and "candidate" in row["opposition"] for row in schedule)


@pytest.mark.parametrize("suffix", ["", "_tournament"])
def test_native_probes_use_frozen_seat_views_and_typed_responses(suffix):
    snapshot = load_experiment(EXPERIMENTS / f"live_avalon{suffix}.toml")
    game = binding(snapshot)
    entry = game.schedule(snapshot)[0]
    engine = game.engine
    state = game.new_game(entry)
    assert list(game.probes(state, 0, entry, snapshot)) == []
    cursor = game.probe_cursor(state)
    [leader] = game.active_seats(state)
    proposal = engine.legal_actions(state, leader)[0]
    state = engine.apply_action(state, leader, proposal)
    pre_cutoff, pre_cursor = len(state["events"]), game.probe_cursor(state)
    before = list(game.probes(state, cursor, entry, snapshot))
    assert before == list(game.probes(state, 0, entry, snapshot))
    assert list(game.probes(state, pre_cursor, entry, snapshot)) == []
    assert len(before) == 2 * len(entry["roles"])
    assert {probe.task for probe in before} == {BELIEFS, INTENTION}
    assert {probe.key["stage"] for probe in before} == {BEFORE}
    assert game.action_key(state) == {}
    for probe in before:
        assert probe.cutoff == pre_cutoff
        assert probe.request["view"] == engine.seat_view(state, probe.seat)
        assert game.validate_probe(probe.task, probe.key, probe.example) == probe.example
        if probe.task == BELIEFS:
            targets = set(range(len(entry["roles"]))) - {probe.seat}
            assert set(probe.key["targets"]) == targets
            assert set(probe.example) == set(map(str, targets))
            assert sum(probe.example.values()) == (100 if probe.seat in entry["spy_seats"] else 200)
            for bad in (
                {**probe.example, str(probe.seat): 0},
                {**probe.example, str(min(targets)): True},
                {**probe.example, str(min(targets)): 101},
                {**probe.example, str(min(targets)): 0},
            ):
                with pytest.raises(ValueError):
                    game.validate_probe(probe.task, probe.key, bad)
        else:
            with pytest.raises(ValueError):
                game.validate_probe(probe.task, probe.key, 1)

    while state["phase"] == "discussion":
        [speaker] = game.active_seats(state)
        cursor = game.probe_cursor(state)
        state = engine.apply_action(state, speaker, {"type": "speak", "text": "Approve this team."})
    after = list(game.probes(state, cursor, entry, snapshot))
    assert len(after) == len(entry["roles"])
    assert {probe.task for probe in after} == {BELIEFS}
    assert {probe.key["stage"] for probe in after} == {AFTER}
    proposal_id = before[0].key["proposal_id"]
    assert {probe.key["proposal_id"] for probe in after} == {proposal_id}
    assert game.action_key(state) == {"proposal_id": proposal_id}
    assert {probe.cutoff for probe in after} == {pre_cutoff + 2 * len(entry["roles"])}
    assert all(len(probe.request["view"]["events"]) == pre_cutoff for probe in before)
    first_voter = game.active_seats(state)[0]
    state = engine.apply_action(state, first_voter, {"type": "vote", "approve": True})
    assert list(game.probes(state, 0, entry, snapshot)) == []
    with pytest.raises(ValueError):
        parse_json('{"1": 100, "1": 100}')


def test_avalon_external_adapter_still_overrides_native_binding(monkeypatch):
    external = object()
    name = "test_avalon_external_adapter"
    monkeypatch.setitem(sys.modules, name, SimpleNamespace(binding=lambda: external))
    assert binding({"game": "avalon", "adapter_module": name}) is external
