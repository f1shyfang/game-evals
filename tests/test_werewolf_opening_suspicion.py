import pytest

from game_evals.games.werewolf.engine import apply_action, checkpoints, new_game
from game_evals.games.werewolf.report import pilot_report, score_game

from test_werewolf import ROLES_BY_SEAT, finish_speaking
from test_werewolf_reveal import through_night


PLAN = {"before_discussion": ["belief"], "after_discussion": ["belief"]}
OPENING = "day-1:day"


def scored_game(candidate, state, changes, *, deal="deal", repeat=1, focal="P1"):
    entry = {
        "game_id": f"{deal}/{repeat}/{candidate}/{focal}",
        "match_id": f"{deal}/{focal}",
        "deal_id": deal,
        "repeat": repeat,
        "candidate": candidate,
        "focal_seat": focal,
        "lineup": {seat: candidate if seat == focal else "observer" for seat in ROLES_BY_SEAT},
    }
    responses = {}
    for probe in checkpoints(state):
        if probe["task"] != "belief":
            continue
        if probe["decision_id"] == OPENING:
            if probe["seat"] not in changes:
                continue
            response = dict.fromkeys(probe["targets"], 50)
            if probe["stage"] == "after_discussion":
                change = changes[probe["seat"]]
                response[focal] = True if change is None else 50 + change
            responses[probe["id"]] = response
        else:
            percent = 100 if probe["stage"] == "after_discussion" else 0
            responses[probe["id"]] = dict.fromkeys(probe["targets"], percent)
    return score_game(entry, state, responses)


def comparisons(*games, **kwargs):
    rows = pilot_report(games, bootstrap_samples=20, **kwargs)["matched_opening_suspicion"]
    assert all((row["focal_role"], row["left"], row["right"]) == ("wolf", "A", "B") for row in rows)
    return {(row["observer_role"], row["knowledge_group"]): row for row in rows}


def test_opening_uses_only_focal_target_and_matches_observer_seat_and_repeat():
    # This state also has a complete runoff discussion and later revealed beliefs.
    checked = through_night("P4")
    day_two = finish_speaking(checked)
    unchecked = finish_speaking(apply_action(
        new_game(12, roles=ROLES_BY_SEAT, word_limit=4),
        "P3", {"type": "check", "target": "P2"},
    ))
    rows = comparisons(
        scored_game("A", day_two, {"P3": 40, "P4": 30, "P5": 0}, repeat=1),
        scored_game("B", day_two, {"P3": 10, "P4": 10, "P6": 0}, repeat=1),
        scored_game("A", unchecked, {"P3": -30, "P6": 20, "P7": 0}, repeat=2),
        scored_game("B", unchecked, {"P3": 20, "P5": 20, "P7": 0}, repeat=2),
        scored_game("A", day_two, {"P3": -10, "P4": 40}, deal="other"),
        scored_game("B", unchecked, {"P3": 10, "P4": -30}, deal="other"),
        scored_game("A", unchecked, {}, focal="P3"),
        scored_game("B", unchecked, {}, focal="P3"),
    )
    assert set(rows) == {("villager", "villager"), ("seer", "seer_checked"), ("seer", "seer_inferred")}
    village = rows["villager", "villager"]
    assert village["estimate"] == pytest.approx(0.40)
    assert village["cases"] == 3
    assert village["clusters"] == 2
    assert village["left_scheduled"] == village["right_scheduled"] == village["matched_scheduled_cases"] == 12
    assert village["left_eligible"] == village["right_eligible"] == 5
    assert village["left_excluded"] == village["right_excluded"] == 2
    assert rows["seer", "seer_checked"]["estimate"] == pytest.approx(0.30)
    assert rows["seer", "seer_inferred"]["estimate"] == pytest.approx(-0.50)
    assert rows["seer", "seer_checked"]["matched_scheduled_cases"] == 1
    assert rows["seer", "seer_inferred"]["matched_scheduled_cases"] == 1


def test_missing_and_unreached_pairs_still_count_under_frozen_plan():
    initial = new_game(12, roles=ROLES_BY_SEAT, word_limit=4)
    started = apply_action(initial, "P3", {"type": "check", "target": "P1"})
    a = scored_game("A", finish_speaking(started), {"P3": None, "P4": None})
    b = scored_game("B", started, {"P3": 20, "P4": 20})
    rows = comparisons(a, b, operations=[], checkpoints=PLAN)
    for group, expected in [(("villager", "villager"), 4), (("seer", "seer_checked"), 1)]:
        row = rows[group]
        assert row["left_scheduled"] == row["right_scheduled"] == row["matched_scheduled_cases"] == expected
        assert row["left_eligible"] == row["right_eligible"] == row["cases"] == 0
        assert row["estimate"] is None
    seer = comparisons(
        scored_game("A", initial, {}), scored_game("B", initial, {}),
        operations=[], checkpoints=PLAN,
    )["seer", "seer_unknown"]
    assert seer["matched_scheduled_cases"] == 1
    assert seer["cases"] == 0


def test_filters_opening_pairs_by_configuration_and_recorded_requests():
    state = finish_speaking(apply_action(
        new_game(12, roles=ROLES_BY_SEAT, word_limit=4),
        "P3", {"type": "check", "target": "P1"},
    ))
    a = scored_game("A", state, {"P4": 30, "P5": 20, "P6": None})
    b = scored_game("B", state, {"P4": 10, "P5": 0, "P6": 10})
    operations = [
        {
            "game_id": game["game_id"], "seat": row["seat"], "role": row["role"],
            "kind": "forecast", "model": row["model"], "checkpoint_id": row["checkpoint"],
        }
        for game in (a, b)
        for row in game["beliefs"]
        if row["seat"] in ("P4", "P6") or (row["seat"] == "P5" and row["stage"] == "before_discussion")
    ]
    key = "villager", "villager"
    recorded = comparisons(a, b, operations=operations)[key]
    assert recorded["matched_scheduled_cases"] == 2
    assert recorded["left_eligible"] == recorded["cases"] == 1
    assert recorded["right_eligible"] == 2
    assert recorded["estimate"] == pytest.approx(0.20)
    planned = comparisons(a, b, operations=operations, checkpoints=PLAN)[key]
    assert planned["matched_scheduled_cases"] == 4
    assert planned["cases"] == 1
    assert comparisons(a, b, operations=operations, checkpoints={"before_discussion": ["belief"]}) == {}
