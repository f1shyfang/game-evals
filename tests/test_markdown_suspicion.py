"""Check both pilot export paths and compatibility with older saved reports."""

import pytest

from game_evals import markdown_pilot_avalon, markdown_pilot_werewolf


@pytest.mark.parametrize("renderer, role, knowledge", [
    (markdown_pilot_avalon.render, "morgana", {}),
    (markdown_pilot_werewolf.render, "wolf", {"knowledge_group": "seer_checked"}),
])
def test_export_opening_contrast_with_coverage(renderer, role, knowledge):
    assert "Matched changes in suspicion" not in renderer({})
    row = {
        "focal_role": role, "observer_role": "observer", **knowledge,
        "left": "A", "right": "B", "left_scheduled": 4, "right_scheduled": 4,
        "matched_scheduled_cases": 4, "left_eligible": 2, "right_eligible": 3, "cases": 1, "clusters": 1,
        "estimate": -0.25, "interval_95": None,
    }
    result = renderer({"matched_opening_suspicion": [row]})
    assert "Matched changes in suspicion" in result
    assert "| A | B | 4 | 4 | 2 | 3 | 4 | 1 | 1 | -0.250 | — |" in result
    assert ("Observer knowledge" in result) == bool(knowledge)
