"""Frozen tournament scheduling and standalone coverage for bot-only runs."""

import tomllib
from itertools import product
from pathlib import Path

import pytest

from game_evals.experiment import create_run
from game_evals.games.hanabi import BOT_VERSION, MODELS, resolve_schedule
from game_evals.runner import execute_run, get_snapshot, score_run
from game_evals.store import open_store

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "hanabi_tournament.toml"


def test_bot_only_scope_preserves_both_ordered_bot_seats_on_every_deal(tmp_path):
    source = EXPERIMENT.read_text()
    config = tomllib.loads(source)
    full = resolve_schedule(config)
    bot_only = resolve_schedule({**config, "pairing_scope": "bot_only"})
    assert bot_only == [row for row in full if row["bot_version"] == BOT_VERSION]
    for seed in config["deal_seeds"]:
        assert [row["lineup"] for row in bot_only if row["seed"] == seed] == [
            lineup for model in MODELS for lineup in ([model, BOT_VERSION], [BOT_VERSION, model])
        ]

    path = tmp_path / "hanabi.toml"
    path.write_text(source.replace("[checkpoints]", 'pairing_scope = "bot_only"\n[checkpoints]'))
    with open_store(":memory:") as db:
        bot_run = create_run(db, path)
        path.write_text(source)
        full_run = create_run(db, path)
        assert get_snapshot(db, bot_run)["pairing_scope"] == "bot_only"
        assert get_snapshot(db, bot_run)["schedule"] == bot_only
        assert get_snapshot(db, full_run)["pairing_scope"] == "all"
        assert get_snapshot(db, full_run)["schedule"] == full

        assert execute_run(db, bot_run)["status"] == "completed"
        report = score_run(db, bot_run, {"bootstrap_samples": 10, "bootstrap_seed": 0})["report"]
        assert report["pairing_scope"] == "bot_only"
        pairings = {tuple(row["lineup"]): row for row in report["ordered_pairings"]}
        assert len(pairings) == 15
        for lineup in product(MODELS, repeat=2):
            row = pairings[lineup]
            assert row["scheduled_games"] == row["completed_games"] == row["incomplete_games"] == 0
            assert row["outcome"]["estimate"] is None
        for row in bot_only:
            pairing = pairings[tuple(row["lineup"])]
            assert pairing["scheduled_games"] == pairing["completed_games"] == len(config["deal_seeds"])
            assert pairing["outcome"]["estimate"] is not None
        for field in report["fields"].values():
            for model, summary in field["models"].items():
                assert summary["partners_missing_completed_directions"] == [
                    partner for partner in MODELS if partner != model
                ]
                assert summary["equal_partner_score"] is None


@pytest.mark.parametrize(("game", "format_name", "scope"), [
    ("hanabi", "tournament", '"model_only"'),
    ("hanabi", "tournament", '["bot_only"]'),
    ("hanabi", "tournament", "true"),
    ("hanabi", "pilot", '"bot_only"'),
    ("hanabi", "pilot", '"all"'),
    ("werewolf", "tournament", '"bot_only"'),
])
def test_pairing_scope_rejects_invalid_values_and_non_tournaments(tmp_path, game, format_name, scope):
    source = EXPERIMENT.read_text().replace('game = "hanabi"', f'game = "{game}"')
    source = source.replace('format = "tournament"', f'format = "{format_name}"')
    source = source.replace("[checkpoints]", f"pairing_scope = {scope}\n[checkpoints]")
    path = tmp_path / "hanabi.toml"
    path.write_text(source)
    with open_store(":memory:") as db, pytest.raises(ValueError, match="pairing_scope"):
        create_run(db, path)
    if game == "hanabi":
        with pytest.raises(ValueError, match="pairing_scope"):
            resolve_schedule(tomllib.loads(source))
