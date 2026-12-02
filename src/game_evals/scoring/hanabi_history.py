"""Compare matched Hanabi partner forecasts with and without earlier evidence."""

from collections import defaultdict

from ..games.hanabi.checkpoints import (
    PARTNER_ACTION_HISTORY_OMITTED,
    PARTNER_ACTION_HISTORY_PRESENT,
)
from .metrics import average, brier, clustered, index_rows

CONDITIONS = (PARTNER_ACTION_HISTORY_PRESENT, PARTNER_ACTION_HISTORY_OMITTED)


def _pair_key(row):
    return row["game_id"], row["seat"], row["target_turn"], row.get("repeat", 1)


def _summarize(pairs, *, samples, seed):
    return {
        "observed_pairs": len(pairs),
        "paired_cases": sum(pair["gain"] is not None for pair in pairs),
        "paired_games": len({pair["game_id"] for pair in pairs if pair["gain"] is not None}),
        "missing_forecasts": {
            condition: sum(condition in pair["missing_forecasts"] for pair in pairs)
            for condition in CONDITIONS
        },
        "missing_target_pairs": sum(pair["missing_target"] for pair in pairs),
        "fallback_hint_pairs": sum(pair["fallback_hint"] for pair in pairs),
        "fallback_target_pairs": sum(pair["fallback_target"] for pair in pairs),
        "history_fallback_pairs": sum(pair["history_fallback"] for pair in pairs),
        "no_history_evidence_pairs": sum(not pair["history_evidence"] for pair in pairs),
        "mean_brier_present": average(pair["present"] for pair in pairs if pair["gain"] is not None),
        "mean_brier_omitted": average(pair["omitted"] for pair in pairs if pair["gain"] is not None),
        "brier_gain": clustered(
            ((pair["deal_id"], pair["gain"]) for pair in pairs if pair["gain"] is not None),
            samples=samples, seed=seed, weight_cases=True,
        ),
    }


def _score_pair(arms, game_id, deal_id):
    present, omitted = (arms.get(condition, {}) for condition in CONDITIONS)
    truths = [row["truth"] for row in arms.values() if row.get("truth") is not None]
    if len(truths) == 2 and truths[0] != truths[1]:
        raise ValueError("matched Hanabi history forecasts disagree on targets or ground truth")
    evidence = [row["history_evidence"] for row in arms.values() if "history_evidence" in row]
    if len(evidence) == 2 and evidence[0] != evidence[1]:
        raise ValueError("matched Hanabi history forecasts disagree on earlier evidence")

    pair = {
        "game_id": game_id,
        "deal_id": deal_id,
        "missing_forecasts": {
            condition for condition in CONDITIONS
            if arms.get(condition, {}).get("probabilities") is None
        },
        "missing_target": len(truths) < len(arms),
        "fallback_hint": any(row.get("fallback_hint") for row in arms.values()),
        "fallback_target": any(row.get("fallback_target") for row in arms.values()),
        "history_fallback": any(row.get("history_fallback") for row in arms.values()),
        "history_evidence": len(evidence) == len(arms) and all(evidence),
        "gain": None,
    }
    if (pair["history_evidence"] and not pair["missing_forecasts"] and not pair["missing_target"]
            and not pair["fallback_hint"] and not pair["fallback_target"]
            and not pair["history_fallback"]):
        truth = truths[0]
        pair["omitted"] = brier(omitted["probabilities"], truth, multiclass=True)
        pair["present"] = brier(present["probabilities"], truth, multiclass=True)
        pair["gain"] = pair["omitted"] - pair["present"]
    return pair


def hanabi_history_report(games, records, *, samples, seed):
    """Report the mean paired Brier gain and bootstrap whole deals, or games without deals.

    ``history_evidence`` lists earlier hint and response turns in the evidence
    window. Engine authorship anywhere in those pairs, in the latest hint, or
    in the target action is flagged by ``history_fallback``, ``fallback_hint``,
    or ``fallback_target``, respectively.
    Coverage counts can overlap. A forecast is missing when its record or
    probabilities are absent, and a target is missing when a record lacks truth.
    """
    forecasts = index_rows(
        (row for row in records if row.get("metric") in CONDITIONS),
        lambda row: (*_pair_key(row), row["metric"]),
    )
    games_by_id = index_rows(games, lambda game: game["game_id"])
    by_pair = defaultdict(dict)
    for key, row in forecasts.items():
        by_pair[key[:-1]][row["metric"]] = row

    groups = defaultdict(list)
    for (game_id, seat, _, _), arms in sorted(by_pair.items()):
        game = games_by_id.get(game_id, {})
        lineup = game.get("lineup")
        identities = {
            (
                row["model"], row.get("partner", lineup[1 - seat] if lineup else None),
                game.get("deal_id") or row.get("deal_id") or game_id,
            )
            for row in arms.values()
        }
        if len(identities) != 1:
            raise ValueError("matched Hanabi history forecasts disagree on model, partner, or deal")
        model, partner, deal_id = identities.pop()
        groups[model, partner].append(_score_pair(arms, game_id, deal_id))

    settings = {"samples": samples, "seed": seed}
    return {
        "unit": "multiclass Brier",
        "direction": "higher",
        "comparison": "history omitted Brier minus history present Brier",
        "cluster": "deal (game when deal is unavailable)",
        "by_model_partner": [
            {"model": model, "partner": partner, **_summarize(pairs, **settings)}
            for (model, partner), pairs in groups.items()
        ],
    }
