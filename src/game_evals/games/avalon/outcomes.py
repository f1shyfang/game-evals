"""Offline proposal and faction outcome reporting for matched live schedules."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations
from random import Random
from statistics import mean
from typing import Any

from ...scoring.metrics import calibration_bins, percentile
from .probes import AFTER, BEFORE


def _metric(by_deal: Mapping[str, Sequence[float]], samples: int, seed: int) -> dict[str, Any]:
    values = [by_deal[key] for key in sorted(by_deal) if by_deal[key]]
    count = sum(len(deal) for deal in values)
    interval = None
    if len(values) > 1:
        rng = Random(seed)
        draws = []
        for _ in range(samples):
            selected = rng.choices(values, k=len(values))
            draws.append(sum(map(sum, selected)) / sum(map(len, selected)))
        interval = [percentile(draws, quantile) for quantile in (0.025, 0.975)]
    return {
        "n": count,
        "deals": len(values),
        "mean": sum(map(sum, values)) / count if count else None,
        "ci95": interval,
    }


def _measure(rows, field, samples, seed):
    by_deal = defaultdict(list)
    for row in rows:
        value = field(row)
        if value is not None:
            by_deal[row["deal_id"]].append(value)
    return _metric(by_deal, samples, seed)


def _outcome(game, winners, faction):
    winner = winners.get(game["game_id"])
    if winner is None:
        return None
    if winner not in ("loyal", "spy"):
        raise ValueError(f"Unknown winning faction {winner!r}")
    return float(winner == faction)


def _difference(left, right):
    return left - right if left is not None and right is not None else None


def pilot_outcomes(schedule, winners, *, samples: int = 2000, seed: int = 0):
    """Summarize focal wins and paired faction-win differences within each role."""
    if samples < 1:
        raise ValueError("Expected at least one bootstrap draw")
    summaries = defaultdict(list)
    matches = defaultdict(dict)
    for game in schedule:
        model, role = game["candidate"], game["focal_role"]
        faction = game["faction"]
        value = _outcome(game, winners, faction)
        summaries[(model, role, faction)].append({**game, "win": value})
        matches[(role, faction, game["deal_id"], game["match_id"])][model] = value

    comparisons = defaultdict(list)
    for (role, faction, deal_id, _match_id), models in matches.items():
        for left, right in combinations(sorted(models), 2):
            comparisons[(role, faction, left, right)].append({
                "deal_id": deal_id, "difference": _difference(models[left], models[right]),
            })

    return {
        "win_rates": [
            {
                "model": model,
                "role": role,
                "faction": faction,
                "incomplete_games": sum(row["win"] is None for row in rows),
                "win_rate": _measure(rows, lambda row: row["win"], samples, seed),
            }
            for (model, role, faction), rows in sorted(summaries.items())
        ],
        "paired_win_differences": [
            {
                "role": role,
                "faction": faction,
                "models": [left, right],
                "matched_games": len(rows),
                "incomplete_pairs": sum(row["difference"] is None for row in rows),
                "difference": _measure(rows, lambda row: row["difference"], samples, seed),
            }
            for (role, faction, left, right), rows in sorted(comparisons.items())
        ],
    }


def proposal_metrics(rows, *, samples: int = 2000, seed: int = 0):
    """Aggregate belief, ballot and suspicion measures separately by observer or focal spy."""
    if samples < 1:
        raise ValueError("Expected at least one bootstrap draw")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["role"], row["faction"], row["focal"])].append(row)

    return [
        {
            "model": model, "role": role, "faction": faction, "focal": focal,
            **_proposal_measures(group, samples, seed),
        }
        for (model, role, faction, focal), group in sorted(groups.items())
    ]


def _proposal_measures(group, samples, seed):
    def measure(field):
        return _measure(group, field, samples, seed)

    checkpoints = {}
    for checkpoint in (BEFORE, AFTER):
        eligible = [row for row in group if checkpoint in row.get("eligible_beliefs", (BEFORE, AFTER))]
        checkpoints[checkpoint] = {
            "unit": "mean binary Brier",
            "direction": "lower",
            "eligible": len(eligible),
            "missing": sum(not row["beliefs"][checkpoint]["scored"] for row in eligible),
            "brier": _measure(eligible, lambda row: row["beliefs"][checkpoint]["brier"], samples, seed),
            "calibration_unit": "probability fraction",
            "calibration": calibration_bins(
                row["_calibration_observations"][checkpoint] for row in eligible
                if checkpoint in row.get("_calibration_observations", {})
            ),
            "uniform_brier": _measure(
                eligible, lambda row: row["beliefs"][checkpoint]["uniform_brier"], samples, seed,
            ),
            "quest_brier": _measure(
                eligible, lambda row: row["beliefs"][checkpoint]["quest_brier"], samples, seed,
            ),
            "uniform_gain": _measure(eligible, lambda row: _difference(
                row["beliefs"][checkpoint]["uniform_brier"], row["beliefs"][checkpoint]["brier"],
            ), samples, seed),
            "quest_gain": _measure(eligible, lambda row: _difference(
                row["beliefs"][checkpoint]["quest_brier"], row["beliefs"][checkpoint]["brier"],
            ), samples, seed),
        }
    intentions = [row for row in group if row.get("eligible_intention", True)]
    return {
        "eligible": len(group),
        "eligible_intentions": len(intentions),
        "missing_intentions": sum(row["intention"] is None for row in intentions),
        "missing_votes": sum(row["vote"] is None for row in group),
        "fallback_votes": sum(row["fallback_vote"] for row in group),
        "vote_switch_rate": measure(lambda row: row["switched"]),
        "switch_to_approve_rate": measure(
            lambda row: row["vote"]
            if row["switched"] is not None and row["intention"] is False else None
        ),
        "switch_to_reject_rate": measure(
            lambda row: not row["vote"]
            if row["switched"] is not None and row["intention"] is True else None
        ),
        "spy_team_approval_rate": measure(
            lambda row: row["vote"] if row["team_contains_spy"] else None
        ),
        "checkpoints": checkpoints,
        "discussion_gain": measure(lambda row: _difference(
            row["beliefs"][BEFORE]["brier"], row["beliefs"][AFTER]["brier"],
        )),
    }


def focal_spy_suspicion(schedule, rows, *, samples: int = 2000, seed: int = 0):
    """Score whole-discussion shifts in loyal observers' suspicion of focal spies."""
    if samples < 1:
        raise ValueError("Expected at least one bootstrap draw")
    candidates = {
        game["game_id"]: game for game in schedule if game["focal_seat"] in game["spy_seats"]
    }
    groups = defaultdict(list)
    for row in rows:
        game = candidates.get(row["game_id"])
        if game is None or row["faction"] != "loyal":
            continue
        beliefs = row["spy_suspicion"][str(game["focal_seat"])]
        groups[(game["candidate"], game["focal_role"], row["role"])].append({
            "deal_id": row["deal_id"],
            BEFORE: beliefs[BEFORE],
            AFTER: beliefs[AFTER],
            "shift": _difference(beliefs[AFTER], beliefs[BEFORE]),
            "eligible_pair": {BEFORE, AFTER} <= set(row.get("eligible_beliefs", (BEFORE, AFTER))),
            "team_approval": row["vote"] if row["team_contains_spy"] else None,
        })
    return [
        {
            "model": model,
            "focal_role": role,
            "observer_role": observer_role,
            "eligible": len(group),
            "eligible_pairs": sum(row["eligible_pair"] for row in group),
            "missing_pairs": sum(row["eligible_pair"] and row["shift"] is None for row in group),
            "before": _measure(group, lambda row: row[BEFORE], samples, seed),
            "after": _measure(group, lambda row: row[AFTER], samples, seed),
            "shift": _measure(group, lambda row: row["shift"], samples, seed),
            "spy_team_approval_rate": _measure(
                group, lambda row: row["team_approval"], samples, seed
            ),
        }
        for (model, role, observer_role), group in sorted(groups.items())
    ]


def _matchup(game):
    return (
        game["faction"], tuple(game["model_pair"]),
        tuple(sorted(zip(game["opposing_roles"], game["opposition"], strict=True))),
        game["composition"],
    )


def tournament_outcomes(schedule, winners, *, samples: int = 2000, seed: int = 0):
    """Compare each mixed faction against its same-deal homogeneous references.

    The raw faction win rate includes all completed games. A paired contrast
    uses only sets with both homogeneous games and all of that composition's
    role assignments completed. Bootstrap resampling groups records by deal.
    """
    if samples < 1:
        raise ValueError("Expected at least one bootstrap draw")
    matches = defaultdict(lambda: defaultdict(list))
    for game in schedule:
        matches[game["match_id"]][game["composition"]].append(game)

    groups = defaultdict(list)
    for compositions in matches.values():
        for composition, games in compositions.items():
            game = games[0]
            faction = game["faction"]
            key = _matchup(game)
            values = [_outcome(entry, winners, faction) for entry in games]
            first = compositions["A" * len(composition)][0]
            last = compositions["B" * len(composition)][0]
            first_win = _outcome(first, winners, faction)
            last_win = _outcome(last, winners, faction)
            matched = "A" in composition and "B" in composition and None not in (
                *values, first_win, last_win,
            )
            reference = (
                (composition.count("A") * first_win + composition.count("B") * last_win)
                / len(composition)
                if matched else None
            )
            groups[key].append({
                "deal_id": game["deal_id"],
                "wins": values,
                "matched_win": mean(values) if matched else None,
                "first_reference": first_win if matched else None,
                "last_reference": last_win if matched else None,
                "weighted_reference": reference,
                "difference_pp": 100 * (mean(values) - reference) if matched else None,
            })

    reports = []
    for (faction, models, opposition, composition), group in sorted(groups.items()):
        raw = [
            {"deal_id": row["deal_id"], "win": value} for row in group for value in row["wins"]
        ]
        report = {
            "faction": faction,
            "models": list(models),
            "team": {model: composition.count(letter) for model, letter in zip(models, "AB")
                     if letter in composition},
            "opposition": [dict(role=role, model=model) for role, model in opposition],
            "composition": composition,
            "eligible_games": len(raw),
            "incomplete_games": sum(row["win"] is None for row in raw),
            "win_rate": _measure(raw, lambda row: row["win"], samples, seed),
        }
        if "A" in composition and "B" in composition:
            report["eligible_matched_sets"] = len(group)
            report["incomplete_matched_sets"] = sum(row["difference_pp"] is None for row in group)
            for field in (
                "matched_win", "first_reference", "last_reference",
                "weighted_reference", "difference_pp",
            ):
                report[field] = _measure(group, lambda row: row[field], samples, seed)
        reports.append(report)
    return reports



def tournament_proposal_metrics(schedule, rows, *, samples: int = 2000, seed: int = 0):
    """Report loyal observers' checkpoint scores by faction matchup and role."""
    if samples < 1:
        raise ValueError("Expected at least one bootstrap draw")
    by_game = {}
    scheduled = defaultdict(lambda: defaultdict(set))
    for game in schedule:
        matchup = by_game[game["game_id"]] = _matchup(game)
        for seat, (role, model) in enumerate(zip(game["roles"], game["lineup"], strict=True)):
            if seat not in game["spy_seats"]:
                scheduled[matchup][model, role].add(game["game_id"])
    groups = defaultdict(list)
    for row in rows:
        if row["faction"] == "loyal":
            matchup = by_game[row["game_id"]]
            groups[matchup, row["model"], row["role"]].append(row)

    reports = []
    for matchup, observers in sorted(scheduled.items()):
        faction, models, opposition, composition = matchup
        observer_metrics = []
        for (model, role), game_ids in sorted(observers.items()):
            group = groups[matchup, model, role]
            measures = _proposal_measures(group, samples, seed)
            for stage, checkpoint in measures["checkpoints"].items():
                eligible = [
                    row for row in group if stage in row.get("eligible_beliefs", (BEFORE, AFTER))
                ]
                checkpoint.update(
                    eligible_games=len({row["game_id"] for row in eligible}),
                    scored_games=len({
                        row["game_id"] for row in eligible if row["beliefs"][stage]["scored"]
                    }),
                    status="measured" if checkpoint["brier"]["n"] else "unmeasured",
                )
            observer_metrics.append({
                "model": model, "role": role, "faction": "loyal", "focal": False,
                "scheduled_games": len(game_ids), **measures,
            })
        reports.append({
            "compared_faction": faction,
            "models": list(models),
            "composition": composition,
            "opposition": [dict(role=role, model=model) for role, model in opposition],
            "observer_metrics": observer_metrics,
        })
    return reports
