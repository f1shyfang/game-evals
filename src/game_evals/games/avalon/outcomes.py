"""Offline proposal and faction outcome reporting for matched live schedules."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from itertools import combinations
from random import Random
from statistics import mean
from typing import Any

from ...scoring.metrics import calibration_bins, clustered, matched_scheduled, percentile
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


def matched_opening_suspicion(schedule, rows, *, samples: int = 2000, seed: int = 0):
    """Compare left-minus-right shifts in loyal observers' spy probability for p1.

    Each scheduled loyal seat contributes an opportunity even if either forecast is missing.
    """
    opening = {
        (row["game_id"], row["seat"], row["role"]): row for row in rows
        if row["proposal_id"] == "p1" and row["faction"] == "loyal"
        and {BEFORE, AFTER} <= set(row["eligible_beliefs"])
    }
    groups = defaultdict(lambda: defaultdict(dict))
    for game in schedule:
        focal = game["focal_seat"]
        spies = game["spy_seats"]
        if focal not in spies:
            continue
        for seat, role in enumerate(game["roles"]):
            if seat in spies:
                continue
            key = game["deal_id"], game["match_id"], game.get("repeat", 1), seat
            row = opening.get((game["game_id"], seat, role))
            shift = None
            if row is not None:
                beliefs = row["spy_suspicion"][str(focal)]
                shift = _difference(beliefs[AFTER], beliefs[BEFORE])
            groups[game["focal_role"], role][game["candidate"]][key] = shift

    comparisons = []
    for (focal_role, observer_role), candidates in sorted(groups.items()):
        for left, right in combinations(sorted(candidates), 2):
            a, b = candidates[left], candidates[right]
            comparisons.append({
                "focal_role": focal_role,
                "observer_role": observer_role,
                "left": left,
                "right": right,
                **matched_scheduled(a, b, samples=samples, seed=seed),
            })
    return comparisons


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
                "game_ids": [entry["game_id"] for entry in games],
                "complete_game_ids": [entry["game_id"] for entry, value in zip(games, values)
                                      if value is not None],
                "reference_game_ids": [first["game_id"], last["game_id"]] if matched else [],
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
            "game_ids": [game_id for row in group for game_id in row["game_ids"]],
            "complete_game_ids": [game_id for row in group for game_id in row["complete_game_ids"]],
            "win_rate": _measure(raw, lambda row: row["win"], samples, seed),
        }
        if "A" in composition and "B" in composition:
            report["eligible_matched_sets"] = len(group)
            report["incomplete_matched_sets"] = sum(row["difference_pp"] is None for row in group)
            report["complete_matched_sets"] = [
                {field: row[field] for field in ("deal_id", "game_ids", "reference_game_ids")}
                for row in group if row["reference_game_ids"]
            ]
            for field in (
                "matched_win", "first_reference", "last_reference",
                "weighted_reference", "difference_pp",
            ):
                report[field] = _measure(group, lambda row: row[field], samples, seed)
        reports.append(report)
    return reports



def _field_interval(matchup_outcomes, samples, seed):
    """Resample whole deals within strata with the same scored matchup coverage."""
    by_deal = defaultdict(dict)
    for matchup, outcomes in enumerate(matchup_outcomes):
        for deal, values in outcomes.items():
            if values:
                by_deal[deal][matchup] = (sum(values), len(values))
    strata = defaultdict(list)
    for deal in sorted(by_deal):
        outcomes = by_deal[deal]
        strata[tuple(outcomes)].append(outcomes)
    variable_matchups = {matchup for support, deals in strata.items() if len(deals) > 1
                         for matchup in support}
    if not matchup_outcomes or len(variable_matchups) != len(matchup_outcomes):
        return None

    rng = Random(seed)
    draws = []
    for _ in range(samples):
        totals = [0.0] * len(matchup_outcomes)
        counts = [0] * len(matchup_outcomes)
        for deals in strata.values():
            for deal in rng.choices(deals, k=len(deals)):
                for matchup, (total, count) in deal.items():
                    totals[matchup] += total
                    counts[matchup] += count
        draws.append(mean(total / count for total, count in zip(totals, counts, strict=True)))
    return [percentile(draws, quantile) for quantile in (0.025, 0.975)]


def _field_matchups(games, faction, samples, seed, *, complete_field=True):
    matchups = []
    matchup_outcomes = []
    scores_by_deal = []
    for (partners, opposition), entries in sorted(games.items()):
        completed = defaultdict(list)
        scheduled = defaultdict(int)
        complete_game_ids = []
        for game in entries:
            deal = game["deal_id"]
            scheduled[deal] += 1
            if game["winner"] is not None:
                completed[deal].append(float(game["winner"] == faction))
                complete_game_ids.append(game["game_id"])
        scores_by_deal.append({deal: mean(completed[deal]) for deal, count in scheduled.items()
                               if len(completed[deal]) == count})
        matchup_outcomes.append(completed)
        matchups.append({
            "partners": [dict(role=role, model=model) for role, model in partners],
            "opposition": [dict(role=role, model=model) for role, model in opposition],
            "game_ids": [game["game_id"] for game in entries],
            "complete_game_ids": complete_game_ids,
            "scheduled_games": len(entries),
            "completed_games": len(complete_game_ids),
            "win_rate": _metric(completed, samples, seed),
        })
    common = set()
    if complete_field and scores_by_deal:
        common = set.intersection(*(set(scores) for scores in scores_by_deal))
    means = [row["win_rate"]["mean"] for row in matchups]
    return {
        "matchups": matchups,
        "eligible_matchups": len(matchups),
        "matchups_missing_completed_games": sum(score is None for score in means),
        "equal_matchup_score": mean(means) if complete_field and means and None not in means else None,
        "equal_matchup_ci95": _field_interval(matchup_outcomes, samples, seed) if complete_field else None,
        "complete_deal_ids": sorted(common),
        "complete_deal_estimate": clustered(
            ((deal, mean(scores[deal] for scores in scores_by_deal)) for deal in sorted(common)),
            samples=samples, seed=seed,
        ),
    }


def tournament_field_scores(schedule, fields, *, roster, samples, seed):
    """Report equally weighted role-specific lineups and separate all-model controls."""
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    field_sets = {field: set(members) for field, members in fields.items()}
    available = {field for field, members in field_sets.items() if members <= roster}
    for game in schedule:
        faction = game["faction"]
        seats = game["compared_seats"]
        lineup = list(zip(game["roles"], game["lineup"], strict=True))
        opposition = tuple(sorted(lineup[seat] for seat in range(len(lineup)) if seat not in seats))
        seen = set()
        for seat in seats:
            role, model = lineup[seat]
            partners = tuple(sorted(lineup[other] for other in seats if other != seat))
            matchup = partners, opposition
            if (role, model, matchup) in seen:
                continue
            seen.add((role, model, matchup))
            group = groups[model, faction, role]
            members = {name for _, name in (*partners, *opposition)}
            if members == {model}:
                group["self_play"][matchup].append(game)
                continue
            for field in game.get("scheduled_fields", fields):
                if members <= field_sets[field]:
                    group[field][matchup].append(game)

    return [
        {
            "model": model, "faction": faction, "role": role,
            "fields": {
                field: {
                    "candidate_in_field": model in members,
                    **_field_matchups(group[field], faction, samples, seed, complete_field=field in available),
                }
                for field, members in fields.items()
            },
            "self_play": _field_matchups(group["self_play"], faction, samples, seed)["matchups"],
        }
        for (model, faction, role), group in sorted(groups.items())
    ]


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
                scored_game_ids = sorted({
                    row["game_id"] for row in eligible if row["beliefs"][stage]["scored"]
                })
                checkpoint.update(
                    eligible_games=len({row["game_id"] for row in eligible}),
                    scored_games=len(scored_game_ids), scored_game_ids=scored_game_ids,
                    status="measured" if checkpoint["brier"]["n"] else "unmeasured",
                )
            observer_metrics.append({
                "model": model, "role": role, "faction": "loyal", "focal": False,
                "scheduled_games": len(game_ids), "game_ids": sorted(game_ids), **measures,
            })
        reports.append({
            "compared_faction": faction,
            "models": list(models),
            "composition": composition,
            "opposition": [dict(role=role, model=model) for role, model in opposition],
            "observer_metrics": observer_metrics,
        })
    return reports
