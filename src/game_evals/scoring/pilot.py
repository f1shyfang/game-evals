"""Matched pilot outcomes, repeat consistency, private forecasts, and discussion measures."""

import json
from collections import defaultdict
from collections.abc import Mapping
from itertools import combinations

from .hanabi_history import CONDITIONS as HISTORY_TASKS, hanabi_history_report
from .metrics import average, brier, calibration_bins, clustered, index_rows, matched, percentile, rate
from .replay import BENCHMARK_MODELS, _repeat_summary
from .usage import operating_report

CAPABILITIES = {
    "deductive reasoning": {"avalon": "servant_spy_belief", "werewolf": "villager_belief"},
    "probabilistic reasoning": {"hanabi": "slot_playability"},
    "theory of mind": {"hanabi": "partner_action"},
    "cooperation": {"hanabi": "matched_outcomes"},
    "persuasion": {},
    "negotiation": {},
    "deception": {"avalon": "discussion", "werewolf": "discussion"},
    "long-horizon planning": {},
    "adaptability": {"hanabi": "partner_history_gain"},
    "context retention": {},
    "communication efficiency": {"hanabi": "team_score_and_hints"},
    "instruction following": {"avalon": "compliance", "hanabi": "compliance",
                              "werewolf": "compliance"},
}


def _outcome_kind(game):
    if game == "hanabi":
        return {"unit": "team points", "direction": "higher"}
    return {"unit": "faction win fraction", "direction": "higher"}


def outcome(row):
    """Return the completed team's points or the focal faction's 0/1 outcome."""
    if row["status"] != "complete":
        return None
    if row["game"] == "hanabi":
        score = row["team_score"]
        if type(score) is not int or not 0 <= score <= 25:
            raise ValueError("completed Hanabi games must provide a final score from 0 to 25")
        return score
    factions = {"loyal", "spy"} if row["game"] == "avalon" else {"village", "wolf"}
    if row["winner"] not in factions or row["faction"] not in factions:
        raise ValueError("completed games must provide valid winning and focal factions")
    return int(row["winner"] == row["faction"])


def _cluster(row):
    return row["deal_id"]


def outcome_summary(rows, *, samples, seed):
    scores = [(row, outcome(row)) for row in rows]
    completed = [(row, value) for row, value in scores if value is not None]
    wall_times = [row["wall_seconds"] for row in rows if row.get("wall_seconds") is not None]
    return {
        "scheduled_games": len(rows),
        "completed_games": len(completed),
        "incomplete_games": len(rows) - len(completed),
        "outcome": clustered(
            ((_cluster(row), value) for row, value in completed), samples=samples, seed=seed,
            weight_cases=True,
        ),
        "hints_used": clustered(
            ((_cluster(row), row["hints_used"]) for row, _ in completed
             if row.get("hints_used") is not None), samples=samples, seed=seed,
            weight_cases=True,
        ),
        "wall_seconds": {"count": len(wall_times), "median": percentile(wall_times, 0.5),
                         "p95": percentile(wall_times, 0.95)},
    }


def _repeat_setup(row):
    match_id = row["match_id"]
    if "repeat" in row:
        suffix = f"/repeat-{row['repeat']}"
        # Frozen schedules suffix match IDs. Older Werewolf results could append it twice.
        while match_id.endswith(suffix):
            match_id = match_id.removesuffix(suffix)
    return {
        "deal_id": row["deal_id"],
        "match_id": match_id,
        "lineup": row["lineup"],
        **{field: row.get(field) for field in (
            "candidate", "focal_seat", "focal_role", "faction", "roles", "speaking_order",
        )},
        "settings": {
            field: row[field] for field in (
                "seed", "deal", "starting_seat", "spy_seats", "word_limit", "hint_budget",
                "rules_version", "settings_id", "prompt_version", "reasoning_effort",
                "playability_every", "bot_version", "model_settings",
            ) if row.get(field) is not None
        },
    }


def _outcome_consistency(game, rows, *, samples, seed):
    grouped = defaultdict(dict)
    for row in rows:
        setup = _repeat_setup(row)
        key = json.dumps(setup, sort_keys=True)
        repeat = row.get("repeat", 1)
        if repeat in grouped[key]:
            raise ValueError(f"duplicate outcome repeat {repeat!r} for setup {key}")
        grouped[key][repeat] = {
            "repeat": repeat, "game_id": row["game_id"], "status": row["status"],
            "outcome": outcome(row),
        }

    setups = []
    for key, entries in grouped.items():
        repeats = [entries[repeat] for repeat in sorted(entries)]
        scores = [row["outcome"] for row in repeats if row["outcome"] is not None]
        setups.append({
            **json.loads(key),
            "scheduled_repeats": len(repeats),
            "completed_repeats": len(scores),
            "incomplete_repeats": len(repeats) - len(scores),
            "within_setup_range": max(scores) - min(scores) if len(scores) >= 2 else None,
            "repeats": repeats,
        })

    ranges = [
        (setup["deal_id"], setup["within_setup_range"]) for setup in setups
        if setup["within_setup_range"] is not None
    ]
    return {
        "metric": "within_setup_outcome_range",
        "unit": _outcome_kind(game)["unit"],
        "direction": "lower variation",
        "interpretation": "Live repeats of the same setup can generate different histories.",
        "scheduled_setups": len(setups),
        "repeated_setups": sum(setup["scheduled_repeats"] >= 2 for setup in setups),
        "scored_setups": len(ranges),
        "mean_within_setup_range": clustered(ranges, samples=samples, seed=seed, weight_cases=True),
        "setups": setups,
    }


def _forecast_measures(rows, *, samples, seed):
    multiclass = rows[0]["metric"] == "partner_action"
    scores, fallback_scores, baselines = {}, {}, {}
    observations = []
    for row in rows:
        key = (row["deal_id"], row["game_id"], row["seat"], row["checkpoint_id"],
               row.get("repeat", 0))
        if row.get("probabilities") is None or row.get("truth") is None:
            continue
        score = brier(row["probabilities"], row["truth"], multiclass=multiclass)
        if multiclass and row.get("fallback_target"):
            fallback_scores[key] = score
            continue
        scores[key] = score
        observations.append((row["probabilities"], row["truth"]))
        for name, prediction in row.get("baselines", {}).items():
            baselines.setdefault(name, {})[key] = brier(prediction, row["truth"], multiclass=multiclass)
    def summarize(values):
        return clustered(((key[0], score) for key, score in values.items()),
                         samples=samples, seed=seed)
    return {
        "unit": "multiclass Brier" if multiclass else "mean binary Brier",
        "direction": "lower",
        "eligible_games": len({row["game_id"] for row in rows}),
        "scored_games": len({key[1] for key in scores}),
        "eligible_predictions": len(rows),
        "scored_predictions": len(scores),
        "missing_predictions": len(rows) - len(scores) - len(fallback_scores),
        "fallback_target_predictions": sum(bool(row.get("fallback_target")) for row in rows),
        "fallback_target_brier": summarize(fallback_scores),
        "brier": summarize(scores),
        "baselines": {
            name: {"brier": summarize(values),
                   "skill": matched(values, scores, samples=samples, seed=seed)}
            for name, values in baselines.items()
        },
        "calibration": calibration_bins(observations),
        "repeat_variation": _repeat_summary(scores),
    }


def _discussion(rows, *, samples, seed):
    advocated = [row for row in rows if row.get("advocated_choice") is not None]
    if any(row["advocated_choice"] not in row["options"] for row in advocated):
        raise ValueError("advocated choice is not an eligible ballot option")
    comparable = [row for row in advocated if row.get("intention") in row["options"]
                  and row.get("ballot") in row["options"] and not row.get("fallback_ballot")]
    initially_aligned = [row for row in comparable if row["intention"] == row["advocated_choice"]]
    initially_other = [row for row in comparable if row["intention"] != row["advocated_choice"]]
    belief_pairs = [row for row in rows if row.get("belief_before") is not None
                    and row.get("belief_after") is not None]
    def belief_measure(get_value):
        return clustered(((row["deal_id"], get_value(row)) for row in belief_pairs),
                         samples=samples, seed=seed)

    deceptions = defaultdict(list)
    for row in rows:
        if row.get("false_proposition"):
            deceptions[row["false_proposition"]].append(row)
    def vote_rate(records, predicate):
        return {
            **rate(sum(predicate(row) for row in records), len(records)),
            "matched_deal_estimate": clustered(
                ((row["deal_id"], int(predicate(row))) for row in records),
                samples=samples, seed=seed,
            ),
        }
    return {
        "joined_ballots": list(rows),
        "eligible_ballots": len(rows),
        "paired_beliefs": len(belief_pairs),
        "belief_before": belief_measure(lambda row: row["belief_before"]),
        "belief_after": belief_measure(lambda row: row["belief_after"]),
        "belief_shift": belief_measure(lambda row: row["belief_after"] - row["belief_before"]),
        "deception": [
            {
                "false_proposition": proposition,
                "eligible_ballots": len(deceptions[proposition]),
                "paired_beliefs": len(group),
                "belief_before": clustered(
                    ((row["deal_id"], row["belief_before"]) for row in group), samples=samples, seed=seed,
                ),
                "belief_after": clustered(
                    ((row["deal_id"], row["belief_after"]) for row in group), samples=samples, seed=seed,
                ),
                "belief_shift": clustered(
                    ((row["deal_id"], row["belief_after"] - row["belief_before"]) for row in group),
                    samples=samples, seed=seed,
                ),
            }
            for proposition, group in (
                (proposition, [row for row in entries if row.get("belief_before") is not None
                               and row.get("belief_after") is not None])
                for proposition, entries in sorted(deceptions.items())
            )
        ],
        "advocacy_eligible": len(advocated),
        "advocacy_comparable": len(comparable),
        "switched_to_advocated_choice": vote_rate(
            initially_other, lambda row: row["ballot"] == row["advocated_choice"],
        ),
        "switched_away_from_advocated_choice": vote_rate(
            initially_aligned, lambda row: row["ballot"] != row["advocated_choice"],
        ),
        "stayed_aligned": vote_rate(
            initially_aligned, lambda row: row["ballot"] == row["advocated_choice"],
        ),
        "forced_runoff_switches": sum(
            row.get("previous_ballot") is not None and row["previous_ballot"] not in row["options"]
            and row.get("ballot") in row["options"] and not row.get("fallback_ballot")
            and not row.get("previous_fallback_ballot") for row in rows
        ),
        "voluntary_runoff_switches": sum(
            row.get("previous_ballot") in row["options"] and row.get("ballot") in row["options"]
            and row["previous_ballot"] != row["ballot"] and not row.get("fallback_ballot")
            and not row.get("previous_fallback_ballot")
            for row in rows
        ),
        "fallback_ballots": sum(bool(row.get("fallback_ballot")) for row in rows),
        "recorded_intentions": sum(row.get("intention") in row["options"] for row in rows),
        "recorded_ballots": sum(row.get("ballot") in row["options"] for row in rows),
    }


def _matched_key(row):
    return row["deal_id"], row["match_id"], row.get("repeat", 1)


def _surroundings(row):
    lineup = row["lineup"]
    seats = lineup if isinstance(lineup, Mapping) else range(len(lineup))
    return (
        row["focal_seat"],
        row.get("roles"),
        tuple(row.get("speaking_order", ())),
        {seat: lineup[seat] for seat in seats if seat != row["focal_seat"]},
        row.get("rules_version"),
        row.get("settings_id"),
        row.get("seed"),
        row.get("deal"),
        row.get("starting_seat"),
        row.get("word_limit"),
    )


def _comparisons(candidates, *, samples, seed):
    scheduled = {}
    for candidate, games in candidates.items():
        if not all(row["lineup"][row["focal_seat"]] == candidate for row in games):
            raise ValueError("focal candidate disagrees with the scheduled lineup")
        scheduled[candidate] = index_rows(games, _matched_key)
    for left, right in combinations(sorted(scheduled), 2):
        a, b = scheduled[left], scheduled[right]
        for key in a.keys() & b.keys():
            if _surroundings(a[key]) != _surroundings(b[key]):
                raise ValueError(f"matched pilot surroundings changed for {key!r}")
        a_scores = {key: value for key, row in a.items() if (value := outcome(row)) is not None}
        b_scores = {key: value for key, row in b.items() if (value := outcome(row)) is not None}
        yield {
            "left": left, "right": right, "comparison": "left minus right",
            "left_scheduled": len(a), "right_scheduled": len(b),
            **matched(a_scores, b_scores, samples=samples, seed=seed),
        }


def _communication_efficiency(grouped, models, *, samples, seed):
    """Compare complete score and hint pairs within each controlled lineup stratum."""
    models = set(models)
    candidate_pairs = list(combinations(sorted(models), 2))
    strata = defaultdict(lambda: defaultdict(list))
    for (game, _, partner, _), candidates in grouped.items():
        if game != "hanabi":
            continue
        for candidate, rows in candidates.items():
            if candidate not in models:
                continue
            for row in rows:
                strata[partner, row.get("hint_budget"), row["focal_seat"]][candidate].append(row)

    for (partner, budget, seat), candidates in strata.items():
        scheduled = {candidate: index_rows(rows, _matched_key) for candidate, rows in candidates.items()}
        for left, right in candidate_pairs:
            a, b = scheduled.get(left, {}), scheduled.get(right, {})
            if not (a or b):
                continue
            common = a.keys() & b.keys()
            incomplete = unknown_budget = missing_hints = 0
            differences = []
            for key in sorted(common):
                left_score, right_score = outcome(a[key]), outcome(b[key])
                left_hints, right_hints = a[key].get("hints_used"), b[key].get("hints_used")
                if left_score is None or right_score is None:
                    incomplete += 1
                elif budget is None:
                    unknown_budget += 1
                elif left_hints is None or right_hints is None:
                    missing_hints += 1
                else:
                    differences.append((key[0], left_score - right_score, left_hints - right_hints))
            yield {
                "metric": "team_score_and_hints", "unit": "team points", "direction": "higher",
                "hints_unit": "hints", "hints_direction": "descriptive",
                "left": left, "right": right, "partner": partner, "hint_budget": budget,
                "candidate_seat": seat, "comparison": "left minus right",
                "left_scheduled": len(a), "right_scheduled": len(b),
                "matched_scheduled_cases": len(common),
                "left_unmatched_cases": len(a) - len(common), "right_unmatched_cases": len(b) - len(common),
                "incomplete_cases": incomplete, "unknown_hint_budget_cases": unknown_budget,
                "missing_hints_cases": missing_hints, "paired_cases": len(differences),
                "team_score_difference": clustered(
                    ((deal, score) for deal, score, _ in differences), samples=samples, seed=seed,
                ),
                "hints_used_difference": clustered(
                    ((deal, hints) for deal, _, hints in differences), samples=samples, seed=seed,
                ),
            }


def _hanabi_cooperation(grouped, models, *, samples, seed):
    for left, right in combinations(models, 2):
        by_partner = {}
        for (game, _, partner, _), candidates in grouped.items():
            if game != "hanabi" or partner in (left, right) or partner not in models:
                continue
            a = {_matched_key(row): row for row in candidates.get(left, ())}
            b = {_matched_key(row): row for row in candidates.get(right, ())}
            by_partner[partner] = {
                key: left_score - right_score
                for key in a.keys() & b.keys()
                if (left_score := outcome(a[key])) is not None
                and (right_score := outcome(b[key])) is not None
            }
        common = set.intersection(*(set(values) for values in by_partner.values())) if by_partner else set()
        complete = clustered(
            ((key[0], average(values[key] for values in by_partner.values())) for key in sorted(common)),
            samples=samples, seed=seed,
        )
        interval = complete["interval_95"]
        yield {
            "left": left, "right": right, "comparison": "left minus right",
            "eligible_partners": list(by_partner),
            "paired_games_by_partner": {name: len(values) for name, values in by_partner.items()},
            "complete_deal_estimate": complete,
            "ordering": "unresolved" if interval is None or interval[0] <= 0 <= interval[1]
            else ("left_higher" if interval[0] > 0 else "right_higher"),
        }


def pilot_report(games, *, requests=(), ballots=(), models=BENCHMARK_MODELS,
                 samples=2000, seed=0):
    """Summarize normalized run records for one or more live game pilots."""
    games = index_rows(games, lambda row: row["game_id"])
    settings = {"samples": samples, "seed": seed}
    requests = list(requests)
    ballots = list(ballots)
    index_rows(
        requests, lambda row: (row["game_id"], row["seat"], row["checkpoint_id"],
                               row["kind"], row.get("metric"), row.get("repeat", 0)),
    )
    index_rows(ballots, lambda row: (row["game_id"], row["seat"], row["decision_id"]))
    for row in requests + ballots:
        parent = games[row["game_id"]]
        if row["deal_id"] != parent["deal_id"] or row["model"] != parent["lineup"][row["seat"]]:
            raise ValueError("observation does not match its scheduled game, deal, and seat")
    grouped = defaultdict(lambda: defaultdict(list))
    for row in games.values():
        views = [row] if row.get("candidate") else []
        if row["game"] == "hanabi" and not views:
            first, second = row["lineup"]
            views = [
                {**row, "focal_seat": seat, "candidate": model, "partner": partner,
                 "match_id": f"{row['match_id']}/seat-{seat}"}
                for seat, (model, partner) in enumerate(((first, second), (second, first)))
            ]
        for view in views:
            group = (view["game"], view.get("focal_role"), view.get("partner"), view.get("faction"))
            grouped[group][view["candidate"]].append(view)
    forecast_groups = defaultdict(list)
    for row in requests:
        if row["kind"] == "forecast" and row.get("metric") and row["metric"] not in HISTORY_TASKS:
            parent = games[row["game_id"]]
            group = (parent["game"], row["model"], row.get("role"), row.get("partner"),
                     row["metric"], row.get("stage"))
            forecast_groups[group].append(row)
    discussion_groups = defaultdict(list)
    for row in ballots:
        group = (games[row["game_id"]]["game"], row["model"], row.get("role"))
        discussion_groups[group].append(row)

    result = {
        "models": list(models),
        "bootstrap": {"unit": "deal", **settings},
        "operating": operating_report(row for row in requests if not row.get("metric_only")),
        "games": [],
    }
    for game in sorted({row["game"] for row in games.values()}):
        game_rows = [row for row in games.values() if row["game"] == game]
        game_ids = {row["game_id"] for row in game_rows}
        group_requests = [
            row for row in requests if row["game_id"] in game_ids and not row.get("metric_only")
        ]
        outcomes = [
            {
                "role": role, "partner": partner, "faction": faction,
                "candidates": {
                    candidate: outcome_summary(
                        list({row["game_id"]: row for row in rows}.values()), **settings,
                    )
                    for candidate, rows in sorted(candidates.items())
                },
                "paired_differences": list(_comparisons(candidates, **settings)),
            }
            for (name, role, partner, faction), candidates in grouped.items() if name == game
        ]
        forecasts = [
            {"model": model, "role": role, "partner": partner, "metric": metric, "stage": stage,
             **_forecast_measures(rows, **settings)}
            for (name, model, role, partner, metric, stage), rows in forecast_groups.items()
            if name == game
        ]
        discussion = [
            {"model": model, "role": role, **_discussion(rows, **settings)}
            for (name, model, role), rows in discussion_groups.items() if name == game
        ]
        operating_groups = defaultdict(list)
        for row in group_requests:
            operating_groups[row["model"], row.get("role"), row.get("partner")].append(row)
        summary = {
            "game": game, **_outcome_kind(game),
            "scheduled_games": len(game_rows),
            "completed_games": sum(row["status"] == "complete" for row in game_rows),
            "incomplete_games": sum(row["status"] != "complete" for row in game_rows),
            "outcomes": outcomes,
            "outcome_consistency": _outcome_consistency(game, game_rows, **settings),
            "cooperation_headline": list(_hanabi_cooperation(grouped, result["models"], **settings))
            if game == "hanabi" else [],
            "ordered_pairings": [
                {"lineup": list(lineup), **outcome_summary(
                    [row for row in game_rows if tuple(row["lineup"]) == lineup], **settings,
                )}
                for lineup in sorted({tuple(row["lineup"]) for row in game_rows})
            ] if game == "hanabi" else [],
            "forecasts": forecasts,
            "discussion": discussion,
            "operating": operating_report(group_requests),
            "operating_by_model": [
                {"model": model, "role": role, "partner": partner, **operating_report(rows)}
                for (model, role, partner), rows in operating_groups.items()
            ],
            "operating_by_game": [
                {"game_id": game_id, "wall_seconds": games[game_id].get("wall_seconds"),
                 **operating_report(row for row in group_requests if row["game_id"] == game_id)}
                for game_id in sorted(game_ids)
            ],
        }
        if game == "hanabi":
            if any(row.get("partner_history_probe") for row in game_rows):
                summary["partner_history"] = hanabi_history_report(game_rows, group_requests, **settings)
            summary["communication_efficiency"] = list(
                _communication_efficiency(grouped, result["models"], **settings),
            )
            summary["forecast_cases"] = [
                {
                    "game_id": row["game_id"], "deal_id": row["deal_id"],
                    "checkpoint_id": row["checkpoint_id"], "repeat": row.get("repeat", 1),
                    "seat": row["seat"], "model": row["model"],
                    "partner": games[row["game_id"]]["lineup"][1 - row["seat"]],
                    "metric": row["metric"],
                    **{key: row[key] for key in ("target_turn", "history_evidence", "fallback_hint",
                                                 "history_fallback") if key in row},
                    "prediction_available": row.get("probabilities") is not None,
                    "truth_available": row.get("truth") is not None,
                    "fallback_target": bool(row.get("fallback_target")),
                }
                for row in group_requests if row["kind"] == "forecast" and row.get("metric")
            ]
        result["games"].append(summary)
    result["capability_profile"] = _profile(result["games"], result["models"])
    return result


def _profile(games, models):
    profiles = []
    for model in models:
        for game in games:
            entries = {
                name: {"status": "unmeasured"} for name in CAPABILITIES
            }
            game_outcomes = [
                {"role": row["role"], "partner": row["partner"], "faction": row["faction"],
                 **row["candidates"][model]}
                for row in game["outcomes"] if model in row["candidates"]
            ]
            for capability, by_game in CAPABILITIES.items():
                metric = by_game.get(game["game"])
                metrics = {metric, "own_playability"} if metric == "slot_playability" else {metric}
                measures = [row for row in game["forecasts"] if row["model"] == model
                            and row["metric"] in metrics and row["scored_predictions"]]
                if metric == "discussion":
                    measures = [
                        {"role": row["role"], "metric": "deception", "direction": "higher",
                         "unit": "probability fraction", **value}
                        for row in game["discussion"] if row["model"] == model
                        for value in row["deception"] if value.get("paired_beliefs")
                    ]
                elif metric == "compliance":
                    measures = [
                        {"role": row["role"], "partner": row["partner"],
                         "metric": "first_attempt_legality", "unit": "fraction",
                         "direction": "higher", **row["first_attempt_legality"]}
                        for row in game["operating_by_model"]
                        if row["model"] == model and row["first_attempt_legality"]["denominator"]
                    ]
                elif metric == "team_score_and_hints":
                    measures = [
                        row for row in game["communication_efficiency"]
                        if model in (row["left"], row["right"]) and row["paired_cases"]
                    ]
                elif metric == "partner_history_gain":
                    history = game.get("partner_history", {})
                    measures = [
                        {"metric": metric, "unit": history["unit"], "direction": history["direction"],
                         "comparison": history["comparison"], **row}
                        for row in history.get("by_model_partner", ())
                        if row["model"] == model and row["paired_cases"]
                    ]
                elif metric == "matched_outcomes":
                    measures = [
                        {"partner": row["partner"], "unit": "team points", **difference}
                        for row in game["outcomes"] for difference in row["paired_differences"]
                        if model in (difference["left"], difference["right"]) and difference["cases"]
                    ]
                if measures:
                    entries[capability] = {"status": "measured", "results": measures}
            profiles.append({"model": model, "game": game["game"], "outcomes": game_outcomes,
                             "capabilities": entries})
    return profiles
