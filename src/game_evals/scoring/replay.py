"""Aggregate scored Avalon replay decisions and paired evidence conditions."""

from collections import defaultdict
from itertools import combinations

from ..replay.reader import CLUE_CONDITIONS, CLUE_OMITTED, CLUE_PRESENT
from .metrics import average, brier, calibration_bins, clustered, index_rows, matched
from .replay_budget import budget_coverage, cap_audit, cap_matches, frozen_schedule
from .usage import usage_report

BENCHMARK_MODELS = ("gpt-5-nano", "gpt-5.6-luna", "gpt-6-luna")
PUBLIC_ACTIONS = "actions_only"
WITH_DIALOGUE = "with_dialogue"
CLUE_GAIN_DEFINITION = "clue omitted Brier minus clue present Brier"


def _score_forecast(probabilities, truth):
    if not isinstance(probabilities, dict):
        return None
    if set(probabilities) != set(truth) or any(
        type(value) is not int or not 0 <= value <= 100 for value in probabilities.values()
    ) or sum(probabilities.values()) != 200:
        return None
    return brier({seat: value / 100 for seat, value in probabilities.items()}, truth)


def _case_scores(predictions):
    cases = defaultdict(list)
    for key, score in predictions.items():
        cases[key[:3]].append(score)
    return {key: average(scores) for key, scores in cases.items()}


def _repeat_summary(predictions):
    cases = defaultdict(list)
    for key, score in predictions.items():
        cases[key[:-1]].append(score)
    return {
        "repeated_cases": sum(len(scores) > 1 for scores in cases.values()),
        "mean_within_case_range": average(
            max(scores) - min(scores) for scores in cases.values() if len(scores) > 1
        ),
    }


def _forecast_usage(rows, scored_predictions):
    usage = usage_report(rows)
    requests_without_complete_cost = usage["requests"] - usage["requests_with_complete_cost"]
    usage.update({
        "requests_without_attempts": usage["requests"] - usage["requests_with_attempts"],
        "requests_without_complete_cost": requests_without_complete_cost,
        "attempts_without_recorded_cost": usage["attempts"] - usage["cost_usd_attempts_reported"],
        "cost_usd_per_scored_prediction_denominator": scored_predictions,
        "cost_usd_per_scored_prediction": (
            usage["cost_usd"] / scored_predictions
            if scored_predictions and not requests_without_complete_cost else None
        ),
    })
    usage["metric_metadata"]["cost_usd_per_scored_prediction"] = {
        "unit": "USD per scored prediction", "direction": "lower",
        "definition": (
            "Recorded attempt costs across all eligible requests, including retries and failed "
            "predictions, divided by the number of predictions scored. Requires at least one "
            "attempt per eligible request and a recorded cost for every attempt."
        ),
    }
    return usage


def _usage_by_game(rows, scores):
    rows_by_game = defaultdict(list)
    scored_by_game = defaultdict(int)
    for key, row in rows.items():
        rows_by_game[key[0]].append(row)
        scored_by_game[key[0]] += key in scores
    return [
        {
            "game_id": game,
            "eligible_predictions": len(game_rows),
            "scored_predictions": scored_by_game[game],
            "missing_predictions": len(game_rows) - scored_by_game[game],
            "usage": _forecast_usage(game_rows, scored_by_game[game]),
        }
        for game, game_rows in sorted(rows_by_game.items())
    ]


def _condition_report(rows, scores, *, samples, seed):
    paired_baselines = defaultdict(dict)
    targets = []
    for key, score in scores.items():
        row = rows[key]
        truth = row["truth"]
        targets.append(({seat: p / 100 for seat, p in row["probabilities"].items()}, truth))
        paired_baselines["uniform"][key] = brier(dict.fromkeys(truth, 0.4), truth)
        if row.get("quest_probabilities") is not None:
            paired_baselines["quest_constraints"][key] = brier(row["quest_probabilities"], truth)
    cases = _case_scores(scores)
    return {
        "eligible_predictions": len(rows), "scored_predictions": len(scores),
        "missing_predictions": len(rows) - len(scores),
        "eligible_cases": len({key[:3] for key in rows}),
        "eligible_games": len({key[0] for key in rows}),
        "brier": clustered(
            ((key[0], score) for key, score in cases.items()), samples=samples, seed=seed,
        ),
        "baselines": {
            name: {
                "brier": clustered(
                    ((key[0], score) for key, score in _case_scores(baseline).items()),
                    samples=samples, seed=seed,
                ),
                "skill": _paired_repeats(baseline, scores, samples=samples, seed=seed),
            }
            for name, baseline in [(name, paired_baselines[name])
                                   for name in ("uniform", "quest_constraints")]
        },
        "calibration": calibration_bins(targets),
        "repeat_variation": _repeat_summary(scores),
        "usage": _forecast_usage(rows.values(), len(scores)),
        "usage_by_game": _usage_by_game(rows, scores),
    }


def _paired_repeats(left, right, *, samples, seed, scheduled=None):
    common = left.keys() & right.keys()
    left_cases = len(_case_scores(left))
    right_cases = len(_case_scores(right))
    result = matched(
        _case_scores({key: left[key] for key in common}),
        _case_scores({key: right[key] for key in common}),
        samples=samples, seed=seed,
    )
    return {
        **result,
        "left_eligible": left_cases,
        "right_eligible": right_cases,
        "left_excluded": left_cases - result["cases"],
        "right_excluded": right_cases - result["cases"],
        "scheduled_predictions": list(scheduled) if scheduled is not None else [len(left), len(right)],
        "paired_predictions": len(common),
        "left_predictions_excluded": len(left) - len(common),
        "right_predictions_excluded": len(right) - len(common),
    }


def _clue_report(model, groups, scores, *, samples, seed):
    conditions = {}
    for condition in CLUE_CONDITIONS:
        rows = groups[model, condition]
        scored = scores.get((model, condition), {})
        conditions[condition] = {
            **_condition_report(rows, scored, samples=samples, seed=seed),
            "scored_games": len({key[0] for key in scored}),
            "scored_cases": len(_case_scores(scored)),
        }

    scheduled = [groups[model, condition] for condition in CLUE_CONDITIONS]
    eligible = scheduled[0].keys() | scheduled[1].keys()
    omitted = scores.get((model, CLUE_OMITTED), {})
    present = scores.get((model, CLUE_PRESENT), {})
    paired = omitted.keys() & present.keys()
    gain = _paired_repeats(
        omitted, present, samples=samples, seed=seed, scheduled=map(len, scheduled),
    )
    conditions["earlier_evidence_gain"] = {
        **gain,
        "direction": "higher",
        "left": CLUE_OMITTED,
        "right": CLUE_PRESENT,
        "eligible_predictions": len(eligible),
        "eligible_cases": len({key[:3] for key in eligible}),
        "eligible_games": len({key[0] for key in eligible}),
        "unpaired_predictions": len(eligible - paired),
        "paired_brier": {
            condition: clustered(
                ((key[0], score) for key, score in _case_scores(
                    {key: scored[key] for key in paired}
                ).items()), samples=samples, seed=seed,
            )["estimate"]
            for condition, scored in ((CLUE_OMITTED, omitted), (CLUE_PRESENT, present))
        },
    }
    return conditions


def _repeat_rankings(scores, groups, models, *, samples, seed):
    by_model = {model: scores.get((model, WITH_DIALOGUE), {}) for model in models}
    common = set.intersection(*(set(values) for values in by_model.values())) if models else set()
    expected_repeats = sorted({
        key[3] for model in models for key in groups.get((model, WITH_DIALOGUE), {})
    })
    cases_by_repeat = {repeat: {key[:3] for key in common if key[3] == repeat}
                       for repeat in expected_repeats}
    common_cases = set.intersection(*cases_by_repeat.values()) if cases_by_repeat else set()
    repeats = []
    for repeat in expected_repeats:
        estimates = {
            model: clustered(((key[0], values[(*key, repeat)]) for key in common_cases),
                             samples=samples, seed=seed)["estimate"]
            for model, values in by_model.items()
        }
        ranks = sorted({round(value, 12) for value in estimates.values() if value is not None})
        repeats.append({
            "repeat": repeat, "with_dialogue_brier": estimates,
            "ordering": [
                [model for model in models
                 if estimates[model] is not None and round(estimates[model], 12) == value]
                for value in ranks
            ],
        })
    return {
        "cases": len(common_cases),
        "games": len({key[0] for key in common_cases}),
        "repeats": repeats,
        "ordering_changed": any(
            row["ordering"] != repeats[0]["ordering"] for row in repeats[1:]
        ) if common_cases and len(repeats) >= 2 else None,
    }


def _budget_results(scheduled, groups, scores, models, conditions, *, samples, seed):
    expected = defaultdict(set)
    for model, condition, *case in scheduled:
        expected[model, condition].add(tuple(case))
    coverage = {model: {} for model in models}
    matched_cases = {}
    for condition in conditions:
        by_model = {model: scores.get((model, condition), {}) for model in models}
        common = set.intersection(*(set(values) for values in by_model.values())) if models else set()
        eligible = set().union(*(expected[model, condition] for model in models))
        estimates = {}
        for model, values in by_model.items():
            coverage[model][condition] = budget_coverage(
                expected[model, condition], groups[model, condition], values,
            )
            paired = _case_scores({key: values[key] for key in sorted(common)})
            estimates[model] = clustered(
                ((key[0], value) for key, value in paired.items()), samples=samples, seed=seed,
            )
        matched_cases[condition] = {
            "scheduled_predictions": len(eligible),
            "matched_predictions": len(common),
            "unmatched_predictions": len(eligible - common),
            "matched_cases": len({key[:3] for key in common}),
            "matched_games": len({key[0] for key in common}),
            "brier_by_model": estimates,
        }
    return coverage, matched_cases


def replay_report(records, *, models=BENCHMARK_MODELS, split="held_out",
                  samples=2000, seed=0, snapshot=None):
    """Build Avalon probability tables and paired 95% whole-game intervals."""
    models = tuple(models)
    if len(set(models)) != len(models):
        raise ValueError("model IDs must be unique")
    selected = [row for row in records
                if row["split"] == split and (snapshot is not None or row["model"] in models)]
    schedule_identity = index_rows(
        selected, lambda row: (row["model"], row["condition"], row["game_id"],
                               row["seat"], row["checkpoint_id"], row["repeat"]),
    )
    cap = snapshot.get("max_output_tokens") if snapshot is not None else None
    scheduled = frozen_schedule(snapshot, models) if cap is not None else None
    truth_by_case = {}
    groups = defaultdict(dict)
    for (model, condition, *key), row in schedule_identity.items():
        if model not in models or (scheduled is not None and (model, condition, *key) not in scheduled):
            continue
        truth = row["truth"]
        if len(truth) != 5 or any(y not in (0, 1) for y in truth.values()) or sum(truth.values()) != 2:
            raise ValueError("an Avalon replay key must identify two spies among five targets")
        if tuple(key[:3]) in truth_by_case and truth_by_case[tuple(key[:3])] != truth:
            raise ValueError("matched replay records disagree on ground truth")
        truth_by_case[tuple(key[:3])] = truth
        groups[model, condition][tuple(key)] = row
    scores = defaultdict(dict)
    for group, rows in groups.items():
        for case, row in rows.items():
            if cap is not None and not (
                row["request_status"] == "completed" and row["attempts"] and cap_matches(row)
            ):
                continue
            score = _score_forecast(row.get("probabilities"), row["truth"])
            if score is not None:
                scores[group][case] = score
    has_clue_pairs = (bool(snapshot.get("clue_pairs")) if scheduled is not None
                      else any(condition in CLUE_CONDITIONS for _, condition in groups))
    by_model = {}
    for model in models:
        by_model[model] = {
            condition: _condition_report(
                groups[model, condition], scores.get((model, condition), {}),
                samples=samples, seed=seed,
            )
            for condition in (PUBLIC_ACTIONS, WITH_DIALOGUE)
        }
        by_model[model]["dialogue_gain"] = _paired_repeats(
            scores.get((model, PUBLIC_ACTIONS), {}), scores.get((model, WITH_DIALOGUE), {}),
            samples=samples, seed=seed,
            scheduled=(len(groups[model, PUBLIC_ACTIONS]), len(groups[model, WITH_DIALOGUE])),
        )
        if has_clue_pairs:
            by_model[model].update(_clue_report(model, groups, scores, samples=samples, seed=seed))
    report = {
        "split": split, "unit": "mean binary Brier", "direction": "lower",
        "dialogue_gain_definition": "actions-only Brier minus with-dialogue Brier",
        **({"earlier_evidence_gain_definition": CLUE_GAIN_DEFINITION} if has_clue_pairs else {}),
        "bootstrap": {"unit": "game", "samples": samples, "seed": seed},
        "models": by_model,
        "development_repeat_rankings": _repeat_rankings(
            scores, groups, models, samples=samples, seed=seed,
        )
        if split == "development" else None,
        "with_dialogue_differences": [
            {
                "left": left, "right": right, "comparison": "left minus right",
                **_paired_repeats(
                    scores.get((left, WITH_DIALOGUE), {}), scores.get((right, WITH_DIALOGUE), {}),
                    samples=samples, seed=seed,
                    scheduled=(len(groups[left, WITH_DIALOGUE]), len(groups[right, WITH_DIALOGUE])),
                ),
            }
            for left, right in combinations(models, 2)
        ],
    }
    if snapshot is not None:
        budget = {
            "condition": "legacy_uncapped" if cap is None else "per_attempt_output_token_cap",
            "max_output_tokens": cap,
            "cap_definition": "Output-token ceiling on each provider request, including each retry.",
            "usage_definition": (
                "Recorded tokens and cost summed across all saved attempts, including retries and "
                "failures. Totals may be partial."
            ),
            "cap_verification": cap_audit(
                schedule_identity, expected_requests=snapshot.get("request_count", len(schedule_identity)),
            ),
            "usage": _forecast_usage(schedule_identity.values(), sum(map(len, scores.values()))),
        }
        if scheduled is not None:
            conditions = (PUBLIC_ACTIONS, WITH_DIALOGUE, *(CLUE_CONDITIONS if has_clue_pairs else ()))
            coverage, matching = _budget_results(
                scheduled, groups, scores, models, conditions, samples=samples, seed=seed,
            )
            budget["matched_cases_definition"] = (
                "Within each evidence condition, models share the same scored game, seat, checkpoint, "
                "and repeat. Brier scores average shared repeats within each case."
            )
            budget["coverage_by_model"] = coverage
            budget["matched_cases"] = matching
            budget["unexpected_saved_predictions"] = len(schedule_identity.keys() - scheduled)
        report["budget"] = budget
    return report
