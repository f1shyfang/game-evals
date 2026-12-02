"""Scores and matched sampling shared by the offline reports."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from math import isfinite
from random import Random
from statistics import mean


def brier(probabilities: Mapping, truth: Mapping, *, multiclass: bool = False) -> float:
    """Use mean binary Brier or the sum across mutually exclusive categories."""
    if not truth or probabilities.keys() != truth.keys():
        raise ValueError("prediction and truth must have the same nonempty targets")
    if any(value not in (0, 1) for value in truth.values()):
        raise ValueError("truth must be binary")
    if any(not isinstance(p, (int, float)) or not isfinite(p) or not 0 <= p <= 1
           for p in probabilities.values()):
        raise ValueError("probabilities must be finite numbers between zero and one")
    errors = [(p - truth[target]) ** 2 for target, p in probabilities.items()]
    if multiclass:
        if sum(truth.values()) != 1 or abs(sum(probabilities.values()) - 1) > 1e-9:
            raise ValueError("multiclass scoring requires a distribution and one true category")
        return sum(errors)
    return mean(errors)


def average(values: Iterable[float]) -> float | None:
    values = list(values)
    return mean(values) if values else None


def calibration_bins(targets):
    """Summarize predicted and observed frequencies over scored binary targets."""
    bins = defaultdict(list)
    for probabilities, truth in targets:
        for target, value in probabilities.items():
            bins[min(int(value * 10), 9)].append((value, truth[target]))
    return [
        {
            "range": [index / 10, (index + 1) / 10],
            "targets": len(bins[index]),
            "mean_prediction": average(p for p, _ in bins[index]),
            "observed_frequency": average(y for _, y in bins[index]),
        }
        for index in sorted(bins)
    ]


def clustered(values: Iterable[tuple[str, float]], *, samples: int, seed: int,
              weight_cases: bool = False) -> dict:
    """Average within each cluster, then resample whole clusters with replacement."""
    if not isinstance(samples, int) or samples < 1:
        raise ValueError("bootstrap samples must be a positive integer")
    clusters = defaultdict(list)
    for key, value in values:
        clusters[key].append(value)
    groups = [clusters[key] for key in sorted(clusters)]
    totals = [(sum(group), len(group)) if weight_cases else (mean(group), 1)
              for group in groups]

    def estimate(selected):
        return sum(total for total, _ in selected) / sum(count for _, count in selected)

    interval = None
    if len(groups) >= 2:
        rng = Random(seed)
        resamples = [estimate(rng.choices(totals, k=len(groups))) for _ in range(samples)]
        interval = [percentile(resamples, 0.025), percentile(resamples, 0.975)]
    return {
        "estimate": estimate(totals) if totals else None,
        "interval_95": interval,
        "clusters": len(groups),
        "cases": sum(map(len, clusters.values())),
    }


def percentile(values: Iterable[float], probability: float) -> float | None:
    values = sorted(values)
    if len(values) < 2:
        return average(values)
    rank = probability * (len(values) - 1)
    lower = int(rank)
    fraction = rank - lower
    return values[lower] + fraction * (values[min(lower + 1, len(values) - 1)] - values[lower])


def matched(left: Mapping, right: Mapping, *, samples: int, seed: int) -> dict:
    """Compare left minus right using pair keys starting with the cluster ID."""
    common = sorted(left.keys() & right.keys())
    result = clustered(
        ((key[0], left[key] - right[key]) for key in common), samples=samples, seed=seed,
    )
    interval = result["interval_95"]
    return {
        **result,
        "left_eligible": len(left),
        "right_eligible": len(right),
        "left_excluded": len(left) - len(common),
        "right_excluded": len(right) - len(common),
        "ordering": "unresolved" if interval is None or interval[0] <= 0 <= interval[1]
        else ("left_higher" if interval[0] > 0 else "right_higher"),
    }


def matched_scheduled(left: Mapping, right: Mapping, *, samples: int, seed: int) -> dict:
    """Count planned observations and compare the available values on shared keys."""
    return {
        "left_scheduled": len(left),
        "right_scheduled": len(right),
        "matched_scheduled_cases": len(left.keys() & right.keys()),
        **matched(
            {key: value for key, value in left.items() if value is not None},
            {key: value for key, value in right.items() if value is not None},
            samples=samples, seed=seed,
        ),
    }


def rate(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator, "denominator": denominator,
        "rate": numerator / denominator if denominator else None,
    }


def index_rows(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError(f"duplicate scoring record: {identity!r}")
        result[identity] = row
    return result
