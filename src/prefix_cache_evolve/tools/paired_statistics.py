"""Compute paired and clustered policy comparisons."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean
from typing import Callable

from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.results import TrialMetrics
from prefix_cache_evolve.evaluators.scoring import workload_base_score
from prefix_cache_evolve.tools.artifact_types import (
    BootstrapConfidenceInterval,
    ClusteredSignificanceResult,
    PermutationTestResult,
    SeedDegeneracyResult,
    SignTestResult,
)


@dataclass(frozen=True, slots=True)
class PairedUnit:
    """One paired per-group behavioral score for candidate and baseline."""

    group: str
    split: str
    workload: str
    capacity_blocks: int
    seed: int
    candidate_score: float
    baseline_score: float

    @property
    def difference(self) -> float:
        """Return the candidate-minus-baseline paired difference."""
        return self.candidate_score - self.baseline_score


def group_score(trial: TrialMetrics, config: EvaluatorConfig) -> float:
    """Return the single-trial behavioral score under configured weights.

    This is the evaluator building block: the combined score averages this
    quantity over a seed group (blended with the per-group seed floor) before
    applying policy-level penalty offsets.
    """
    return workload_base_score(
        [trial],
        token_weight=config.w_avg_tok,
        block_weight=config.w_avg_blk,
        request_tail_weight=config.request_tail_weight,
        worst_window_weight=config.worst_window_weight,
        priority_hit_weight=config.priority_hit_weight,
        wasted_admission_weight=config.wasted_admission_weight,
        admission_utility_weight=config.admission_utility_weight,
        avoidable_eviction_weight=config.avoidable_eviction_weight,
        latency_weight=config.latency_weight,
        latency_cap=config.latency_cap,
        latency_norm=config.latency_norm,
    )


def _quantile(sorted_values: list[float], quantile: float) -> float:
    """Return a linearly interpolated quantile of a pre-sorted sample."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = quantile * (len(sorted_values) - 1)
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(sorted_values) - 1)
    fraction = position - lower_index
    lower = sorted_values[lower_index]
    upper = sorted_values[upper_index]
    return lower + (upper - lower) * fraction


def bootstrap_mean_ci(
    values: list[float],
    *,
    confidence: float = 0.95,
    resamples: int = 10000,
    seed: int = 0,
) -> BootstrapConfidenceInterval:
    """Return a deterministic percentile bootstrap CI for the mean.

    The paired differences are resampled with replacement using a seeded
    ``random.Random`` so the interval is reproducible for fixed inputs.
    """
    if not values:
        raise ValueError("bootstrap requires at least one paired difference")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    if resamples < 1:
        raise ValueError("resamples must be positive")
    count = len(values)
    rng = random.Random(seed)
    means = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(count):
            total += values[rng.randrange(count)]
        means.append(total / count)
    means.sort()
    lower_quantile = (1.0 - confidence) / 2.0
    return {
        "lower": _quantile(means, lower_quantile),
        "upper": _quantile(means, 1.0 - lower_quantile),
        "confidence": confidence,
        "resamples": resamples,
        "seed": seed,
    }


def sign_test_p_value(values: list[float], *, tolerance: float = 1e-12) -> SignTestResult:
    """Return an exact two-sided sign-test p-value for paired differences.

    Zero differences (within ``tolerance``) are dropped as ties. The p-value is
    the exact two-sided binomial tail under a fair coin.
    """
    positives = sum(1 for value in values if value > tolerance)
    negatives = sum(1 for value in values if value < -tolerance)
    effective = positives + negatives
    if effective == 0:
        return {"p_value": 1.0, "positive": 0, "negative": 0, "ties": len(values)}
    extreme = min(positives, negatives)
    tail = 0.0
    for successes in range(0, extreme + 1):
        tail += _binomial_coefficient(effective, successes)
    tail *= 0.5**effective
    p_value = min(1.0, 2.0 * tail)
    return {
        "p_value": p_value,
        "positive": positives,
        "negative": negatives,
        "ties": len(values) - effective,
    }


def _binomial_coefficient(total: int, successes: int) -> float:
    """Return the binomial coefficient as a float."""
    successes = min(successes, total - successes)
    if successes < 0:
        return 0.0
    result = 1.0
    for step in range(1, successes + 1):
        result = result * (total - successes + step) / step
    return result


def permutation_p_value(
    values: list[float],
    *,
    resamples: int = 10000,
    seed: int = 0,
) -> PermutationTestResult:
    """Return a seeded two-sided paired sign-flip permutation p-value.

    Under the paired null, each difference's sign is exchangeable. Random sign
    flips build the null distribution of the mean difference; the p-value counts
    how often the permuted absolute mean reaches the observed absolute mean.
    """
    if not values:
        raise ValueError("permutation test requires at least one paired difference")
    observed = abs(mean(values))
    count = len(values)
    rng = random.Random(seed)
    at_least_as_extreme = 0
    for _ in range(resamples):
        total = 0.0
        for value in values:
            total += value if rng.random() < 0.5 else -value
        if abs(total / count) >= observed - 1e-12:
            at_least_as_extreme += 1
    # Add-one correction keeps the estimate conservative and never reports zero.
    p_value = (at_least_as_extreme + 1) / (resamples + 1)
    return {
        "p_value": p_value,
        "at_least_as_extreme": at_least_as_extreme,
        "resamples": resamples,
        "seed": seed,
    }


def cluster_mean_differences(
    units: list[PairedUnit],
    key: Callable[[PairedUnit], tuple[object, ...]],
) -> dict[tuple[object, ...], float]:
    """Return the mean paired difference within each cluster.

    Collapsing correlated groups (for example the seed-invariant replicates of a
    single workload family) to one mean-difference per cluster is the standard
    cluster-robust correction for pseudo-replication: each returned value is one
    approximately independent observation.
    """
    grouped: dict[tuple[object, ...], list[float]] = defaultdict(list)
    for unit in units:
        grouped[key(unit)].append(unit.difference)
    return {cluster: mean(diffs) for cluster, diffs in grouped.items()}


def clustered_significance(
    units: list[PairedUnit],
    key: Callable[[PairedUnit], tuple[object, ...]],
    *,
    label: str,
    confidence: float,
    bootstrap_resamples: int,
    permutation_resamples: int,
    bootstrap_seed: int,
    permutation_seed: int,
) -> ClusteredSignificanceResult:
    """Return significance statistics on cluster-mean paired differences."""
    cluster_diffs = list(cluster_mean_differences(units, key).values())
    wins = sum(1 for value in cluster_diffs if value > 1e-12)
    losses = sum(1 for value in cluster_diffs if value < -1e-12)
    mean_difference = mean(cluster_diffs)
    bootstrap = bootstrap_mean_ci(
        cluster_diffs,
        confidence=confidence,
        resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    permutation = permutation_p_value(
        cluster_diffs,
        resamples=permutation_resamples,
        seed=permutation_seed,
    )
    sign_test = sign_test_p_value(cluster_diffs)
    ci_excludes_zero = bool(float(bootstrap["lower"]) > 0.0 or float(bootstrap["upper"]) < 0.0)
    return {
        "clustering": label,
        "cluster_count": len(cluster_diffs),
        "cluster_wins": wins,
        "cluster_losses": losses,
        "cluster_ties": len(cluster_diffs) - wins - losses,
        "mean_difference": mean_difference,
        "bootstrap_confidence_interval": bootstrap,
        "confidence_interval_excludes_zero": ci_excludes_zero,
        "permutation_test": permutation,
        "sign_test": sign_test,
        "verdict": _verdict(mean_difference, ci_excludes_zero, float(permutation["p_value"])),
    }


def seed_degeneracy_report(units: list[PairedUnit]) -> SeedDegeneracyResult:
    """Report how many ``(family, capacity)`` cells ignore the seed.

    A cell whose per-seed differences are all identical contributes no
    independent seed replicates, which is why per-group statistics overstate the
    effective sample size.
    """
    cells: dict[tuple[str, int], list[float]] = defaultdict(list)
    for unit in units:
        cells[(unit.workload, unit.capacity_blocks)].append(round(unit.difference, 9))
    invariant = [
        f"{workload}/capacity_{capacity}"
        for (workload, capacity), diffs in cells.items()
        if len(diffs) > 1 and len(set(diffs)) == 1
    ]
    return {
        "cell_count": len(cells),
        "seed_invariant_cell_count": len(invariant),
        "seed_invariant_cells": sorted(invariant),
        "note": (
            "Cells whose per-seed paired differences are identical contribute no "
            "independent seed replicates; per-group statistics therefore overstate "
            "the effective sample size. The primary verdict uses workload-family "
            "clusters to avoid this pseudo-replication."
        ),
    }


def _verdict(mean_difference: float, ci_excludes_zero: bool, permutation_p: float) -> str:
    """Return a compact verdict label for the paired comparison."""
    if not ci_excludes_zero or permutation_p >= 0.05:
        return "inconclusive_within_seed_noise"
    return "candidate_favored" if mean_difference > 0.0 else "baseline_favored"
