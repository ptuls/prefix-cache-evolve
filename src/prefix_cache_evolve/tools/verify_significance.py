"""Statistical verification of the headline score gap over seed noise.

The repository headline compares the production incumbent against a named
baseline (TinyLFU-LRU) by a single aggregate combined score. That aggregate
hides whether the observed gap is larger than the run-to-run noise across the
generated workload panel. This tool decomposes the operative validation panel
into paired per-group behavioral scores, then reports the mean paired
difference, a seeded percentile bootstrap confidence interval, and paired
permutation and sign-test p-values.

Pairing unit
------------
The paired unit is one validation ``(workload_family, capacity_blocks, seed)``
group. Both policies replay the *same* generated request stream for each group
(identical panel fingerprint), so the difference isolates policy behavior from
workload noise. The per-unit score is ``workload_base_score([trial])`` under the
configured scoring weights. That single-trial behavioral score is the exact
building block the evaluator aggregates (mean plus a min-seed blend) into the
headline combined score, so a positive, tight interval on these paired
differences is direct evidence that the combined-score lead exceeds seed noise.

The global churn, underfill, fairness, and complexity charges are policy-level
offsets applied once to the combined score, not per-group quantities, so they
are excluded from the paired unit and reported separately as context.

Clustering and pseudo-replication
---------------------------------
The workload generator does not vary every family's request stream with the
seed: several families produce byte-identical per-seed scores, so the
``(family, capacity, seed)`` groups are *not* mutually independent. Treating all
of them as independent units would inflate the effective sample size and
understate the p-value (pseudo-replication). The *primary* verdict is therefore
computed on cluster-mean differences at the workload-family level, which is the
coarsest defensible independent unit. Per-group and family-by-capacity results
are still reported for transparency, alongside a seed-degeneracy diagnostic.
"""

from __future__ import annotations

from pathlib import Path
from statistics import mean
from typing import Callable

import click

from prefix_cache_evolve.artifacts import write_json
from prefix_cache_evolve.evaluators.baselines import BASELINE_REGISTRY
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.contracts import PrefixKVPolicy
from prefix_cache_evolve.evaluators.evaluation import PrefixKVCacheEvaluator
from prefix_cache_evolve.evaluators.verifier import require_single_score_identity
from prefix_cache_evolve.problems.prefix_kv_cache.candidate_panels import (
    load_validated_candidate_factory,
)
from prefix_cache_evolve.problems.prefix_kv_cache.configuration import (
    DEFAULT_CONFIG_PATH,
    load_evaluator_config,
)
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents import (
    build_current_incumbent as build_production_incumbent,
)
from prefix_cache_evolve.tools.artifact_types import (
    ScoreIdentityRecord,
    SignificanceReport,
)
from prefix_cache_evolve.tools.paired_statistics import (
    PairedUnit,
    bootstrap_mean_ci,
    clustered_significance,
    group_score,
    permutation_p_value,
    seed_degeneracy_report,
    sign_test_p_value,
)
from prefix_cache_evolve.tools.paired_statistics import (
    cluster_mean_differences as cluster_mean_differences,
)
from prefix_cache_evolve.tools.significance_report import format_report

_DEFAULT_SPLITS = ("validation",)
_DEFAULT_BASELINE = "tinylfu_lru"
_SCHEMA = "prefix-kv-cache-score-gap-significance-v1"


def _score_map(
    factory: Callable[..., PrefixKVPolicy],
    config: EvaluatorConfig,
    splits: tuple[str, ...],
) -> tuple[dict[tuple[str, str, int, int], float], ScoreIdentityRecord, float]:
    """Return per-group behavioral scores plus panel identity and combined score."""
    result = PrefixKVCacheEvaluator(config, splits=splits)(factory)
    scores = {
        (trial.split, trial.workload, trial.capacity_blocks, trial.seed): group_score(trial, config)
        for trial in result.trials
    }
    identity: ScoreIdentityRecord = {
        "verifier_version": result.verifier_version,
        "evaluation_context_sha256": result.evaluation_context_sha256,
        "panel_sha256": result.panel_sha256,
    }
    return scores, identity, result.combined_score


def run_significance_analysis(
    config_path: Path,
    *,
    candidate_factory: Callable[..., PrefixKVPolicy] = build_production_incumbent,
    candidate_name: str = "production_incumbent",
    baseline_name: str = _DEFAULT_BASELINE,
    request_count: int | None = None,
    seeds: tuple[int, ...] | None = None,
    splits: tuple[str, ...] = _DEFAULT_SPLITS,
    workloads: tuple[str, ...] | None = None,
    confidence: float = 0.95,
    bootstrap_resamples: int = 10000,
    permutation_resamples: int = 10000,
    bootstrap_seed: int = 0,
    permutation_seed: int = 0,
) -> SignificanceReport:
    """Run the paired per-group significance analysis on the validation panel."""
    baseline_factory = BASELINE_REGISTRY.factories(include_reporting=True).get(baseline_name)
    if baseline_factory is None:
        available = ", ".join(sorted(BASELINE_REGISTRY.factories(include_reporting=True)))
        raise ValueError(f"unknown baseline {baseline_name!r}; choose from: {available}")

    config = load_evaluator_config(config_path)
    updates: dict[str, object] = {}
    if request_count is not None:
        updates["request_count"] = request_count
    if seeds is not None:
        updates["seeds"] = seeds
    if workloads is not None:
        for split in splits:
            updates[f"{split}_families"] = workloads
        updates["family_request_multipliers"] = {}
    if updates:
        config = config.with_updates(**updates)

    candidate_scores, candidate_identity, candidate_combined = _score_map(
        candidate_factory, config, splits
    )
    baseline_scores, baseline_identity, baseline_combined = _score_map(
        baseline_factory, config, splits
    )
    identity = require_single_score_identity(
        (candidate_identity, baseline_identity),
        context="score-gap significance analysis",
    )
    shared_keys = sorted(set(candidate_scores) & set(baseline_scores))
    if not shared_keys:
        raise ValueError("candidate and baseline share no evaluation groups")

    units = [
        PairedUnit(
            group=f"{split}/{workload}/capacity_{capacity}/seed_{seed}",
            split=split,
            workload=workload,
            capacity_blocks=capacity,
            seed=seed,
            candidate_score=candidate_scores[key],
            baseline_score=baseline_scores[key],
        )
        for key in shared_keys
        for (split, workload, capacity, seed) in (key,)
    ]
    differences = [unit.difference for unit in units]
    wins = sum(1 for value in differences if value > 1e-12)
    losses = sum(1 for value in differences if value < -1e-12)
    ties = len(differences) - wins - losses
    mean_difference = mean(differences)
    bootstrap = bootstrap_mean_ci(
        differences,
        confidence=confidence,
        resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    permutation = permutation_p_value(
        differences,
        resamples=permutation_resamples,
        seed=permutation_seed,
    )
    sign_test = sign_test_p_value(differences)
    ci_excludes_zero = bool(float(bootstrap["lower"]) > 0.0 or float(bootstrap["upper"]) < 0.0)

    by_workload = clustered_significance(
        units,
        lambda unit: (unit.split, unit.workload),
        label="workload_family",
        confidence=confidence,
        bootstrap_resamples=bootstrap_resamples,
        permutation_resamples=permutation_resamples,
        bootstrap_seed=bootstrap_seed,
        permutation_seed=permutation_seed,
    )
    by_workload_capacity = clustered_significance(
        units,
        lambda unit: (unit.split, unit.workload, unit.capacity_blocks),
        label="workload_family_capacity",
        confidence=confidence,
        bootstrap_resamples=bootstrap_resamples,
        permutation_resamples=permutation_resamples,
        bootstrap_seed=bootstrap_seed,
        permutation_seed=permutation_seed,
    )
    seed_degeneracy = seed_degeneracy_report(units)

    return {
        "schema": _SCHEMA,
        "verifier_version": identity.verifier_version,
        "evaluation_context_sha256": identity.evaluation_context_sha256,
        "panel_sha256": identity.panel_sha256,
        "config": str(config_path),
        "candidate": candidate_name,
        "baseline": baseline_name,
        "splits": list(splits),
        "workloads": list(workloads) if workloads is not None else None,
        "request_count": config.request_count,
        "seeds": list(config.seeds),
        "capacity_blocks": list(config.effective_capacity_blocks()),
        "pairing_unit": "validation (workload_family, capacity_blocks, seed) group",
        "unit_score_definition": (
            "workload_base_score([trial]) under configured scoring weights; the "
            "single-trial behavioral score the evaluator aggregates into the combined "
            "score. Global churn, underfill, fairness, and complexity offsets are excluded."
        ),
        "combined_score_context": {
            "candidate_combined_score": candidate_combined,
            "baseline_combined_score": baseline_combined,
            "combined_score_difference": candidate_combined - baseline_combined,
            "note": (
                "Combined scores here omit the candidate complexity charge "
                "(scoring_fn_complexity=0) and are reported for context only; the "
                "significance statistics use the paired per-group behavioral scores."
            ),
        },
        "paired_unit_count": len(units),
        "candidate_wins": wins,
        "candidate_losses": losses,
        "ties": ties,
        "mean_candidate_score": mean(unit.candidate_score for unit in units),
        "mean_baseline_score": mean(unit.baseline_score for unit in units),
        "mean_difference": mean_difference,
        "primary_clustering": "workload_family",
        "verdict": by_workload["verdict"],
        "seed_degeneracy": seed_degeneracy,
        "clustered": {
            "by_workload_family": by_workload,
            "by_workload_family_capacity": by_workload_capacity,
        },
        "per_group_naive": {
            "note": (
                "Per-group statistics treat every (family, capacity, seed) group as "
                "independent. Because several families are seed-invariant (see "
                "seed_degeneracy), these overstate the effective sample size and are "
                "retained for transparency only; the primary verdict uses the "
                "workload-family clustering."
            ),
            "bootstrap_confidence_interval": bootstrap,
            "confidence_interval_excludes_zero": ci_excludes_zero,
            "permutation_test": permutation,
            "sign_test": sign_test,
        },
        "units": [
            {
                "group": unit.group,
                "split": unit.split,
                "workload": unit.workload,
                "capacity_blocks": unit.capacity_blocks,
                "seed": unit.seed,
                "candidate_score": unit.candidate_score,
                "baseline_score": unit.baseline_score,
                "difference": unit.difference,
            }
            for unit in units
        ],
    }


@click.command()
@click.option(
    "--config",
    type=click.Path(path_type=Path, exists=True, dir_okay=False, readable=True),
    default=DEFAULT_CONFIG_PATH,
    show_default=True,
)
@click.option(
    "--candidate-program",
    type=click.Path(path_type=Path, exists=True, dir_okay=False, readable=True),
    help="Candidate policy source; defaults to the production incumbent.",
)
@click.option(
    "--baseline",
    default=_DEFAULT_BASELINE,
    show_default=True,
    help="Named baseline factory to compare against.",
)
@click.option("--request-count", type=click.IntRange(min=1))
@click.option("--seeds", type=int, multiple=True)
@click.option(
    "--splits", type=click.Choice(("train", "validation", "probe", "hidden")), multiple=True
)
@click.option("--workloads", multiple=True)
@click.option(
    "--confidence", type=click.FloatRange(min=0.5, max=0.999), default=0.95, show_default=True
)
@click.option(
    "--bootstrap-resamples", type=click.IntRange(min=1000), default=10000, show_default=True
)
@click.option(
    "--permutation-resamples", type=click.IntRange(min=1000), default=10000, show_default=True
)
@click.option("--bootstrap-seed", type=int, default=0, show_default=True)
@click.option("--permutation-seed", type=int, default=0, show_default=True)
@click.option("--output", type=click.Path(path_type=Path))
def main(
    config: Path,
    candidate_program: Path | None,
    baseline: str,
    request_count: int | None,
    seeds: tuple[int, ...],
    splits: tuple[str, ...],
    workloads: tuple[str, ...],
    confidence: float,
    bootstrap_resamples: int,
    permutation_resamples: int,
    bootstrap_seed: int,
    permutation_seed: int,
    output: Path | None,
) -> None:
    """Test whether the headline score gap exceeds seed noise."""
    candidate_factory: Callable[..., PrefixKVPolicy] = build_production_incumbent
    candidate_name = "production_incumbent"
    if candidate_program is not None:
        candidate_factory = load_validated_candidate_factory(
            load_evaluator_config(config),
            candidate_program,
        )
        candidate_name = str(candidate_program)
    payload = run_significance_analysis(
        config,
        candidate_factory=candidate_factory,
        candidate_name=candidate_name,
        baseline_name=baseline,
        request_count=request_count,
        seeds=seeds or None,
        splits=splits or _DEFAULT_SPLITS,
        workloads=workloads or None,
        confidence=confidence,
        bootstrap_resamples=bootstrap_resamples,
        permutation_resamples=permutation_resamples,
        bootstrap_seed=bootstrap_seed,
        permutation_seed=permutation_seed,
    )
    output_path = output or Path("artifacts/prefix_kv_cache_score_gap_significance.json")
    write_json(output_path, payload)
    click.echo(format_report(payload))
    click.echo(str(output_path))


if __name__ == "__main__":
    main()
