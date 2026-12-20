"""Test whether admission-side regret dominates eviction-side regret."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Callable, Iterable

import click

from prefix_cache_evolve.artifacts import write_json
from prefix_cache_evolve.evaluators.baselines import (
    baseline_cost_aware_lru,
    baseline_lfu_blocks,
    baseline_lru_blocks,
    baseline_no_cache,
    baseline_oracle_future_reuse,
    baseline_tinylfu_lru,
    baseline_vllm_apc,
)
from prefix_cache_evolve.evaluators.contracts import PrefixKVPolicy
from prefix_cache_evolve.evaluators.evaluation import PrefixKVCacheEvaluator
from prefix_cache_evolve.evaluators.results import (
    TrialMetrics,
)
from prefix_cache_evolve.evaluators.verifier import (
    require_single_score_identity,
)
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
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents import (
    build_discovery_incumbent as build_incumbent,
)
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents import (
    incumbent_record,
)
from prefix_cache_evolve.problems.prefix_kv_cache.seeds.structured_recurrence import (
    build_candidate as build_structured_recurrence,
)
from prefix_cache_evolve.problems.prefix_kv_cache.seeds.structured_seed import (
    build_candidate as build_structured_seed,
)
from prefix_cache_evolve.tools.artifact_types import ArtifactRecord
from prefix_cache_evolve.tools.regret_effects import (
    _CAUSAL_CELLS,
    _causal_effects,
    _causal_group_key,
    _causal_trial_outcomes,
    _shadow_trial_row,
    _summarize_causal_groups,
    _summarize_shadow_groups,
)
from prefix_cache_evolve.tools.regret_reports import (
    _write_admission_eviction_matrix_markdown,
    _write_causal_component_markdown,
    _write_markdown,
    _write_shadow_price_markdown,
)
from prefix_cache_evolve.tools.regret_reports import (
    _write_admission_policy_markdown as _write_admission_policy_markdown,
)

_DEFAULT_SPLITS = ("train", "validation", "probe", "hidden")
build_compact_seed = incumbent_record("historical_compact_20260607").load_factory()


@dataclass(frozen=True, slots=True)
class AdmissionPolicySpec:
    """One distinct admission rule used in controlled policy crosses."""

    name: str
    factory: Callable[..., PrefixKVPolicy]
    aliases: tuple[str, ...] = ()
    reporting_only: bool = False


@dataclass(frozen=True, slots=True)
class EvictionPolicySpec:
    """One eviction rule crossed with every distinct admission rule."""

    name: str
    factory: Callable[..., PrefixKVPolicy]
    reporting_only: bool = False


ADMISSION_POLICY_SPECS = (
    AdmissionPolicySpec("reject_all", baseline_no_cache, aliases=("no_cache",)),
    AdmissionPolicySpec(
        "admit_all",
        baseline_lru_blocks,
        aliases=(
            "lru",
            "sglang_radix_attention",
            "lfu",
            "depth_prefer_shallow",
            "recompute_greedy",
            "cost_aware_lru",
            "prefix_fanout",
            "prefix_anchor",
            "tenant_fair_lru",
            "future_reuse_heuristic",
            "initial_hybrid",
        ),
    ),
    AdmissionPolicySpec("full_blocks_only", baseline_vllm_apc, aliases=("vllm_apc",)),
    AdmissionPolicySpec("tinylfu", baseline_tinylfu_lru, aliases=("tinylfu_lru",)),
    AdmissionPolicySpec("compact_seed", build_compact_seed),
    AdmissionPolicySpec("structured_seed", build_structured_seed),
    AdmissionPolicySpec("structured_recurrence", build_structured_recurrence),
    AdmissionPolicySpec("pressure_aware_incumbent", build_incumbent),
    AdmissionPolicySpec(
        "oracle_future_reuse",
        baseline_oracle_future_reuse,
        reporting_only=True,
    ),
)

EVICTION_POLICY_SPECS = (
    EvictionPolicySpec("lru", baseline_lru_blocks),
    EvictionPolicySpec("lfu", baseline_lfu_blocks),
    EvictionPolicySpec("cost_aware_lru", baseline_cost_aware_lru),
    EvictionPolicySpec("incumbent_value_aware", build_incumbent),
    EvictionPolicySpec(
        "oracle_next_use",
        baseline_oracle_future_reuse,
        reporting_only=True,
    ),
)


def _trial_row(trial: TrialMetrics) -> ArtifactRecord:
    """Return the regret decomposition for one workload-capacity-seed group."""
    admission_regret = (
        trial.avoidable_admission_regret_tokens + trial.avoidable_rejection_regret_tokens
    )
    eviction_regret = trial.value_weighted_avoidable_eviction_regret_tokens
    total_regret = admission_regret + eviction_regret
    admission_regret_per_decision = admission_regret / max(1, trial.admission_score_count)
    eviction_regret_per_decision = eviction_regret / max(1, trial.eviction_count)
    return {
        "group": (
            f"{trial.split}/{trial.workload}/capacity_{trial.capacity_blocks}/seed_{trial.seed}"
        ),
        "split": trial.split,
        "workload": trial.workload,
        "capacity_blocks": trial.capacity_blocks,
        "seed": trial.seed,
        "invalid": trial.invalid,
        "invalid_reason": trial.invalid_reason,
        "block_hit_rate": trial.block_hit_rate,
        "token_hit_rate": trial.token_hit_rate,
        "prefill_tokens_saved": trial.prefill_tokens_saved,
        "p95_latency_proxy": trial.p95_latency_proxy,
        "admission_score_count": trial.admission_score_count,
        "admission_count": trial.admission_count,
        "admission_rejection_count": trial.admission_rejection_count,
        "eviction_count": trial.eviction_count,
        "avoidable_admission_count": trial.avoidable_admission_count,
        "avoidable_admission_regret_tokens": trial.avoidable_admission_regret_tokens,
        "avoidable_rejection_count": trial.avoidable_rejection_count,
        "avoidable_rejection_regret_tokens": trial.avoidable_rejection_regret_tokens,
        "value_weighted_avoidable_eviction_count": (trial.value_weighted_avoidable_eviction_count),
        "value_weighted_avoidable_eviction_regret_tokens": eviction_regret,
        "admission_side_regret_tokens": admission_regret,
        "eviction_side_regret_tokens": eviction_regret,
        "total_regret_tokens": total_regret,
        "admission_regret_share": admission_regret / total_regret if total_regret else 0.0,
        "admission_regret_tokens_per_decision": admission_regret_per_decision,
        "eviction_regret_tokens_per_decision": eviction_regret_per_decision,
        "admission_minus_eviction_regret_tokens": admission_regret - eviction_regret,
        "admission_dominates": admission_regret > eviction_regret,
        "decision_normalized_admission_dominates": (
            admission_regret_per_decision > eviction_regret_per_decision
        ),
    }


def _summarize_groups(groups: Iterable[ArtifactRecord]) -> ArtifactRecord:
    """Summarize strict admission dominance over valid regretful groups."""
    groups = list(groups)
    valid = [group for group in groups if not group["invalid"]]
    invalid = [group for group in groups if group["invalid"]]
    regretful = [group for group in valid if float(group["total_regret_tokens"]) > 0.0]
    zero_regret = [group for group in valid if float(group["total_regret_tokens"]) == 0.0]
    admission_dominant = [group for group in regretful if group["admission_dominates"]]
    decision_normalized_admission_dominant = [
        group for group in regretful if group["decision_normalized_admission_dominates"]
    ]
    eviction_dominant = [
        group
        for group in regretful
        if float(group["admission_side_regret_tokens"])
        < float(group["eviction_side_regret_tokens"])
    ]
    tied = [
        group
        for group in regretful
        if float(group["admission_side_regret_tokens"])
        == float(group["eviction_side_regret_tokens"])
    ]
    admission_regret = sum(float(group["admission_side_regret_tokens"]) for group in valid)
    eviction_regret = sum(float(group["eviction_side_regret_tokens"]) for group in valid)
    admission_decisions = sum(int(group["admission_score_count"]) for group in valid)
    eviction_decisions = sum(int(group["eviction_count"]) for group in valid)
    total_regret = admission_regret + eviction_regret
    margins = [float(group["admission_minus_eviction_regret_tokens"]) for group in regretful]
    mean_token_hit_rate = (
        sum(float(group["token_hit_rate"]) for group in valid) / len(valid) if valid else 0.0
    )
    mean_block_hit_rate = (
        sum(float(group["block_hit_rate"]) for group in valid) / len(valid) if valid else 0.0
    )
    mean_p95_latency = (
        sum(float(group["p95_latency_proxy"]) for group in valid) / len(valid) if valid else 0.0
    )
    uniform = bool(regretful) and len(admission_dominant) == len(regretful) and not invalid
    if invalid:
        verdict = "inconclusive_invalid_groups"
    elif not regretful:
        verdict = "inconclusive_no_regret"
    elif uniform:
        verdict = "supported"
    else:
        verdict = "falsified"
    return {
        "verdict": verdict,
        "group_count": len(groups),
        "valid_group_count": len(valid),
        "invalid_group_count": len(invalid),
        "regretful_group_count": len(regretful),
        "zero_regret_group_count": len(zero_regret),
        "admission_dominant_group_count": len(admission_dominant),
        "eviction_dominant_group_count": len(eviction_dominant),
        "tied_regretful_group_count": len(tied),
        "admission_dominance_rate": (
            len(admission_dominant) / len(regretful) if regretful else 0.0
        ),
        "decision_normalized_admission_dominant_group_count": len(
            decision_normalized_admission_dominant
        ),
        "decision_normalized_admission_dominance_rate": (
            len(decision_normalized_admission_dominant) / len(regretful) if regretful else 0.0
        ),
        "uniform_admission_dominance": uniform,
        "mean_token_hit_rate": mean_token_hit_rate,
        "mean_block_hit_rate": mean_block_hit_rate,
        "total_prefill_tokens_saved": sum(float(group["prefill_tokens_saved"]) for group in valid),
        "mean_p95_latency_proxy": mean_p95_latency,
        "aggregate_admission_decision_count": admission_decisions,
        "aggregate_eviction_decision_count": eviction_decisions,
        "aggregate_admission_side_regret_tokens": admission_regret,
        "aggregate_eviction_side_regret_tokens": eviction_regret,
        "aggregate_admission_regret_tokens_per_decision": (
            admission_regret / admission_decisions if admission_decisions else 0.0
        ),
        "aggregate_eviction_regret_tokens_per_decision": (
            eviction_regret / eviction_decisions if eviction_decisions else 0.0
        ),
        "aggregate_admission_regret_share": (
            admission_regret / total_regret if total_regret else 0.0
        ),
        "aggregate_admission_minus_eviction_regret_tokens": (admission_regret - eviction_regret),
        "median_group_admission_minus_eviction_regret_tokens": (
            median(margins) if margins else 0.0
        ),
    }


def _group_summaries(
    groups: list[ArtifactRecord],
    key_fn: Callable[[ArtifactRecord], str],
) -> dict[str, ArtifactRecord]:
    """Summarize groups under stable labels."""
    grouped: dict[str, list[ArtifactRecord]] = {}
    for group in groups:
        grouped.setdefault(key_fn(group), []).append(group)
    return {key: _summarize_groups(values) for key, values in sorted(grouped.items())}


def run_analysis(
    config_path: Path,
    *,
    request_count: int | None = None,
    seeds: tuple[int, ...] | None = None,
    splits: tuple[str, ...] = _DEFAULT_SPLITS,
    workloads: tuple[str, ...] | None = None,
    factory: Callable[..., PrefixKVPolicy] = build_incumbent,
    policy_name: str = "pressure_aware_incumbent",
    fixed_admission_factory: Callable[..., PrefixKVPolicy] | None = None,
    expose_future_reuse: bool = False,
) -> ArtifactRecord:
    """Run the local-oracle regret audit over workload-capacity-seed groups."""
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

    result = PrefixKVCacheEvaluator(
        config,
        splits=splits,
        fixed_admission_factory=fixed_admission_factory,
        expose_future_reuse=expose_future_reuse,
    )(factory)
    groups = [
        {
            "verifier_version": result.verifier_version,
            "evaluation_context_sha256": result.evaluation_context_sha256,
            "panel_sha256": result.panel_sha256,
            **_trial_row(trial),
        }
        for trial in result.trials
    ]
    return {
        "schema": "prefix-kv-cache-admission-eviction-regret-audit-v1",
        "verifier_version": result.verifier_version,
        "evaluation_context_sha256": result.evaluation_context_sha256,
        "panel_sha256": result.panel_sha256,
        "config": str(config_path),
        "policy": policy_name,
        "request_count": config.request_count,
        "seeds": list(config.seeds),
        "capacity_blocks": list(config.effective_capacity_blocks()),
        "splits": list(splits),
        "workloads": list(workloads) if workloads is not None else None,
        "falsification_rule": (
            "The universal claim passes only when admission-side regret is strictly greater "
            "than eviction-side regret in every valid group with nonzero regret."
        ),
        "value_definition": (
            "The future-value surrogate upper bound equals block token count multiplied by "
            "remaining request occurrences after the current request."
        ),
        "summary": _summarize_groups(groups),
        "by_split": _group_summaries(groups, lambda group: str(group["split"])),
        "by_workload": _group_summaries(
            groups,
            lambda group: f"{group['split']}/{group['workload']}",
        ),
        "groups": groups,
    }


def run_shadow_price_analysis(
    config_path: Path,
    *,
    request_count: int | None = None,
    seeds: tuple[int, ...] | None = None,
    splits: tuple[str, ...] = _DEFAULT_SPLITS,
    workloads: tuple[str, ...] | None = None,
    capacity_blocks: tuple[int, ...] | None = None,
    factory: Callable[..., PrefixKVPolicy] = build_incumbent,
    policy_name: str = "pressure_aware_incumbent",
) -> ArtifactRecord:
    """Measure oracle and policy-implied admission shadow-price trajectories."""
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
    if capacity_blocks is not None:
        updates["capacity_blocks"] = capacity_blocks[0]
        updates["capacity_sweep_blocks"] = capacity_blocks
    if updates:
        config = config.with_updates(**updates)

    result = PrefixKVCacheEvaluator(
        config,
        splits=splits,
        record_admission_diagnostics=True,
    )(factory)
    groups = [
        {
            "verifier_version": result.verifier_version,
            "evaluation_context_sha256": result.evaluation_context_sha256,
            "panel_sha256": result.panel_sha256,
            **_shadow_trial_row(trial),
        }
        for trial in result.trials
    ]
    summary_groups = [
        {key: value for key, value in group.items() if key != "trajectory"} for group in groups
    ]
    return {
        "schema": "prefix-kv-cache-shadow-price-tracking-v1",
        "verifier_version": result.verifier_version,
        "evaluation_context_sha256": result.evaluation_context_sha256,
        "panel_sha256": result.panel_sha256,
        "config": str(config_path),
        "policy": policy_name,
        "request_count": config.request_count,
        "seeds": list(config.seeds),
        "capacity_blocks": list(config.effective_capacity_blocks()),
        "block_size_tokens": config.block_size_tokens,
        "splits": list(splits),
        "workloads": list(workloads) if workloads is not None else None,
        "calibration": (
            "Per replay, fit nonnegative beta with no intercept so beta times policy "
            "admission score estimates oracle surplus density (F-mu)/w. The implied policy "
            "shadow price is F/w-beta*score; the oracle shadow price is mu/w."
        ),
        "capacity_weight": (
            "w is one physical cache slot, represented in token units by block_size_tokens; "
            "partial terminal blocks still consume one slot."
        ),
        "falsification_rule": (
            "The tracking-bandwidth claim passes only if every regretful group with "
            "measurable shadow-price movement places more admission regret in the fastest "
            "change quartile than that quartile's decision share."
        ),
        "summary": _summarize_shadow_groups(summary_groups),
        "by_workload": {
            workload: _summarize_shadow_groups(
                [
                    group
                    for group in summary_groups
                    if f"{group['split']}/{group['workload']}" == workload
                ]
            )
            for workload in sorted(
                {f"{group['split']}/{group['workload']}" for group in summary_groups}
            )
        },
        "by_capacity": {
            str(capacity): _summarize_shadow_groups(
                [group for group in summary_groups if int(group["capacity_blocks"]) == capacity]
            )
            for capacity in sorted({int(group["capacity_blocks"]) for group in summary_groups})
        },
        "groups": groups,
    }


def run_causal_component_factorial(
    config_path: Path,
    *,
    request_count: int | None = None,
    seeds: tuple[int, ...] | None = None,
    splits: tuple[str, ...] = _DEFAULT_SPLITS,
    workloads: tuple[str, ...] | None = None,
    capacity_blocks: tuple[int, ...] | None = None,
    factory: Callable[..., PrefixKVPolicy] = build_production_incumbent,
    policy_name: str = "production_incumbent",
) -> ArtifactRecord:
    """Run incumbent/oracle admission-by-eviction crossed replays."""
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
    if capacity_blocks is not None:
        updates["capacity_blocks"] = capacity_blocks[0]
        updates["capacity_sweep_blocks"] = capacity_blocks
    if updates:
        config = config.with_updates(**updates)

    cell_trials: dict[str, dict[tuple[str, str, int, int], TrialMetrics]] = {}
    cell_identities: dict[str, dict[str, str]] = {}
    for cell, (oracle_admission, oracle_eviction) in _CAUSAL_CELLS.items():
        result = PrefixKVCacheEvaluator(
            config,
            splits=splits,
            oracle_admission=oracle_admission,
            oracle_eviction=oracle_eviction,
        )(factory)
        cell_identities[cell] = {
            "verifier_version": result.verifier_version,
            "evaluation_context_sha256": result.evaluation_context_sha256,
            "panel_sha256": result.panel_sha256,
        }
        cell_trials[cell] = {_causal_group_key(trial): trial for trial in result.trials}
    identity = require_single_score_identity(
        cell_identities.values(),
        context="causal component replay",
    )

    common_keys = set.intersection(*(set(trials) for trials in cell_trials.values()))
    groups = []
    for key in sorted(common_keys):
        outcomes = {
            cell: _causal_trial_outcomes(trials[key], config)
            for cell, trials in cell_trials.items()
        }
        cells: dict[str, ArtifactRecord] = {
            cell: {**cell_identities[cell], **outcome} for cell, outcome in outcomes.items()
        }
        incumbent_trial = cell_trials["II"][key]
        admission_regret = (
            incumbent_trial.avoidable_admission_regret_tokens
            + incumbent_trial.avoidable_rejection_regret_tokens
        )
        eviction_regret = incumbent_trial.value_weighted_avoidable_eviction_regret_tokens
        groups.append(
            {
                "verifier_version": identity.verifier_version,
                "evaluation_context_sha256": identity.evaluation_context_sha256,
                "panel_sha256": identity.panel_sha256,
                "group": (f"{key[0]}/{key[1]}/capacity_{key[2]}/seed_{key[3]}"),
                "split": key[0],
                "workload": key[1],
                "capacity_blocks": key[2],
                "seed": key[3],
                "audit_admission_regret_tokens": admission_regret,
                "audit_eviction_regret_tokens": eviction_regret,
                "audit_eviction_dominant": eviction_regret > admission_regret,
                "cells": cells,
                "effects": _causal_effects(outcomes),
            }
        )

    audit_eviction_dominant = [group for group in groups if group["audit_eviction_dominant"]]
    return {
        "schema": "prefix-kv-cache-causal-component-factorial-v1",
        "verifier_version": identity.verifier_version,
        "evaluation_context_sha256": identity.evaluation_context_sha256,
        "panel_sha256": identity.panel_sha256,
        "config": str(config_path),
        "policy": policy_name,
        "request_count": config.request_count,
        "seeds": list(config.seeds),
        "capacity_blocks": list(config.effective_capacity_blocks()),
        "splits": list(splits),
        "workloads": list(workloads) if workloads is not None else None,
        "primary_outcome": "group_score",
        "group_score_definition": (
            "Single-trial evaluator behavioral score with configured hit, tail, "
            "admission-waste, utility, latency, churn, underfill, and applicable fairness "
            "terms; future-aware avoidable-eviction and shared complexity charges are omitted."
        ),
        "oracle_definition": (
            "Oracle admission accepts iff future occurrence value F exceeds the "
            "cheapest legal displacement value mu. Oracle eviction selects the legal "
            "leaf with minimum F, breaking ties by furthest next use. Incumbent score "
            "functions still execute so only the selected action rule is intervened on."
        ),
        "summary": _summarize_causal_groups(groups),
        "audit_eviction_dominant_summary": _summarize_causal_groups(audit_eviction_dominant),
        "by_split": {
            split: _summarize_causal_groups([group for group in groups if group["split"] == split])
            for split in sorted({str(group["split"]) for group in groups})
        },
        "by_workload": {
            workload: _summarize_causal_groups(
                [group for group in groups if f"{group['split']}/{group['workload']}" == workload]
            )
            for workload in sorted({f"{group['split']}/{group['workload']}" for group in groups})
        },
        "groups": groups,
    }


def run_admission_policy_sweep(
    config_path: Path,
    *,
    request_count: int | None = None,
    seeds: tuple[int, ...] | None = None,
    splits: tuple[str, ...] = _DEFAULT_SPLITS,
    workloads: tuple[str, ...] | None = None,
    policy_specs: tuple[AdmissionPolicySpec, ...] = ADMISSION_POLICY_SPECS,
) -> ArtifactRecord:
    """Evaluate every distinct admission rule with fixed LRU eviction."""
    policies: dict[str, ArtifactRecord] = {}
    for specification in policy_specs:
        analysis = run_analysis(
            config_path,
            request_count=request_count,
            seeds=seeds,
            splits=splits,
            workloads=workloads,
            factory=baseline_lru_blocks,
            policy_name=f"{specification.name}+fixed_lru",
            fixed_admission_factory=specification.factory,
            expose_future_reuse=specification.reporting_only,
        )
        policies[specification.name] = {
            "aliases": list(specification.aliases),
            "reporting_only": specification.reporting_only,
            **analysis,
        }

    deployable = [policy for policy in policies.values() if not bool(policy["reporting_only"])]
    identity = require_single_score_identity(
        policies.values(),
        context="admission-policy sweep",
    )
    return {
        "schema": "prefix-kv-cache-admission-policy-regret-sweep-v1",
        "verifier_version": identity.verifier_version,
        "evaluation_context_sha256": identity.evaluation_context_sha256,
        "panel_sha256": identity.panel_sha256,
        "config": str(config_path),
        "eviction_policy": "lru",
        "policy_count": len(policies),
        "deployable_policy_count": len(deployable),
        "method": (
            "Hold legal-leaf LRU eviction fixed and vary each distinct admission "
            "implementation plus its lifecycle state."
        ),
        "policies": policies,
    }


def run_admission_eviction_matrix(
    config_path: Path,
    *,
    request_count: int | None = None,
    seeds: tuple[int, ...] | None = None,
    splits: tuple[str, ...] = _DEFAULT_SPLITS,
    workloads: tuple[str, ...] | None = None,
    admission_specs: tuple[AdmissionPolicySpec, ...] = ADMISSION_POLICY_SPECS,
    eviction_specs: tuple[EvictionPolicySpec, ...] = EVICTION_POLICY_SPECS,
) -> ArtifactRecord:
    """Cross every distinct admission rule with representative eviction rules."""
    combinations: dict[str, ArtifactRecord] = {}
    for admission in admission_specs:
        for eviction in eviction_specs:
            key = f"{admission.name}+{eviction.name}"
            analysis = run_analysis(
                config_path,
                request_count=request_count,
                seeds=seeds,
                splits=splits,
                workloads=workloads,
                factory=eviction.factory,
                policy_name=key,
                fixed_admission_factory=admission.factory,
                expose_future_reuse=admission.reporting_only or eviction.reporting_only,
            )
            combinations[key] = {
                "admission_policy": admission.name,
                "eviction_policy": eviction.name,
                "reporting_only": admission.reporting_only or eviction.reporting_only,
                **analysis,
            }

    identity = require_single_score_identity(
        combinations.values(),
        context="admission-eviction matrix",
    )
    return {
        "schema": "prefix-kv-cache-admission-eviction-policy-matrix-v1",
        "verifier_version": identity.verifier_version,
        "evaluation_context_sha256": identity.evaluation_context_sha256,
        "panel_sha256": identity.panel_sha256,
        "config": str(config_path),
        "admission_policies": [
            {
                "name": specification.name,
                "aliases": list(specification.aliases),
                "reporting_only": specification.reporting_only,
            }
            for specification in admission_specs
        ],
        "eviction_policies": [
            {
                "name": specification.name,
                "reporting_only": specification.reporting_only,
            }
            for specification in eviction_specs
        ],
        "combination_count": len(combinations),
        "method": (
            "Full factorial crossing of distinct admission implementations with "
            "representative eviction rules on identical workload-capacity-seed groups."
        ),
        "combinations": combinations,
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
)
@click.option("--request-count", type=click.IntRange(min=1))
@click.option("--seeds", type=int, multiple=True)
@click.option("--splits", type=click.Choice(_DEFAULT_SPLITS), multiple=True)
@click.option("--workloads", multiple=True)
@click.option("--capacity-blocks", type=click.IntRange(min=1), multiple=True)
@click.option(
    "--all-admission-policies",
    is_flag=True,
    help="Cross every distinct admission rule with representative eviction rules.",
)
@click.option(
    "--shadow-price",
    is_flag=True,
    help="Measure oracle and policy-implied admission shadow-price trajectories.",
)
@click.option(
    "--causal-components",
    is_flag=True,
    help="Run incumbent/oracle admission-by-eviction crossed replays.",
)
@click.option("--output", type=click.Path(path_type=Path))
@click.option(
    "--markdown",
    type=click.Path(path_type=Path),
    help="Optionally write a Markdown summary; mechanism runs default to JSON only.",
)
def main(
    config: Path,
    candidate_program: Path | None,
    request_count: int | None,
    seeds: tuple[int, ...],
    splits: tuple[str, ...],
    workloads: tuple[str, ...],
    capacity_blocks: tuple[int, ...],
    all_admission_policies: bool,
    shadow_price: bool,
    causal_components: bool,
    output: Path | None,
    markdown: Path | None,
) -> None:
    """Audit admission and eviction regret."""
    selected_splits = splits or _DEFAULT_SPLITS
    selected_modes = sum((all_admission_policies, shadow_price, causal_components))
    if selected_modes > 1:
        raise click.UsageError(
            "--all-admission-policies, --shadow-price, and --causal-components "
            "are mutually exclusive"
        )
    if capacity_blocks and not (shadow_price or causal_components):
        raise click.UsageError("--capacity-blocks requires --shadow-price or --causal-components")
    if all_admission_policies and candidate_program is not None:
        raise click.UsageError(
            "--candidate-program cannot be combined with --all-admission-policies"
        )
    if all_admission_policies:
        output_path = output or Path(
            "artifacts/prefix_kv_cache_admission_eviction_policy_matrix.json"
        )
        markdown_path = markdown or Path(
            "artifacts/prefix_kv_cache_admission_eviction_policy_matrix.md"
        )
        payload = run_admission_eviction_matrix(
            config,
            request_count=request_count,
            seeds=seeds or None,
            splits=selected_splits,
            workloads=workloads or None,
        )
        write_json(output_path, payload)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        _write_admission_eviction_matrix_markdown(markdown_path, payload)
        click.echo(output_path)
        click.echo(markdown_path)
        return

    if causal_components:
        output_path = output or Path("artifacts/prefix_kv_cache_causal_component_factorial.json")
        factory: Callable[..., PrefixKVPolicy] = build_production_incumbent
        policy_name = "production_incumbent"
        if candidate_program is not None:
            factory = load_validated_candidate_factory(
                load_evaluator_config(config),
                candidate_program,
            )
            policy_name = str(candidate_program)
        payload = run_causal_component_factorial(
            config,
            request_count=request_count,
            seeds=seeds or None,
            splits=selected_splits,
            workloads=workloads or None,
            capacity_blocks=capacity_blocks or None,
            factory=factory,
            policy_name=policy_name,
        )
        write_json(output_path, payload)
        click.echo(output_path)
        if markdown is not None:
            markdown.parent.mkdir(parents=True, exist_ok=True)
            _write_causal_component_markdown(markdown, payload)
            click.echo(markdown)
        return

    if shadow_price:
        output_path = output or Path("artifacts/prefix_kv_cache_shadow_price_tracking.json")
        factory = build_production_incumbent
        policy_name = "production_incumbent"
        if candidate_program is not None:
            factory = load_validated_candidate_factory(
                load_evaluator_config(config),
                candidate_program,
            )
            policy_name = str(candidate_program)
        payload = run_shadow_price_analysis(
            config,
            request_count=request_count,
            seeds=seeds or None,
            splits=selected_splits,
            workloads=workloads or None,
            capacity_blocks=capacity_blocks or None,
            factory=factory,
            policy_name=policy_name,
        )
        write_json(output_path, payload)
        click.echo(output_path)
        if markdown is not None:
            markdown.parent.mkdir(parents=True, exist_ok=True)
            _write_shadow_price_markdown(markdown, payload)
            click.echo(markdown)
        return

    output_path = output or Path("artifacts/prefix_kv_cache_admission_eviction_regret_audit.json")
    markdown_path = markdown or Path("artifacts/prefix_kv_cache_admission_eviction_regret_audit.md")
    factory = build_incumbent
    policy_name = "pressure_aware_incumbent"
    if candidate_program is not None:
        factory = load_validated_candidate_factory(
            load_evaluator_config(config),
            candidate_program,
        )
        policy_name = str(candidate_program)
    payload = run_analysis(
        config,
        request_count=request_count,
        seeds=seeds or None,
        splits=selected_splits,
        workloads=workloads or None,
        factory=factory,
        policy_name=policy_name,
    )
    write_json(output_path, payload)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    _write_markdown(markdown_path, payload)
    click.echo(output_path)
    click.echo(markdown_path)


if __name__ == "__main__":
    main()
