"""Compute causal effects and summarize shadow prices."""

from __future__ import annotations

from statistics import mean

from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.results import (
    AdmissionDecisionDiagnostic,
    TrialMetrics,
)
from prefix_cache_evolve.evaluators.scoring import workload_base_score
from prefix_cache_evolve.evaluators.utilities import percentile
from prefix_cache_evolve.tools.artifact_types import ArtifactRecord


def _shadow_trial_row(trial: TrialMetrics) -> ArtifactRecord:
    """Return calibrated water-level tracking diagnostics for one replay."""
    decisions = [decision for decision in trial.admission_decisions if decision.feasible]
    scale = trial.shadow_price_score_scale
    oracle_prices = [decision.oracle_shadow_price for decision in decisions]
    changes = [
        0.0,
        *(abs(current - previous) for previous, current in zip(oracle_prices, oracle_prices[1:])),
    ]
    positive_changes = [change for change in changes if change > 0.0]
    fast_threshold = percentile(positive_changes, 75) if positive_changes else float("inf")
    trajectory = [
        _shadow_decision_row(
            decision,
            scale=scale,
            oracle_change=change,
            fast_change=change >= fast_threshold,
        )
        for decision, change in zip(decisions, changes, strict=True)
    ]
    regretful = [decision for decision in trajectory if float(decision["regret_tokens"]) > 0.0]
    fast = [decision for decision in trajectory if decision["fast_change"]]
    fast_regret = sum(float(decision["regret_tokens"]) for decision in fast)
    total_regret = sum(float(decision["regret_tokens"]) for decision in trajectory)
    return {
        "group": (
            f"{trial.split}/{trial.workload}/capacity_{trial.capacity_blocks}/seed_{trial.seed}"
        ),
        "split": trial.split,
        "workload": trial.workload,
        "capacity_blocks": trial.capacity_blocks,
        "seed": trial.seed,
        "decision_count": len(trajectory),
        "regretful_decision_count": len(regretful),
        "score_scale": scale,
        "tracking_rmse": trial.shadow_price_tracking_rmse,
        "tracking_mae": trial.shadow_price_tracking_mae,
        "tracking_bias": trial.shadow_price_tracking_bias,
        "oracle_shadow_price_mean": trial.oracle_shadow_price_mean,
        "oracle_shadow_price_stddev": trial.oracle_shadow_price_stddev,
        "oracle_shadow_price_change_mean": trial.oracle_shadow_price_change_mean,
        "oracle_shadow_price_change_p95": trial.oracle_shadow_price_change_p95,
        "fast_change_threshold": (fast_threshold if fast_threshold != float("inf") else None),
        "fast_decision_count": len(fast),
        "fast_decision_fraction": len(fast) / len(trajectory) if trajectory else 0.0,
        "total_admission_regret_tokens": total_regret,
        "fast_admission_regret_tokens": fast_regret,
        "fast_regret_share": fast_regret / total_regret if total_regret else 0.0,
        "fast_regret_lift": trial.fast_shadow_price_regret_lift,
        "change_regret_correlation": trial.shadow_price_change_regret_correlation,
        "regret_concentrates_on_fast_changes": (
            bool(total_regret)
            and bool(fast)
            and fast_regret / total_regret > len(fast) / len(trajectory)
        ),
        "trajectory": trajectory,
    }


def _shadow_decision_row(
    decision: AdmissionDecisionDiagnostic,
    *,
    scale: float,
    oracle_change: float,
    fast_change: bool,
) -> ArtifactRecord:
    """Calibrate one policy score into the oracle value-density units."""
    implied_shadow_price = decision.incoming_value_density - scale * decision.score
    return {
        "now": decision.now,
        "request_index": decision.request_index,
        "prefix_hash": decision.prefix_hash,
        "depth": decision.depth,
        "token_count": decision.token_count,
        "capacity_weight_tokens": decision.capacity_weight_tokens,
        "score": decision.score,
        "accepted": decision.accepted,
        "incoming_value_tokens": decision.incoming_value_tokens,
        "displaced_value_tokens": decision.displaced_value_tokens,
        "incoming_value_density": decision.incoming_value_density,
        "oracle_shadow_price": decision.oracle_shadow_price,
        "policy_implied_shadow_price": implied_shadow_price,
        "tracking_error": implied_shadow_price - decision.oracle_shadow_price,
        "oracle_shadow_price_change": oracle_change,
        "fast_change": fast_change,
        "regret_tokens": decision.regret_tokens,
    }


def _summarize_shadow_groups(groups: list[ArtifactRecord]) -> ArtifactRecord:
    """Summarize tracking quality and the fast-change regret prediction."""
    analyzable = [
        group
        for group in groups
        if int(group["decision_count"]) > 0 and int(group["fast_decision_count"]) > 0
    ]
    regretful = [
        group for group in analyzable if float(group["total_admission_regret_tokens"]) > 0.0
    ]
    concentrated = [group for group in regretful if group["regret_concentrates_on_fast_changes"]]
    decision_count = sum(int(group["decision_count"]) for group in analyzable)
    fast_decision_count = sum(int(group["fast_decision_count"]) for group in analyzable)
    total_regret = sum(float(group["total_admission_regret_tokens"]) for group in analyzable)
    fast_regret = sum(float(group["fast_admission_regret_tokens"]) for group in analyzable)
    slow_decision_count = decision_count - fast_decision_count
    slow_regret = total_regret - fast_regret
    fast_regret_rate = fast_regret / fast_decision_count if fast_decision_count else 0.0
    slow_regret_rate = slow_regret / slow_decision_count if slow_decision_count else 0.0
    aggregate_lift = (
        fast_regret_rate / slow_regret_rate
        if slow_regret_rate > 0.0
        else (None if fast_regret_rate > 0.0 else 1.0)
    )
    if not analyzable:
        verdict = "inconclusive_no_shadow_movement"
    elif not regretful:
        verdict = "inconclusive_no_admission_regret"
    elif len(concentrated) == len(regretful):
        verdict = "supported"
    else:
        verdict = "falsified"
    return {
        "verdict": verdict,
        "group_count": len(groups),
        "analyzable_group_count": len(analyzable),
        "regretful_group_count": len(regretful),
        "concentrated_group_count": len(concentrated),
        "concentration_rate": len(concentrated) / len(regretful) if regretful else 0.0,
        "mean_tracking_rmse": (
            mean(float(group["tracking_rmse"]) for group in analyzable) if analyzable else 0.0
        ),
        "mean_tracking_mae": (
            mean(float(group["tracking_mae"]) for group in analyzable) if analyzable else 0.0
        ),
        "mean_oracle_shadow_price_change": (
            mean(float(group["oracle_shadow_price_change_mean"]) for group in analyzable)
            if analyzable
            else 0.0
        ),
        "aggregate_fast_decision_fraction": (
            fast_decision_count / decision_count if decision_count else 0.0
        ),
        "aggregate_fast_regret_share": fast_regret / total_regret if total_regret else 0.0,
        "aggregate_fast_regret_lift": aggregate_lift,
        "mean_change_regret_correlation": (
            mean(float(group["change_regret_correlation"]) for group in analyzable)
            if analyzable
            else 0.0
        ),
    }


_CAUSAL_CELLS = {
    "II": (False, False),
    "OI": (True, False),
    "IO": (False, True),
    "OO": (True, True),
}
_CAUSAL_OUTCOMES = (
    "group_score",
    "token_hit_rate",
    "block_hit_rate",
    "prefill_tokens_saved",
    "p95_latency_proxy",
    "cache_churn_per_1k",
)


def _causal_group_score(trial: TrialMetrics, config: EvaluatorConfig) -> float:
    """Return one trial's behavioral score without the shared complexity charge."""
    score = workload_base_score(
        [trial],
        token_weight=config.w_avg_tok,
        block_weight=config.w_avg_blk,
        request_tail_weight=config.request_tail_weight,
        worst_window_weight=config.worst_window_weight,
        priority_hit_weight=config.priority_hit_weight,
        wasted_admission_weight=config.wasted_admission_weight,
        admission_utility_weight=config.admission_utility_weight,
        # Keep the causal outcome independent of the future-aware audit surrogate.
        avoidable_eviction_weight=0.0,
        latency_weight=config.latency_weight,
        latency_cap=config.latency_cap,
        latency_norm=config.latency_norm,
    )
    score -= min(config.churn_cap, config.churn_weight * trial.cache_churn_per_1k)
    score -= min(config.underfill_cap, config.underfill_weight * trial.policy_underfill_rate)
    if trial.workload == "multi_tenant_skew":
        score -= min(
            config.fairness_cap,
            config.fairness_weight * trial.tenant_fairness_penalty,
        )
    return score


def _causal_trial_outcomes(
    trial: TrialMetrics,
    config: EvaluatorConfig,
) -> dict[str, float]:
    """Return realized outcomes used by the causal component factorial."""
    return {
        "group_score": _causal_group_score(trial, config),
        "token_hit_rate": trial.token_hit_rate,
        "block_hit_rate": trial.block_hit_rate,
        "prefill_tokens_saved": trial.prefill_tokens_saved,
        "p95_latency_proxy": trial.p95_latency_proxy,
        "cache_churn_per_1k": trial.cache_churn_per_1k,
    }


def _causal_group_key(trial: TrialMetrics) -> tuple[str, str, int, int]:
    """Return the stable workload-capacity-seed pairing key."""
    return (trial.split, trial.workload, trial.capacity_blocks, trial.seed)


def _causal_effects(
    cells: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Compute admission, eviction, and interaction effects for every outcome."""
    return {
        outcome: {
            "tau_A": cells["OI"][outcome] - cells["II"][outcome],
            "tau_E": cells["IO"][outcome] - cells["II"][outcome],
            "tau_AE": (
                cells["OO"][outcome]
                - cells["OI"][outcome]
                - cells["IO"][outcome]
                + cells["II"][outcome]
            ),
            "eviction_effect_after_oracle_admission": (cells["OO"][outcome] - cells["OI"][outcome]),
            "admission_effect_after_oracle_eviction": (cells["OO"][outcome] - cells["IO"][outcome]),
        }
        for outcome in _CAUSAL_OUTCOMES
    }


def _summarize_causal_groups(groups: list[ArtifactRecord]) -> ArtifactRecord:
    """Summarize paired causal effects over a stable group collection."""
    effect_tolerance = 1e-9
    effects = {
        outcome: {
            effect: sum(float(group["effects"][outcome][effect]) for group in groups)
            for effect in (
                "tau_A",
                "tau_E",
                "tau_AE",
                "eviction_effect_after_oracle_admission",
                "admission_effect_after_oracle_eviction",
            )
        }
        for outcome in _CAUSAL_OUTCOMES
    }
    score_effects = effects["group_score"]
    admission_dominant = [
        group
        for group in groups
        if float(group["effects"]["group_score"]["tau_A"])
        > float(group["effects"]["group_score"]["tau_E"])
    ]
    eviction_dominant = [
        group
        for group in groups
        if float(group["effects"]["group_score"]["tau_E"])
        > float(group["effects"]["group_score"]["tau_A"])
    ]
    interaction_absolute = sum(
        abs(float(group["effects"]["group_score"]["tau_AE"])) for group in groups
    )
    main_effect_absolute = sum(
        abs(float(group["effects"]["group_score"]["tau_A"]))
        + abs(float(group["effects"]["group_score"]["tau_E"]))
        for group in groups
    )
    eviction_before = score_effects["tau_E"]
    eviction_after = score_effects["eviction_effect_after_oracle_admission"]
    residual_eviction_groups = [
        group
        for group in groups
        if float(group["effects"]["group_score"]["eviction_effect_after_oracle_admission"])
        > effect_tolerance
    ]
    return {
        "group_count": len(groups),
        "effects": effects,
        "admission_dominant_group_count": len(admission_dominant),
        "eviction_dominant_group_count": len(eviction_dominant),
        "residual_eviction_value_group_count": len(residual_eviction_groups),
        "oracle_admission_dissolved_eviction_value_group_count": (
            len(groups) - len(residual_eviction_groups)
        ),
        "admission_dominance_rate": (len(admission_dominant) / len(groups) if groups else 0.0),
        "interaction_absolute_share": (
            interaction_absolute / main_effect_absolute if main_effect_absolute else 0.0
        ),
        "eviction_effect_retained_after_oracle_admission": (
            eviction_after / eviction_before if eviction_before else 0.0
        ),
        "oracle_admission_dissolves_aggregate_eviction_value": (
            eviction_before > 0.0 and eviction_after <= 0.0
        ),
    }
