"""Track resident admission utility and shadow-price diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import mean, pstdev

from prefix_cache_evolve.evaluators.cache import _BlockState
from prefix_cache_evolve.evaluators.results import AdmissionDecisionDiagnostic
from prefix_cache_evolve.evaluators.utilities import percentile as _percentile


def _correlation(left: list[float], right: list[float]) -> float:
    """Return a finite Pearson correlation, or zero for a constant series."""
    if len(left) != len(right) or len(left) < 2:
        return 0.0
    left_mean = mean(left)
    right_mean = mean(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    denominator = math.sqrt(
        sum(value**2 for value in left_centered) * sum(value**2 for value in right_centered)
    )
    if denominator == 0.0:
        return 0.0
    return (
        sum(
            left_value * right_value
            for left_value, right_value in zip(left_centered, right_centered, strict=True)
        )
        / denominator
    )


@dataclass
class _AdmissionAccounting:
    """Finalized utility for successful admission residency intervals."""

    useful_count: int = 0
    wasted_count: int = 0
    admitted_tokens: int = 0
    useful_tokens: int = 0
    wasted_tokens: int = 0
    saved_tokens: int = 0
    evicted_without_hit_count: int = 0

    def record(self, block: _BlockState, *, evicted: bool) -> None:
        """Record one tracked interval before its state is reset."""
        if not block.admission_tracked:
            return
        self.admitted_tokens += block.token_count
        self.saved_tokens += block.resident_hit_count * block.token_count
        if block.resident_hit_count > 0:
            self.useful_count += 1
            self.useful_tokens += block.token_count
            return
        self.wasted_count += 1
        self.wasted_tokens += block.token_count
        if evicted:
            self.evicted_without_hit_count += 1


@dataclass
class _AdmissionAudit:
    """Same-state admission regret measured in future reusable tokens."""

    accepted_count: int = 0
    rejected_count: int = 0
    avoidable_admission_count: int = 0
    avoidable_admission_regret_tokens: float = 0.0
    avoidable_rejection_count: int = 0
    avoidable_rejection_regret_tokens: float = 0.0
    record_decisions: bool = False
    decisions: list[AdmissionDecisionDiagnostic] = field(default_factory=list)
    shadow_samples: list[tuple[float, float, float, float]] = field(default_factory=list)

    def record(
        self,
        *,
        now: int,
        request_index: int,
        block: _BlockState,
        score: float,
        accepted: bool,
        feasible: bool,
        incoming_value_tokens: float,
        displaced_value_tokens: float,
        capacity_weight_tokens: int,
    ) -> None:
        """Record one explicit policy admission score against a local oracle."""
        regret = 0.0
        if accepted:
            self.accepted_count += 1
            if feasible:
                regret = max(0.0, displaced_value_tokens - incoming_value_tokens)
            if regret:
                self.avoidable_admission_count += 1
                self.avoidable_admission_regret_tokens += regret
        else:
            self.rejected_count += 1
            if feasible:
                regret = max(0.0, incoming_value_tokens - displaced_value_tokens)
            if regret:
                self.avoidable_rejection_count += 1
                self.avoidable_rejection_regret_tokens += regret

        weight = max(1, capacity_weight_tokens)
        incoming_density = incoming_value_tokens / weight
        oracle_shadow_price = displaced_value_tokens / weight
        oracle_surplus_density = incoming_density - oracle_shadow_price
        if feasible:
            self.shadow_samples.append(
                (
                    score,
                    oracle_surplus_density,
                    oracle_shadow_price,
                    regret / weight,
                )
            )
        if self.record_decisions:
            self.decisions.append(
                AdmissionDecisionDiagnostic(
                    now=now,
                    request_index=request_index,
                    prefix_hash=block.prefix_hash,
                    depth=block.depth,
                    token_count=block.token_count,
                    capacity_weight_tokens=weight,
                    score=score,
                    accepted=accepted,
                    feasible=feasible,
                    incoming_value_tokens=incoming_value_tokens,
                    displaced_value_tokens=displaced_value_tokens,
                    incoming_value_density=incoming_density,
                    oracle_shadow_price=oracle_shadow_price,
                    oracle_surplus_density=oracle_surplus_density,
                    regret_tokens=regret,
                )
            )

    def shadow_price_metrics(self) -> dict[str, float]:
        """Return calibrated policy-versus-oracle water-level diagnostics."""
        if not self.shadow_samples:
            return {}
        score_square = sum(score**2 for score, _, _, _ in self.shadow_samples)
        score_surplus = sum(score * surplus for score, surplus, _, _ in self.shadow_samples)
        scale = max(0.0, score_surplus / score_square) if score_square else 0.0
        tracking_errors = [surplus - scale * score for score, surplus, _, _ in self.shadow_samples]
        shadow_prices = [shadow_price for _, _, shadow_price, _ in self.shadow_samples]
        changes = [
            0.0,
            *(
                abs(current - previous)
                for previous, current in zip(shadow_prices, shadow_prices[1:])
            ),
        ]
        regret_densities = [regret for _, _, _, regret in self.shadow_samples]
        positive_changes = [change for change in changes if change > 0.0]
        fast_threshold = _percentile(positive_changes, 75) if positive_changes else math.inf
        fast_indexes = [index for index, change in enumerate(changes) if change >= fast_threshold]
        fast_regret = sum(regret_densities[index] for index in fast_indexes)
        total_regret = sum(regret_densities)
        fast_mean = (
            sum(regret_densities[index] for index in fast_indexes) / len(fast_indexes)
            if fast_indexes
            else 0.0
        )
        overall_mean = total_regret / len(self.shadow_samples)
        return {
            "oracle_shadow_price_mean": mean(shadow_prices),
            "oracle_shadow_price_stddev": (
                pstdev(shadow_prices) if len(shadow_prices) > 1 else 0.0
            ),
            "oracle_shadow_price_change_mean": mean(changes),
            "oracle_shadow_price_change_p95": _percentile(changes, 95),
            "shadow_price_score_scale": scale,
            "shadow_price_tracking_rmse": math.sqrt(mean(error**2 for error in tracking_errors)),
            "shadow_price_tracking_mae": mean(abs(error) for error in tracking_errors),
            "shadow_price_tracking_bias": mean(tracking_errors),
            "fast_shadow_price_decision_fraction": (len(fast_indexes) / len(self.shadow_samples)),
            "fast_shadow_price_regret_share": (fast_regret / total_regret if total_regret else 0.0),
            "fast_shadow_price_regret_lift": (
                fast_mean / overall_mean if overall_mean > 0.0 else 1.0
            ),
            "shadow_price_change_regret_correlation": _correlation(
                changes,
                regret_densities,
            ),
        }
