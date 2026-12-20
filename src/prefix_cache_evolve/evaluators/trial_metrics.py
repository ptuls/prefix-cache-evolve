"""Accumulate per-trial measurements and derive reported metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, pstdev

from prefix_cache_evolve.evaluators.admission import _AdmissionAccounting, _AdmissionAudit
from prefix_cache_evolve.evaluators.cache import _BlockState
from prefix_cache_evolve.evaluators.contracts import RequestInfo
from prefix_cache_evolve.evaluators.results import TrialMetrics
from prefix_cache_evolve.evaluators.simulator_support import (
    _CapacityOutcome,
)
from prefix_cache_evolve.evaluators.utilities import depth_band as _depth_band
from prefix_cache_evolve.evaluators.utilities import jain_fairness as _jain_fairness
from prefix_cache_evolve.evaluators.utilities import percentile as _percentile
from prefix_cache_evolve.evaluators.utilities import structural_metrics as _structural_metrics
from prefix_cache_evolve.evaluators.utilities import (
    window_token_hit_rates as _window_token_hit_rates,
)

_TEMPORAL_WINDOWS = 4


@dataclass
class TrialAccumulator:
    """Measurements for a single ordered stream of requests."""

    total_blocks: int = 0
    total_tokens: int = 0
    hit_blocks: int = 0
    hit_tokens: int = 0
    priority_weighted_total_tokens: int = 0
    priority_weighted_hit_tokens: int = 0
    high_priority_tokens: int = 0
    high_priority_hit_tokens: int = 0
    high_priority_request_count: int = 0
    low_priority_tokens: int = 0
    low_priority_hit_tokens: int = 0
    recompute_tokens: int = 0
    recompute_cost: float = 0.0
    lookup_block_count: int = 0
    admission_count: int = 0
    admission_score_count: int = 0
    admission_rejection_count: int = 0
    policy_bypass_tokens: int = 0
    forced_bypass_count: int = 0
    forced_bypass_tokens: int = 0
    latencies: list[float] = field(default_factory=list)
    high_priority_latencies: list[float] = field(default_factory=list)
    high_priority_request_token_hit_rates: list[float] = field(default_factory=list)
    recompute_costs: list[float] = field(default_factory=list)
    request_token_hit_rates: list[float] = field(default_factory=list)
    request_hit_records: list[tuple[int, int]] = field(default_factory=list)
    recovery_hit_tokens: int = 0
    recovery_tokens: int = 0
    recovery_latencies: list[float] = field(default_factory=list)
    recovery_request_count: int = 0
    recovery_phase_records: list[list[tuple[int, int, float]]] = field(default_factory=list)
    previous_was_recovery: bool = False
    occupancies: list[int] = field(default_factory=list)
    prefix_occupancies: list[int] = field(default_factory=list)
    decode_occupancies: list[int] = field(default_factory=list)
    active_request_releases: dict[int, int] = field(default_factory=dict)
    active_request_count: int = 0
    active_request_count_peak: int = 0
    max_prefill_cost: float = 0.0
    matched_lengths: list[int] = field(default_factory=list)
    tenant_hits: dict[int, int] = field(default_factory=dict)
    tenant_tokens: dict[int, int] = field(default_factory=dict)
    depth_total_blocks: dict[str, int] = field(default_factory=dict)
    depth_hit_blocks: dict[str, int] = field(default_factory=dict)
    depth_total_tokens: dict[str, int] = field(default_factory=dict)
    depth_hit_tokens: dict[str, int] = field(default_factory=dict)
    prefix_role_hit_tokens: dict[str, int] = field(
        default_factory=lambda: {"system": 0, "developer": 0, "user": 0}
    )
    cold_deep_admission_opportunities: int = 0
    cold_deep_admissions: int = 0
    reuse_after_eviction_missed_blocks: int = 0
    reuse_after_eviction_missed_tokens: int = 0
    short_reuse_after_eviction_missed_tokens: int = 0
    eviction_reuse_distances: list[float] = field(default_factory=list)
    admission_accounting: _AdmissionAccounting = field(default_factory=_AdmissionAccounting)
    admission_audit: _AdmissionAudit = field(default_factory=_AdmissionAudit)
    admission_capacity_outcome: _CapacityOutcome = field(default_factory=_CapacityOutcome)
    decode_capacity_outcome: _CapacityOutcome = field(default_factory=_CapacityOutcome)

    def record_request(
        self,
        request: RequestInfo,
        request_blocks: list[_BlockState],
        matched_len: int,
        now: int,
        duration: int,
    ) -> int:
        """Record prompt demand, matched tokens and concurrent activity."""
        for release_at in sorted(step for step in self.active_request_releases if step <= now):
            self.active_request_count -= self.active_request_releases.pop(release_at)
        self.active_request_count += 1
        self.active_request_releases[now + duration] = (
            self.active_request_releases.get(now + duration, 0) + 1
        )
        self.active_request_count_peak = max(
            self.active_request_count_peak, self.active_request_count
        )
        self.total_blocks += len(request_blocks)
        self.total_tokens += request.prompt_length
        for block in request_blocks:
            band = _depth_band(block.depth)
            self.depth_total_blocks[band] = self.depth_total_blocks.get(band, 0) + 1
            self.depth_total_tokens[band] = self.depth_total_tokens.get(band, 0) + block.token_count
        self.tenant_tokens[request.tenant_id] = (
            self.tenant_tokens.get(request.tenant_id, 0) + request.prompt_length
        )

        tokens_hit = 0
        for block in request_blocks[:matched_len]:
            tokens_hit += block.token_count
            band = _depth_band(block.depth)
            self.depth_hit_blocks[band] = self.depth_hit_blocks.get(band, 0) + 1
            self.depth_hit_tokens[band] = self.depth_hit_tokens.get(band, 0) + block.token_count
            if block.prefix_role in self.prefix_role_hit_tokens:
                self.prefix_role_hit_tokens[block.prefix_role] += block.token_count
        self.hit_blocks += matched_len
        self.hit_tokens += tokens_hit
        priority_weight = 1 + max(0, request.priority)
        self.priority_weighted_total_tokens += request.prompt_length * priority_weight
        self.priority_weighted_hit_tokens += tokens_hit * priority_weight
        if request.priority > 0:
            self.high_priority_tokens += request.prompt_length
            self.high_priority_hit_tokens += tokens_hit
        else:
            self.low_priority_tokens += request.prompt_length
            self.low_priority_hit_tokens += tokens_hit
        self.request_token_hit_rates.append(tokens_hit / max(1, request.prompt_length))
        self.request_hit_records.append((tokens_hit, request.prompt_length))
        if request.priority > 0:
            self.high_priority_request_count += 1
            self.high_priority_request_token_hit_rates.append(
                tokens_hit / max(1, request.prompt_length)
            )
        self.tenant_hits[request.tenant_id] = (
            self.tenant_hits.get(request.tenant_id, 0) + tokens_hit
        )

        return tokens_hit

    def record_latency(
        self, request: RequestInfo, tokens_hit: int, latency: float, uncached_cost: float
    ) -> None:
        """Track latency distributions and contiguous recovery phases."""
        self.latencies.append(latency)
        self.recompute_costs.append(uncached_cost)
        if request.priority > 0:
            self.high_priority_latencies.append(latency)
        is_recovery_request = "recovery" in request.request_type
        if is_recovery_request:
            if not self.previous_was_recovery:
                self.recovery_phase_records.append([])
            self.recovery_request_count += 1
            self.recovery_hit_tokens += tokens_hit
            self.recovery_tokens += request.prompt_length
            self.recovery_latencies.append(latency)
            self.recovery_phase_records[-1].append((tokens_hit, request.prompt_length, latency))
        self.previous_was_recovery = is_recovery_request

    def finish(
        self,
        *,
        split: str,
        workload: str,
        seed: int,
        scoring_fn_complexity: int,
        capacity_blocks: int,
        block_size_tokens: int,
        arrival_steps: tuple[int, ...],
        memory_peak: int,
        decode_peak: int,
    ) -> TrialMetrics:
        """Derive trial metrics after the last decode and admission settlement."""
        request_count = max(len(arrival_steps), 1)
        tenant_rates = self._tenant_hit_rates(self.tenant_hits, self.tenant_tokens)
        fairness_penalty = max(tenant_rates) - min(tenant_rates) if tenant_rates else 0.0
        quarter_hit_rates = _window_token_hit_rates(
            self.request_hit_records,
            window_count=_TEMPORAL_WINDOWS,
        )
        recovery_phase_hit_rates = [
            sum(hits for hits, _, _ in records) / max(1, sum(tokens for _, tokens, _ in records))
            for records in self.recovery_phase_records
        ]
        recovery_phase_p95_latencies = [
            _percentile([latency for _, _, latency in records], 95)
            for records in self.recovery_phase_records
        ]
        capacity = _CapacityOutcome()
        capacity.merge(self.admission_capacity_outcome)
        capacity.merge(self.decode_capacity_outcome)
        memory_occupancy_mean = mean(self.occupancies) if self.occupancies else 0.0
        prefix_kv_occupancy_mean = mean(self.prefix_occupancies) if self.prefix_occupancies else 0.0
        decode_kv_occupancy_mean = mean(self.decode_occupancies) if self.decode_occupancies else 0.0
        policy_bypass_token_rate = self.policy_bypass_tokens / max(1, self.total_tokens)
        policy_underfill_rate = policy_bypass_token_rate * max(
            0.0,
            1.0 - prefix_kv_occupancy_mean / capacity_blocks,
        )
        structural_metrics = _structural_metrics(
            depth_total_blocks=self.depth_total_blocks,
            depth_hit_blocks=self.depth_hit_blocks,
            depth_total_tokens=self.depth_total_tokens,
            depth_hit_tokens=self.depth_hit_tokens,
            prefix_role_hit_tokens=self.prefix_role_hit_tokens,
            total_hit_tokens=self.hit_tokens,
            high_descendant_evictions=capacity.high_descendant_evictions,
            eviction_count=capacity.evictions,
            cold_deep_admission_opportunities=self.cold_deep_admission_opportunities,
            cold_deep_admissions=self.cold_deep_admissions,
            reuse_after_eviction_missed_blocks=self.reuse_after_eviction_missed_blocks,
            reuse_after_eviction_missed_tokens=self.reuse_after_eviction_missed_tokens,
            recompute_tokens=self.recompute_tokens,
        )
        shadow_price_metrics = self.admission_audit.shadow_price_metrics()
        return TrialMetrics(
            split=split,
            workload=workload,
            seed=seed,
            capacity_blocks=capacity_blocks,
            block_size_tokens=block_size_tokens,
            block_hit_rate=self.hit_blocks / self.total_blocks if self.total_blocks else 0.0,
            token_hit_rate=self.hit_tokens / self.total_tokens if self.total_tokens else 0.0,
            priority_weighted_token_hit_rate=(
                self.priority_weighted_hit_tokens / self.priority_weighted_total_tokens
                if self.priority_weighted_total_tokens
                else 0.0
            ),
            high_priority_token_hit_rate=(
                self.high_priority_hit_tokens / self.high_priority_tokens
                if self.high_priority_tokens
                else 0.0
            ),
            low_priority_token_hit_rate=(
                self.low_priority_hit_tokens / self.low_priority_tokens
                if self.low_priority_tokens
                else 0.0
            ),
            priority_request_fraction=self.high_priority_request_count / request_count,
            request_token_hit_rate_p10=_percentile(self.request_token_hit_rates, 10),
            request_token_hit_rate_p50=_percentile(self.request_token_hit_rates, 50),
            high_priority_request_token_hit_rate_p10=_percentile(
                self.high_priority_request_token_hit_rates,
                10,
            ),
            worst_quarter_token_hit_rate=min(quarter_hit_rates, default=0.0),
            final_quarter_token_hit_rate=quarter_hit_rates[-1] if quarter_hit_rates else 0.0,
            quarter_token_hit_rate_stddev=(
                pstdev(quarter_hit_rates) if len(quarter_hit_rates) > 1 else 0.0
            ),
            prefill_tokens_saved=self.hit_tokens,
            recompute_tokens=self.recompute_tokens,
            recompute_cost=self.recompute_cost,
            lookup_block_count=self.lookup_block_count,
            lookup_blocks_per_request=self.lookup_block_count / request_count,
            eviction_count=capacity.evictions,
            admission_count=self.admission_count,
            admission_score_count=self.admission_score_count,
            admission_rejection_count=self.admission_rejection_count,
            admission_rate=self.admission_count / max(1, self.admission_score_count),
            avoidable_admission_count=self.admission_audit.avoidable_admission_count,
            avoidable_admission_rate=(
                self.admission_audit.avoidable_admission_count
                / max(1, self.admission_audit.accepted_count)
            ),
            avoidable_admission_regret_tokens=(
                self.admission_audit.avoidable_admission_regret_tokens
            ),
            avoidable_admission_regret_token_rate=(
                self.admission_audit.avoidable_admission_regret_tokens / max(1, self.total_tokens)
            ),
            avoidable_rejection_count=self.admission_audit.avoidable_rejection_count,
            avoidable_rejection_rate=(
                self.admission_audit.avoidable_rejection_count
                / max(1, self.admission_audit.rejected_count)
            ),
            avoidable_rejection_regret_tokens=(
                self.admission_audit.avoidable_rejection_regret_tokens
            ),
            avoidable_rejection_regret_token_rate=(
                self.admission_audit.avoidable_rejection_regret_tokens / max(1, self.total_tokens)
            ),
            oracle_shadow_price_mean=shadow_price_metrics.get(
                "oracle_shadow_price_mean",
                0.0,
            ),
            oracle_shadow_price_stddev=shadow_price_metrics.get(
                "oracle_shadow_price_stddev",
                0.0,
            ),
            oracle_shadow_price_change_mean=shadow_price_metrics.get(
                "oracle_shadow_price_change_mean",
                0.0,
            ),
            oracle_shadow_price_change_p95=shadow_price_metrics.get(
                "oracle_shadow_price_change_p95",
                0.0,
            ),
            shadow_price_score_scale=shadow_price_metrics.get(
                "shadow_price_score_scale",
                0.0,
            ),
            shadow_price_tracking_rmse=shadow_price_metrics.get(
                "shadow_price_tracking_rmse",
                0.0,
            ),
            shadow_price_tracking_mae=shadow_price_metrics.get(
                "shadow_price_tracking_mae",
                0.0,
            ),
            shadow_price_tracking_bias=shadow_price_metrics.get(
                "shadow_price_tracking_bias",
                0.0,
            ),
            fast_shadow_price_decision_fraction=shadow_price_metrics.get(
                "fast_shadow_price_decision_fraction",
                0.0,
            ),
            fast_shadow_price_regret_share=shadow_price_metrics.get(
                "fast_shadow_price_regret_share",
                0.0,
            ),
            fast_shadow_price_regret_lift=shadow_price_metrics.get(
                "fast_shadow_price_regret_lift",
                0.0,
            ),
            shadow_price_change_regret_correlation=shadow_price_metrics.get(
                "shadow_price_change_regret_correlation",
                0.0,
            ),
            useful_admission_count=self.admission_accounting.useful_count,
            useful_admission_rate=(
                self.admission_accounting.useful_count / max(1, self.admission_count)
            ),
            wasted_admission_count=self.admission_accounting.wasted_count,
            wasted_admission_rate=(
                self.admission_accounting.wasted_count / max(1, self.admission_count)
            ),
            admitted_token_count=self.admission_accounting.admitted_tokens,
            useful_admission_token_count=self.admission_accounting.useful_tokens,
            useful_admission_token_rate=(
                self.admission_accounting.useful_tokens
                / max(1, self.admission_accounting.admitted_tokens)
            ),
            wasted_admission_token_count=self.admission_accounting.wasted_tokens,
            wasted_admission_token_rate=(
                self.admission_accounting.wasted_tokens
                / max(1, self.admission_accounting.admitted_tokens)
            ),
            admission_saved_tokens=self.admission_accounting.saved_tokens,
            admission_saved_tokens_per_admission=(
                self.admission_accounting.saved_tokens / max(1, self.admission_count)
            ),
            admission_token_utility=(
                self.admission_accounting.saved_tokens
                / max(1, self.admission_count * block_size_tokens)
            ),
            evicted_without_hit_count=self.admission_accounting.evicted_without_hit_count,
            evicted_without_hit_rate=(
                self.admission_accounting.evicted_without_hit_count / max(1, capacity.evictions)
            ),
            policy_bypass_tokens=self.policy_bypass_tokens,
            policy_bypass_token_rate=policy_bypass_token_rate,
            policy_underfill_rate=policy_underfill_rate,
            cache_churn_per_1k=capacity.evictions * 1000.0 / request_count,
            forced_bypass_count=self.forced_bypass_count,
            forced_bypass_tokens=self.forced_bypass_tokens,
            forced_bypass_token_rate=self.forced_bypass_tokens / max(1, self.total_tokens),
            short_reuse_after_eviction_missed_tokens=(
                self.short_reuse_after_eviction_missed_tokens
            ),
            short_reuse_after_eviction_missed_token_rate=(
                self.short_reuse_after_eviction_missed_tokens / max(1, self.recompute_tokens)
            ),
            eviction_reuse_distance_p50=_percentile(self.eviction_reuse_distances, 50),
            eviction_reuse_distance_p95=_percentile(self.eviction_reuse_distances, 95),
            avoidable_eviction_count=capacity.avoidable_evictions,
            avoidable_eviction_rate=capacity.avoidable_evictions / max(1, capacity.evictions),
            avoidable_short_reuse_eviction_count=(capacity.avoidable_short_reuse_evictions),
            avoidable_short_reuse_eviction_rate=(
                capacity.avoidable_short_reuse_evictions / max(1, capacity.evictions)
            ),
            value_weighted_avoidable_eviction_count=(capacity.value_weighted_avoidable_evictions),
            value_weighted_avoidable_eviction_rate=(
                capacity.value_weighted_avoidable_evictions / max(1, capacity.evictions)
            ),
            value_weighted_avoidable_eviction_regret_tokens=(
                capacity.value_weighted_avoidable_eviction_regret_tokens
            ),
            value_weighted_avoidable_eviction_regret_token_rate=(
                capacity.value_weighted_avoidable_eviction_regret_tokens / max(1, self.total_tokens)
            ),
            tenant_count=len(tenant_rates),
            tenant_fairness_penalty=fairness_penalty,
            tenant_token_hit_rate_p10=_percentile(tenant_rates, 10),
            tenant_jain_fairness=_jain_fairness(tenant_rates),
            p50_latency_proxy=_percentile(self.latencies, 50),
            p95_latency_proxy=_percentile(self.latencies, 95),
            p99_latency_proxy=_percentile(self.latencies, 99),
            high_priority_p95_latency_proxy=_percentile(self.high_priority_latencies, 95),
            high_priority_p99_latency_proxy=_percentile(self.high_priority_latencies, 99),
            p95_recompute_cost=_percentile(self.recompute_costs, 95),
            recovery_request_count=self.recovery_request_count,
            recovery_token_hit_rate=self.recovery_hit_tokens / max(1, self.recovery_tokens),
            recovery_p95_latency_proxy=_percentile(self.recovery_latencies, 95),
            recovery_phase_count=len(self.recovery_phase_records),
            worst_recovery_phase_token_hit_rate=min(
                recovery_phase_hit_rates,
                default=0.0,
            ),
            final_recovery_phase_token_hit_rate=(
                recovery_phase_hit_rates[-1] if recovery_phase_hit_rates else 0.0
            ),
            worst_recovery_phase_p95_latency_proxy=max(
                recovery_phase_p95_latencies,
                default=0.0,
            ),
            memory_occupancy_mean=memory_occupancy_mean,
            memory_occupancy_peak=memory_peak,
            prefix_kv_occupancy_mean=prefix_kv_occupancy_mean,
            prefix_kv_occupancy_peak=max(self.prefix_occupancies) if self.prefix_occupancies else 0,
            decode_kv_occupancy_mean=decode_kv_occupancy_mean,
            decode_kv_occupancy_peak=decode_peak,
            decode_kv_blocks_requested=self.decode_capacity_outcome.decode_blocks_requested,
            decode_kv_blocks_allocated=self.decode_capacity_outcome.decode_blocks_allocated,
            decode_kv_allocation_failure_blocks=(
                self.decode_capacity_outcome.decode_allocation_failure_blocks
            ),
            decode_kv_allocation_failure_rate=(
                self.decode_capacity_outcome.decode_allocation_failure_blocks
                / max(1, self.decode_capacity_outcome.decode_blocks_requested)
            ),
            decode_pressure_eviction_count=self.decode_capacity_outcome.decode_pressure_evictions,
            decode_pressure_eviction_rate=(
                self.decode_capacity_outcome.decode_pressure_evictions / max(1, capacity.evictions)
            ),
            arrival_span_steps=(arrival_steps[-1] - arrival_steps[0] + 1 if arrival_steps else 0),
            active_request_count_peak=self.active_request_count_peak,
            max_prefill_cost=self.max_prefill_cost,
            scoring_fn_complexity=scoring_fn_complexity,
            matched_lengths=tuple(self.matched_lengths),
            structural_metrics=structural_metrics,
            admission_decisions=(
                tuple(self.admission_audit.decisions)
                if self.admission_audit.record_decisions
                else ()
            ),
        )

    @staticmethod
    def _tenant_hit_rates(
        tenant_hits: dict[int, int],
        tenant_tokens: dict[int, int],
    ) -> list[float]:
        return [
            tenant_hits.get(tenant, 0) / tokens
            for tenant, tokens in tenant_tokens.items()
            if tokens > 0
        ]
