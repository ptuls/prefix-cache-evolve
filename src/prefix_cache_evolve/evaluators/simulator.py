"""Deterministic prefix-cache state transitions and per-trial measurements."""

from __future__ import annotations

import math
import tracemalloc
from collections import deque
from dataclasses import replace
from typing import Callable

from prefix_cache_evolve.evaluators.admission import _AdmissionAccounting, _AdmissionAudit
from prefix_cache_evolve.evaluators.cache import PrefixTree, _BlockState
from prefix_cache_evolve.evaluators.contracts import PrefixBlockInfo, PrefixKVPolicy
from prefix_cache_evolve.evaluators.decode import DecodeScheduler
from prefix_cache_evolve.evaluators.results import TrialMetrics
from prefix_cache_evolve.evaluators.simulator_support import (
    _AdmissionOutcome,
    _CapacityOutcome,
    _FutureReuseTracker,
    _request_arrival_steps,
    _window_mean,
)
from prefix_cache_evolve.evaluators.telemetry import (
    CacheBlockSnapshot,
    EvictionCandidateSnapshot,
    EvictionDecisionObserver,
    EvictionDecisionSnapshot,
    RequestSnapshot,
    SimulatorObserver,
)
from prefix_cache_evolve.evaluators.trial_metrics import TrialAccumulator
from prefix_cache_evolve.evaluators.utilities import stable_hash as _stable_hash
from prefix_cache_evolve.evaluators.workloads import WorkloadRequest

_HIGH_DESCENDANT_MIN_COUNT = 2

_COLD_DEEP_MIN_DEPTH = 5

_SHORT_REUSE_DISTANCE_STEPS = 8


_REGIME_WINDOW_REQUESTS = 32

_KV_CAPACITY_MODES = ("prefix_only", "shared")


class InvalidCandidateError(RuntimeError):
    """Raised when a candidate returns an invalid score or crashes."""


class PrefixKVCacheSimulator:
    """Owns cache state and applies scoring-only candidate policies."""

    def __init__(
        self,
        *,
        capacity_blocks: int,
        block_size_tokens: int,
        prefill_cost_per_token: float,
        lookup_cost_per_block: float,
        eviction_cost_per_block: float,
        active_tokens_per_step: int = 64,
        kv_capacity_mode: str = "prefix_only",
        expose_future_reuse: bool = False,
        max_memory_bytes: int | None = None,
        observer: SimulatorObserver | None = None,
        eviction_decision_observer: EvictionDecisionObserver | None = None,
        record_admission_diagnostics: bool = False,
        oracle_admission: bool = False,
        oracle_eviction: bool = False,
    ) -> None:
        self.capacity_blocks = capacity_blocks
        self.block_size_tokens = block_size_tokens
        self.prefill_cost_per_token = prefill_cost_per_token
        self.lookup_cost_per_block = lookup_cost_per_block
        self.eviction_cost_per_block = eviction_cost_per_block
        self.active_tokens_per_step = active_tokens_per_step
        if kv_capacity_mode not in _KV_CAPACITY_MODES:
            raise ValueError(f"kv capacity mode must be one of {', '.join(_KV_CAPACITY_MODES)}")
        self.kv_capacity_mode = kv_capacity_mode
        self.expose_future_reuse = expose_future_reuse
        self.max_memory_bytes = max_memory_bytes
        self.observer = observer
        self.eviction_decision_observer = eviction_decision_observer
        self.record_admission_diagnostics = record_admission_diagnostics
        self.oracle_admission = oracle_admission
        self.oracle_eviction = oracle_eviction
        self._tree = PrefixTree(block_size_tokens)
        self.blocks = self._tree.blocks
        self._subtree_hit_counts = self._tree.subtree_hit_counts
        self._subtree_active_ref_counts = self._tree.subtree_active_ref_counts
        self._evicted_hashes: set[int] = set()
        self._last_evicted_at: dict[int, int] = {}
        self._decode_resident_blocks = 0
        self._decode_peak = 0
        self._memory_peak = 0
        self._recent_admission_pressure: deque[float] = deque(maxlen=_REGIME_WINDOW_REQUESTS)
        self._recent_miss_rates: deque[float] = deque(maxlen=_REGIME_WINDOW_REQUESTS)

    def run(
        self,
        policy: PrefixKVPolicy,
        requests: tuple[WorkloadRequest, ...],
        *,
        split: str,
        workload: str,
        seed: int,
        scoring_fn_complexity: int = 0,
    ) -> TrialMetrics:
        """Simulate a policy over a fixed request sequence."""
        stats = TrialAccumulator(
            admission_audit=_AdmissionAudit(record_decisions=self.record_admission_diagnostics)
        )
        try:
            self._validate_policy(policy)
            self._check_memory_limit()
            future_reuse = _FutureReuseTracker(
                requests,
                block_size_tokens=self.block_size_tokens,
                enabled=self.expose_future_reuse,
            )
            audit_future_reuse = _FutureReuseTracker(
                requests,
                block_size_tokens=self.block_size_tokens,
                enabled=True,
            )
            decodes = DecodeScheduler(
                enabled=self.kv_capacity_mode == "shared",
                active_tokens_per_step=self.active_tokens_per_step,
                block_size_tokens=self.block_size_tokens,
                release_expired=self._tree.release_expired,
                release_blocks=self._release_decode_blocks,
                allocate=lambda step, count: self._allocate_decode_blocks(
                    policy,
                    step,
                    count,
                    future_reuse,
                    audit_future_reuse,
                    stats.admission_accounting,
                ),
            )
            arrival_steps = _request_arrival_steps(requests)
            for request_index, (now, request) in enumerate(
                zip(arrival_steps, requests, strict=True)
            ):
                stats.decode_capacity_outcome.merge(decodes.advance(now))
                self._tree.release_expired(now)
                request_blocks = self._materialize_chain(request, now)
                future_reuse.advance(request_blocks, now)
                audit_future_reuse.advance(request_blocks, now)
                stats.max_prefill_cost = max(
                    stats.max_prefill_cost,
                    sum(self._estimated_recompute_cost(block) for block in request_blocks),
                )
                visible_request = replace(
                    request.info,
                    request_id=_stable_hash(("candidate-request", seed, request.info.request_id)),
                    request_type="request",
                    prompt_tokens=(),
                    recent_admission_pressure=_window_mean(self._recent_admission_pressure),
                    recent_miss_rate=_window_mean(self._recent_miss_rates),
                )
                self._call_hook(policy.on_request_start, visible_request, now)
                matched_len = self.match_resident_prefix(request_blocks)
                lookup_blocks = matched_len + int(matched_len < len(request_blocks))
                stats.lookup_block_count += lookup_blocks
                stats.matched_lengths.append(matched_len)
                per_request_evictions = 0
                admission_count_before = stats.admission_count
                policy_bypass_tokens_before = stats.policy_bypass_tokens
                forced_bypass_tokens_before = stats.forced_bypass_tokens
                request_hit_capacity = self.total_resident_count >= self.capacity_blocks
                duration = max(
                    1,
                    math.ceil(request.true_output_length / self.active_tokens_per_step),
                )
                tokens_hit = stats.record_request(
                    request.info, request_blocks, matched_len, now, duration
                )
                for block in request_blocks[:matched_len]:
                    block.last_accessed_at = now
                    block.hit_count += 1
                    self._tree.record_hit(block)
                    block.resident_hit_count += 1
                    self._tree.pin(block, now + duration)
                    self._call_hook(
                        policy.on_cache_hit,
                        self._info(block, now, future_reuse),
                        visible_request,
                        now,
                    )

                admission_blocked = False
                forced_bypass_active = False
                for block in request_blocks[matched_len:]:
                    stats.recompute_tokens += block.token_count
                    stats.recompute_cost += self._estimated_recompute_cost(block)
                    if block.prefix_hash in self._evicted_hashes:
                        stats.reuse_after_eviction_missed_blocks += 1
                        stats.reuse_after_eviction_missed_tokens += block.token_count
                        reuse_distance = max(
                            0,
                            now - self._last_evicted_at.get(block.prefix_hash, now),
                        )
                        stats.eviction_reuse_distances.append(float(reuse_distance))
                        if reuse_distance <= _SHORT_REUSE_DISTANCE_STEPS:
                            stats.short_reuse_after_eviction_missed_tokens += block.token_count
                    miss_info = self._info(block, now, future_reuse)
                    self._call_hook(
                        policy.on_cache_miss,
                        miss_info,
                        visible_request,
                        now,
                    )
                    is_cold_deep = block.depth >= _COLD_DEEP_MIN_DEPTH and block.hit_count == 0
                    if is_cold_deep:
                        stats.cold_deep_admission_opportunities += 1
                    if admission_blocked:
                        if forced_bypass_active:
                            stats.forced_bypass_tokens += block.token_count
                        else:
                            stats.policy_bypass_tokens += block.token_count
                        continue
                    stats.admission_score_count += 1
                    score = self._score(
                        policy.score_admission,
                        miss_info,
                        now,
                    )
                    (
                        incoming_value_tokens,
                        displaced_value_tokens,
                        admission_feasible,
                    ) = self._admission_decision_values(block, audit_future_reuse)
                    if self.oracle_admission:
                        score = (
                            incoming_value_tokens - displaced_value_tokens
                            if admission_feasible
                            else -1.0
                        )
                    stats.admission_audit.record(
                        now=now,
                        request_index=request_index,
                        block=block,
                        score=score,
                        accepted=score > 0.0,
                        feasible=admission_feasible,
                        incoming_value_tokens=incoming_value_tokens,
                        displaced_value_tokens=displaced_value_tokens,
                        capacity_weight_tokens=self.block_size_tokens,
                    )
                    if score <= 0.0:
                        stats.admission_rejection_count += 1
                        stats.policy_bypass_tokens += block.token_count
                        admission_blocked = True
                        continue
                    admission_outcome = self._admit_block(
                        policy,
                        block,
                        now,
                        duration,
                        future_reuse,
                        audit_future_reuse,
                        stats.admission_accounting,
                    )
                    capacity_outcome = admission_outcome.capacity
                    per_request_evictions += capacity_outcome.evictions
                    request_hit_capacity = (
                        request_hit_capacity
                        or capacity_outcome.evictions > 0
                        or self.total_resident_count >= self.capacity_blocks
                    )
                    stats.admission_capacity_outcome.merge(capacity_outcome)
                    if admission_outcome.admitted:
                        stats.admission_count += 1
                        if is_cold_deep:
                            stats.cold_deep_admissions += 1
                    else:
                        stats.forced_bypass_count += 1
                        stats.forced_bypass_tokens += block.token_count
                        forced_bypass_active = True
                        admission_blocked = True

                uncached_cost = sum(
                    self._estimated_recompute_cost(block) for block in request_blocks[matched_len:]
                )
                latency = (
                    uncached_cost
                    + lookup_blocks * self.lookup_cost_per_block
                    + per_request_evictions * self.eviction_cost_per_block
                )
                stats.record_latency(request.info, tokens_hit, latency, uncached_cost)
                self._memory_peak = max(self._memory_peak, self.total_resident_count)
                decode_start_outcome = decodes.start(now, request.true_output_length, duration)
                stats.decode_capacity_outcome.merge(decode_start_outcome)
                request_hit_capacity = (
                    request_hit_capacity
                    or decode_start_outcome.evictions > 0
                    or self.total_resident_count >= self.capacity_blocks
                )
                stats.occupancies.append(self.total_resident_count)
                stats.prefix_occupancies.append(self.resident_count)
                stats.decode_occupancies.append(self.decode_resident_count)
                self._recent_admission_pressure.append(float(request_hit_capacity))
                self._recent_miss_rates.append(
                    1.0 - tokens_hit / max(1, request.info.prompt_length)
                )
                self._emit_request_snapshot(
                    index=request_index,
                    now=now,
                    request=request,
                    request_blocks=request_blocks,
                    matched_len=matched_len,
                    hit_tokens=tokens_hit,
                    admissions=stats.admission_count - admission_count_before,
                    evictions=per_request_evictions + decode_start_outcome.evictions,
                    bypassed_tokens=(
                        stats.policy_bypass_tokens
                        - policy_bypass_tokens_before
                        + stats.forced_bypass_tokens
                        - forced_bypass_tokens_before
                    ),
                    latency=latency,
                    cumulative_hit_tokens=stats.hit_tokens,
                    cumulative_total_tokens=stats.total_tokens,
                    cumulative_evictions=stats.admission_capacity_outcome.evictions
                    + stats.decode_capacity_outcome.evictions,
                )
            stats.decode_capacity_outcome.merge(decodes.drain())
        except InvalidCandidateError as exc:
            return TrialMetrics(
                split=split,
                workload=workload,
                seed=seed,
                capacity_blocks=self.capacity_blocks,
                block_size_tokens=self.block_size_tokens,
                scoring_fn_complexity=scoring_fn_complexity,
                invalid=True,
                invalid_reason=str(exc),
                matched_lengths=tuple(stats.matched_lengths),
            )

        resident_admissions = [
            block for block in self.blocks.values() if block.resident and block.admission_tracked
        ]
        for block in resident_admissions:
            stats.admission_accounting.record(block, evicted=False)

        return stats.finish(
            split=split,
            workload=workload,
            seed=seed,
            scoring_fn_complexity=scoring_fn_complexity,
            capacity_blocks=self.capacity_blocks,
            block_size_tokens=self.block_size_tokens,
            arrival_steps=arrival_steps,
            memory_peak=self._memory_peak,
            decode_peak=self._decode_peak,
        )

    @property
    def resident_count(self) -> int:
        """Return the number of resident prefix blocks."""
        return len(self._tree.resident_hashes)

    @property
    def decode_resident_count(self) -> int:
        """Return the number of resident decode blocks."""
        return self._decode_resident_blocks

    @property
    def total_resident_count(self) -> int:
        """Return total resident prefix and decode blocks."""
        return self.resident_count + self.decode_resident_count

    def match_resident_prefix(self, blocks: list[_BlockState]) -> int:
        """Return the largest root-contiguous resident prefix length."""
        matched = 0
        for block in blocks:
            if not block.resident:
                break
            matched += 1
        return matched

    def _emit_request_snapshot(
        self,
        *,
        index: int,
        now: int,
        request: WorkloadRequest,
        request_blocks: list[_BlockState],
        matched_len: int,
        hit_tokens: int,
        admissions: int,
        evictions: int,
        bypassed_tokens: int,
        latency: float,
        cumulative_hit_tokens: int,
        cumulative_total_tokens: int,
        cumulative_evictions: int,
    ) -> None:
        """Emit a request-complete snapshot when observability is enabled."""
        if self.observer is None:
            return
        request_hashes = {block.prefix_hash for block in request_blocks}
        hit_hashes = {block.prefix_hash for block in request_blocks[:matched_len]}
        cache = tuple(
            CacheBlockSnapshot(
                block_id=f"{block.prefix_hash:016x}",
                parent_id=(f"{block.parent_hash:016x}" if block.parent_hash is not None else None),
                depth=block.depth,
                token_count=block.token_count,
                prefix_role=block.prefix_role,
                tenant_id=block.tenant_id,
                hit_count=block.hit_count,
                active_ref_count=block.active_ref_count,
                descendant_count=self._tree.descendant_counts.get(block.prefix_hash, 0),
                last_accessed_at=block.last_accessed_at,
                is_leaf=block.prefix_hash in self._tree.leaf_hashes,
                in_request=block.prefix_hash in request_hashes,
                hit_this_request=block.prefix_hash in hit_hashes,
            )
            for block in sorted(
                (self.blocks[prefix_hash] for prefix_hash in self._tree.resident_hashes),
                key=lambda value: (value.depth, value.prefix_hash),
            )
        )
        self.observer.on_request_complete(
            RequestSnapshot(
                index=index,
                now=now,
                request_id=request.info.request_id,
                tenant_id=request.info.tenant_id,
                priority=request.info.priority,
                request_type=request.info.request_type,
                prompt_blocks=len(request_blocks),
                prompt_tokens=request.info.prompt_length,
                matched_blocks=matched_len,
                hit_tokens=hit_tokens,
                admissions=admissions,
                evictions=evictions,
                bypassed_tokens=bypassed_tokens,
                resident_blocks=self.resident_count,
                capacity_blocks=self.capacity_blocks,
                latency_proxy=latency,
                cumulative_token_hit_rate=(cumulative_hit_tokens / max(1, cumulative_total_tokens)),
                cumulative_evictions=cumulative_evictions,
                cache=cache,
            )
        )

    def evict_block(self, prefix_hash: int) -> None:
        """Evict a resident leaf block; useful for direct simulator tests."""
        block = self.blocks[prefix_hash]
        if block.active_ref_count or block.resident_children:
            raise ValueError("only inactive resident leaves can be evicted")
        self._tree.remove_resident(block)

    def _admit_block(
        self,
        policy: PrefixKVPolicy,
        block: _BlockState,
        now: int,
        duration: int,
        future_reuse: _FutureReuseTracker,
        audit_future_reuse: _FutureReuseTracker,
        admission_accounting: _AdmissionAccounting,
    ) -> _AdmissionOutcome:
        if block.resident:
            self._tree.pin(block, now + duration)
            return _AdmissionOutcome(admitted=True)

        if block.parent_hash is not None:
            parent = self.blocks.get(block.parent_hash)
            if parent is None or not parent.resident:
                return _AdmissionOutcome()

        self._tree.make_resident(block)
        block.last_accessed_at = now
        release_at = now + duration
        self._tree.pin(block, release_at)
        capacity_outcome = _CapacityOutcome()
        while self.total_resident_count > self.capacity_blocks:
            outcome = self._evict_one(
                policy,
                now,
                future_reuse,
                audit_future_reuse,
                admission_accounting,
            )
            if outcome is None:
                self._tree.unpin(block)
                self._tree.cancel_release(block, release_at)
                self._tree.remove_resident(block)
                return _AdmissionOutcome(capacity=capacity_outcome)
            capacity_outcome.merge(outcome)
        block.admission_tracked = True
        return _AdmissionOutcome(admitted=True, capacity=capacity_outcome)

    def _evict_one(
        self,
        policy: PrefixKVPolicy,
        now: int,
        future_reuse: _FutureReuseTracker,
        audit_future_reuse: _FutureReuseTracker,
        admission_accounting: _AdmissionAccounting,
    ) -> _CapacityOutcome | None:
        """Evict one legal prefix leaf using the candidate policy."""
        evictable = self._tree.evictable_blocks()
        if not evictable:
            return None
        scored = []
        for candidate in evictable:
            info = self._info(candidate, now, future_reuse)
            scored.append(
                (
                    self._score(policy.score_eviction, info, now),
                    candidate.prefix_hash,
                    candidate,
                    info,
                )
            )
        if self.oracle_eviction:
            _, _, victim, _ = min(
                scored,
                key=lambda item: self._oracle_eviction_key(
                    item[2],
                    now,
                    audit_future_reuse,
                ),
            )
        else:
            _, _, victim, _ = max(scored, key=lambda item: (item[0], item[1]))
        victim_next_reuse = audit_future_reuse.next_distance(victim.prefix_hash, now)
        future_values = {
            candidate.prefix_hash: self._future_value_tokens(candidate, audit_future_reuse)
            for candidate in evictable
        }
        if self.eviction_decision_observer is not None:
            self.eviction_decision_observer.on_eviction_decision(
                EvictionDecisionSnapshot(
                    now=now,
                    victim_prefix_hash=victim.prefix_hash,
                    candidates=tuple(
                        EvictionCandidateSnapshot(
                            block=info,
                            score=score,
                            future_value_tokens=future_values[candidate.prefix_hash],
                            next_reuse_distance=audit_future_reuse.next_distance(
                                candidate.prefix_hash,
                                now,
                            ),
                        )
                        for score, _, candidate, info in scored
                    ),
                )
            )
        alternative_next_reuse = [
            audit_future_reuse.next_distance(candidate.prefix_hash, now)
            for candidate in evictable
            if candidate.prefix_hash != victim.prefix_hash
        ]
        furthest_alternative_reuse = max(
            (distance for distance in alternative_next_reuse if distance is not None),
            default=None,
        )
        outcome = _CapacityOutcome(evictions=1)
        minimum_future_value = min(future_values.values())
        value_regret = future_values[victim.prefix_hash] - minimum_future_value
        if value_regret > 0.0:
            outcome.value_weighted_avoidable_evictions = 1
            outcome.value_weighted_avoidable_eviction_regret_tokens = value_regret
        if (
            victim_next_reuse is not None
            and furthest_alternative_reuse is not None
            and victim_next_reuse < furthest_alternative_reuse
        ):
            outcome.avoidable_evictions = 1
            if (
                victim_next_reuse <= _SHORT_REUSE_DISTANCE_STEPS
                and furthest_alternative_reuse > _SHORT_REUSE_DISTANCE_STEPS
            ):
                outcome.avoidable_short_reuse_evictions = 1
        if self._tree.descendant_counts.get(victim.prefix_hash, 0) >= _HIGH_DESCENDANT_MIN_COUNT:
            outcome.high_descendant_evictions = 1
        admission_accounting.record(victim, evicted=True)
        self._evicted_hashes.add(victim.prefix_hash)
        self._last_evicted_at[victim.prefix_hash] = now
        self._tree.remove_resident(victim)
        return outcome

    def _admission_decision_values(
        self,
        block: _BlockState,
        audit_future_reuse: _FutureReuseTracker,
    ) -> tuple[float, float, bool]:
        """Return incoming value, cheapest displacement, and admission feasibility."""
        incoming_value = self._future_value_tokens(block, audit_future_reuse)
        required_evictions = max(0, self.total_resident_count + 1 - self.capacity_blocks)
        if required_evictions == 0:
            return incoming_value, 0.0, True
        candidate_values = sorted(
            self._future_value_tokens(candidate, audit_future_reuse)
            for candidate in self._admission_victim_candidates(block)
        )
        if len(candidate_values) < required_evictions:
            return incoming_value, 0.0, False
        return incoming_value, sum(candidate_values[:required_evictions]), True

    def _admission_victim_candidates(self, incoming: _BlockState) -> list[_BlockState]:
        """Return blocks that would remain legal victims after admitting `incoming`."""
        return [
            candidate
            for candidate in self._tree.evictable_blocks()
            if candidate.prefix_hash != incoming.parent_hash
        ]

    @staticmethod
    def _future_value_tokens(
        block: _BlockState,
        audit_future_reuse: _FutureReuseTracker,
    ) -> float:
        """Return the oracle upper bound on future token hits for one block."""
        remaining_reuse = audit_future_reuse.remaining_count(block.prefix_hash)
        return block.token_count * max(0.0, remaining_reuse or 0.0)

    def _oracle_eviction_key(
        self,
        block: _BlockState,
        now: int,
        audit_future_reuse: _FutureReuseTracker,
    ) -> tuple[float, float, int]:
        """Rank legal victims by future value, then furthest next use."""
        next_distance = audit_future_reuse.next_distance(block.prefix_hash, now)
        tie_distance = math.inf if next_distance is None else next_distance
        return (
            self._future_value_tokens(block, audit_future_reuse),
            -tie_distance,
            block.prefix_hash,
        )

    def _release_decode_blocks(self, count: int) -> None:
        self._decode_resident_blocks -= count

    def _allocate_decode_blocks(
        self,
        policy: PrefixKVPolicy,
        now: int,
        requested_blocks: int,
        future_reuse: _FutureReuseTracker,
        audit_future_reuse: _FutureReuseTracker,
        admission_accounting: _AdmissionAccounting,
    ) -> _CapacityOutcome:
        """Allocate non-evictable decode blocks, evicting prefix leaves as needed."""
        outcome = _CapacityOutcome(decode_blocks_requested=requested_blocks)
        if requested_blocks <= 0:
            return outcome
        self._decode_resident_blocks += requested_blocks
        while self.total_resident_count > self.capacity_blocks:
            eviction = self._evict_one(
                policy,
                now,
                future_reuse,
                audit_future_reuse,
                admission_accounting,
            )
            if eviction is None:
                break
            outcome.merge(eviction)
            outcome.decode_pressure_evictions += eviction.evictions
        overflow = max(0, self.total_resident_count - self.capacity_blocks)
        if overflow:
            self._decode_resident_blocks -= overflow
        self._decode_peak = max(self._decode_peak, self.decode_resident_count)
        self._memory_peak = max(self._memory_peak, self.total_resident_count)
        outcome.decode_allocation_failure_blocks = overflow
        outcome.decode_blocks_allocated = requested_blocks - overflow
        return outcome

    def _materialize_chain(self, request: WorkloadRequest, now: int) -> list[_BlockState]:
        return self._tree.materialize_chain(request, now)

    def _record_access(self, block: _BlockState, now: int) -> None:
        self._tree.record_access(block, now)

    def _info(
        self,
        block: _BlockState,
        now: int,
        future_reuse: _FutureReuseTracker,
    ) -> PrefixBlockInfo:
        return PrefixBlockInfo(
            block_id=block.block_id,
            prefix_hash=block.prefix_hash,
            parent_hash=block.parent_hash,
            depth=block.depth,
            start_token=block.start_token,
            end_token=block.end_token,
            token_count=block.token_count,
            tenant_id=block.tenant_id,
            created_at=block.created_at,
            last_accessed_at=block.last_accessed_at,
            hit_count=block.hit_count,
            descendant_count=self._tree.descendant_counts.get(block.prefix_hash, 0),
            active_ref_count=block.active_ref_count,
            estimated_recompute_cost=self._estimated_recompute_cost(block),
            prev_last_accessed_at=block.prev_last_accessed_at,
            last_access_gap=block.last_access_gap,
            access_gap_mean=(block.access_gap_mean if block.access_gap_sample_count >= 2 else None),
            access_gap_var=(
                max(
                    0.0,
                    block.access_gap_mean_square - block.access_gap_mean**2,
                )
                if block.access_gap_sample_count >= 2
                and block.access_gap_mean is not None
                and block.access_gap_mean_square is not None
                else None
            ),
            subtree_hit_rate=(
                self._subtree_hit_counts.get(block.prefix_hash, 0)
                / max(1, self._tree.subtree_access_counts.get(block.prefix_hash, 0))
            ),
            subtree_active_ref_count=self._subtree_active_ref_counts.get(
                block.prefix_hash,
                0,
            ),
            estimated_future_reuse=future_reuse.remaining_count(block.prefix_hash),
            estimated_next_reuse_distance=future_reuse.next_distance(block.prefix_hash, now),
        )

    def _estimated_recompute_cost(self, block: _BlockState) -> float:
        return block.end_token * self.prefill_cost_per_token

    def _score(self, func: Callable[[PrefixBlockInfo, int], float], *args) -> float:
        try:
            score = func(*args)
        except Exception as exc:  # pragma: no cover - exercised by tests
            raise InvalidCandidateError(f"{func.__name__} raised {type(exc).__name__}") from exc
        if isinstance(score, bool) or not isinstance(score, (float, int)):
            raise InvalidCandidateError(f"{func.__name__} returned non-numeric score")
        score = float(score)
        if not math.isfinite(score):
            raise InvalidCandidateError(f"{func.__name__} returned non-finite score")
        self._check_memory_limit()
        return score

    def _call_hook(self, func: Callable, *args) -> None:
        try:
            func(*args)
        except Exception as exc:  # pragma: no cover - defensive
            raise InvalidCandidateError(f"{func.__name__} raised {type(exc).__name__}") from exc
        self._check_memory_limit()

    def _check_memory_limit(self) -> None:
        if not self.max_memory_bytes or not tracemalloc.is_tracing():
            return
        _, peak_memory_bytes = tracemalloc.get_traced_memory()
        if peak_memory_bytes > self.max_memory_bytes:
            raise InvalidCandidateError(
                f"candidate used {peak_memory_bytes} bytes (> {self.max_memory_bytes})"
            )

    @staticmethod
    def _validate_policy(policy: PrefixKVPolicy) -> None:
        """Ensures missing hooks become structured invalid-candidate results."""
        required_methods = (
            "on_request_start",
            "score_admission",
            "score_eviction",
            "on_cache_hit",
            "on_cache_miss",
        )
        for method_name in required_methods:
            if not callable(getattr(policy, method_name, None)):
                raise InvalidCandidateError(f"policy must implement {method_name}()")
