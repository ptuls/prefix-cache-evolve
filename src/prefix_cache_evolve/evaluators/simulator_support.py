"""State, accounting, and tracking support for the KV-cache simulator."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Iterable

from prefix_cache_evolve.evaluators.admission import _AdmissionAccounting as _AdmissionAccounting
from prefix_cache_evolve.evaluators.admission import _AdmissionAudit as _AdmissionAudit
from prefix_cache_evolve.evaluators.admission import _correlation as _correlation
from prefix_cache_evolve.evaluators.cache import _BlockState as _BlockState
from prefix_cache_evolve.evaluators.utilities import (
    request_prefix_hashes as _request_prefix_hashes,
)
from prefix_cache_evolve.evaluators.workloads import WorkloadRequest


def _request_arrival_steps(requests: tuple[WorkloadRequest, ...]) -> tuple[int, ...]:
    """Returns monotonic logical arrival times, preserving sequential defaults."""
    arrival_steps = []
    previous_step = -1
    for request_index, request in enumerate(requests):
        arrival_step = request_index if request.arrival_step is None else request.arrival_step
        if arrival_step < previous_step:
            raise ValueError("workload arrival steps must be monotonic")
        arrival_steps.append(arrival_step)
        previous_step = arrival_step
    return tuple(arrival_steps)


def _window_mean(values: Iterable[float]) -> float:
    """Return the mean of a bounded online window, or zero before observations."""
    values = tuple(values)
    return sum(values) / len(values) if values else 0.0


@dataclass
class _CapacityOutcome:
    """Capacity effects produced outside one prompt admission."""

    evictions: int = 0
    high_descendant_evictions: int = 0
    avoidable_evictions: int = 0
    avoidable_short_reuse_evictions: int = 0
    value_weighted_avoidable_evictions: int = 0
    value_weighted_avoidable_eviction_regret_tokens: float = 0.0
    decode_blocks_requested: int = 0
    decode_blocks_allocated: int = 0
    decode_allocation_failure_blocks: int = 0
    decode_pressure_evictions: int = 0

    def merge(self, other: _CapacityOutcome) -> None:
        """Accumulate another capacity outcome."""
        self.evictions += other.evictions
        self.high_descendant_evictions += other.high_descendant_evictions
        self.avoidable_evictions += other.avoidable_evictions
        self.avoidable_short_reuse_evictions += other.avoidable_short_reuse_evictions
        self.value_weighted_avoidable_evictions += other.value_weighted_avoidable_evictions
        self.value_weighted_avoidable_eviction_regret_tokens += (
            other.value_weighted_avoidable_eviction_regret_tokens
        )
        self.decode_blocks_requested += other.decode_blocks_requested
        self.decode_blocks_allocated += other.decode_blocks_allocated
        self.decode_allocation_failure_blocks += other.decode_allocation_failure_blocks
        self.decode_pressure_evictions += other.decode_pressure_evictions


@dataclass
class _AdmissionOutcome:
    """Result of one accepted admission attempt."""

    admitted: bool = False
    capacity: _CapacityOutcome = field(default_factory=_CapacityOutcome)


@dataclass
class _ActiveDecode:
    """Decode KV allocation state for one in-flight request."""

    started_at: int
    release_at: int
    total_tokens: int
    attempted_blocks: int = 0
    allocated_blocks: int = 0


class _FutureReuseTracker:
    """Live future-reuse metadata for oracle-style reporting baselines."""

    def __init__(
        self,
        requests: tuple[WorkloadRequest, ...],
        *,
        block_size_tokens: int,
        enabled: bool,
    ) -> None:
        self.enabled = enabled
        self._remaining_counts: dict[int, int] = {}
        self._future_positions: dict[int, deque[int]] = {}
        if not enabled:
            return

        arrival_steps = _request_arrival_steps(requests)
        for now, request in zip(arrival_steps, requests, strict=True):
            for prefix_hash in _request_prefix_hashes(request, block_size_tokens):
                self._remaining_counts[prefix_hash] = self._remaining_counts.get(prefix_hash, 0) + 1
                self._future_positions.setdefault(prefix_hash, deque()).append(now)

    def advance(self, blocks: list[_BlockState], now: int) -> None:
        if not self.enabled:
            return
        for block in blocks:
            prefix_hash = block.prefix_hash
            self._remaining_counts[prefix_hash] = max(
                0,
                self._remaining_counts.get(prefix_hash, 0) - 1,
            )
            positions = self._future_positions.get(prefix_hash)
            if positions:
                positions.popleft()

    def remaining_count(self, prefix_hash: int) -> float | None:
        if not self.enabled:
            return None
        return float(self._remaining_counts.get(prefix_hash, 0))

    def next_distance(self, prefix_hash: int, now: int) -> float | None:
        if not self.enabled:
            return None
        positions = self._future_positions.get(prefix_hash) or ()
        if not positions:
            return math.inf
        return float(max(0, positions[0] - now))
