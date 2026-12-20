"""Schedule decode growth and release independently of prefix eviction policy."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

from prefix_cache_evolve.evaluators.simulator_support import _ActiveDecode, _CapacityOutcome


@dataclass
class DecodeScheduler:
    """Own the lifetime of generations sharing the prefix cache capacity."""

    enabled: bool
    active_tokens_per_step: int
    block_size_tokens: int
    release_expired: Callable[[int], None]
    release_blocks: Callable[[int], None]
    allocate: Callable[[int, int], _CapacityOutcome]
    _active_decodes: list[_ActiveDecode] = field(default_factory=list, init=False)
    _decode_step: int | None = field(default=None, init=False)

    def drain(self) -> _CapacityOutcome:
        """Finish pending generations at the end of the arrival stream."""
        if not self._active_decodes:
            return _CapacityOutcome()
        return self.advance(max(decode.release_at for decode in self._active_decodes))

    def advance(
        self,
        now: int,
    ) -> _CapacityOutcome:
        """Advance in-flight decode KV through the current logical step."""
        outcome = _CapacityOutcome()
        if not self.enabled:
            return outcome
        previous_step = self._decode_step
        first_step = now if previous_step is None else previous_step + 1
        for step in range(first_step, now + 1):
            if not self._active_decodes:
                break
            self.release_expired(step)
            retained_decodes = []
            for decode in self._active_decodes:
                if decode.release_at <= step:
                    self.release_blocks(decode.allocated_blocks)
                else:
                    retained_decodes.append(decode)
            self._active_decodes = retained_decodes
            outcome.merge(self._grow_decodes(step))
        self._decode_step = now
        return outcome

    def start(
        self,
        now: int,
        true_output_length: int,
        duration: int,
    ) -> _CapacityOutcome:
        """Start one decode and allocate its first generated KV blocks."""
        if not self.enabled:
            return _CapacityOutcome()
        self._active_decodes.append(
            _ActiveDecode(
                started_at=now,
                release_at=now + duration,
                total_tokens=max(0, true_output_length),
            )
        )
        return self._grow_decodes(now)

    def _grow_decodes(
        self,
        now: int,
    ) -> _CapacityOutcome:
        """Allocate newly generated decode blocks at one logical step."""
        outcome = _CapacityOutcome()
        for decode in self._active_decodes:
            generated_tokens = min(
                decode.total_tokens,
                max(0, now - decode.started_at + 1) * self.active_tokens_per_step,
            )
            target_blocks = math.ceil(generated_tokens / self.block_size_tokens)
            requested_blocks = max(0, target_blocks - decode.attempted_blocks)
            decode.attempted_blocks = target_blocks
            allocation = self.allocate(now, requested_blocks)
            decode.allocated_blocks += allocation.decode_blocks_allocated
            outcome.merge(allocation)
        return outcome
