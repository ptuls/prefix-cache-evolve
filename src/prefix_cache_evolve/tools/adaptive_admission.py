"""Bounded online signals for adapting compact admission to prefix growth."""

from collections import deque
from itertools import pairwise

from prefix_cache_evolve.evaluators.contracts import PolicyFactory, PrefixBlockInfo, RequestInfo
from prefix_cache_evolve.tools.tune_compact import Parameters, TunableCompactPolicy


class ReuseHistory:
    """Track recurrence by depth and session continuation over recent requests."""

    def __init__(self, window: int = 16):
        if window < 1:
            raise ValueError("Window must be positive")
        self._depths: deque[int] = deque(maxlen=window)
        self._sessions: deque[tuple[int, int] | None] = deque(maxlen=window)
        self._current_depth = 0
        self.continuation = False

    def start(self, request: RequestInfo) -> None:
        """Freeze previous observations before scoring the next request."""
        if self._sessions:
            self._depths.append(self._current_depth)
        self._current_depth = 0
        key = (request.tenant_id, request.session_id) if request.session_id is not None else None
        self.continuation = key is not None and key in self._sessions
        self._sessions.append(key)

    @property
    def mostly_consecutive(self) -> bool:
        """Check whether a majority of adjacent requests share a known session."""
        repeated = sum(a is not None and a == b for a, b in pairwise(self._sessions))
        return 2 * repeated > len(self._sessions) - 1

    def observe(self, block: PrefixBlockInfo) -> None:
        """Count repeat accesses even if the prior admission was rejected."""
        if block.last_access_gap is not None:
            self._current_depth = max(self._current_depth, block.depth)

    @property
    def reuse_depth(self) -> int:
        """Return the deepest repeated prefix in the completed request window."""
        return max(self._depths, default=0)


class AdaptiveCompactPolicy(TunableCompactPolicy):
    """Discount depth costs within the empirically reusable prefix."""

    def __init__(self, parameters: Parameters, *, consecutive_only: bool = False):
        super().__init__(parameters)
        self.history = ReuseHistory()
        self._consecutive_only = consecutive_only
        self._enabled = False
        self._discount_depth = 0

    def on_request_start(self, request: RequestInfo, now: int) -> None:
        """Use recent reuse depth and allow continuing sessions to grow."""
        super().on_request_start(request, now)
        self.history.start(request)
        self._discount_depth = self.history.reuse_depth
        self._enabled = not self._consecutive_only or self.history.mostly_consecutive

    def on_cache_hit(self, block: PrefixBlockInfo, request: RequestInfo, now: int) -> None:
        """Observe resident recurrence."""
        super().on_cache_hit(block, request, now)
        self.history.observe(block)

    def on_cache_miss(self, block: PrefixBlockInfo, request: RequestInfo, now: int) -> None:
        """Observe recurrence beyond the resident prefix."""
        super().on_cache_miss(block, request, now)
        self.history.observe(block)

    def _admission_depth(self, block: PrefixBlockInfo) -> int:
        if self._enabled and (block.depth <= self._discount_depth or self.history.continuation):
            return 0
        return block.depth


def adaptive(parameters: Parameters, *, consecutive_only: bool = False) -> PolicyFactory:
    """Build fresh adaptive state for every trial."""

    def factory(capacity: int, size: int, seed: int | None) -> AdaptiveCompactPolicy:
        return AdaptiveCompactPolicy(parameters, consecutive_only=consecutive_only)

    return factory
