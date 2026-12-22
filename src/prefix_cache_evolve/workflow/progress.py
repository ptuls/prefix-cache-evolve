"""Track search progress independently of Levi's attempt budget."""

from collections import deque
from typing import Any

from prefix_cache_evolve.workflow.config import StoppingConfig


class SearchProgress:
    """Count completed trials and optionally stop a stalled or failing search."""

    def __init__(self, settings: StoppingConfig | None = None) -> None:
        self.settings = settings
        self.scored = self.failed = self.shifts = self.stale_shifts = 0
        self.last_gain = self.last_archive_change = 0
        self.reason: str | None = None
        self.shift_pending = False
        self._anchor: float | None = None
        self._recent: deque[bool] = deque(maxlen=settings.failure_window if settings else 0)

    def record(self, score: float | None, accepted: bool = False) -> None:
        """Record one evaluation. Errors consume budget but never fitness patience."""
        self._recent.append(score is None)
        if score is None:
            self.failed += 1
        else:
            self.scored += 1
            gain = self.settings.min_gain if self.settings else 0
            if self._anchor is None or (score > self._anchor and score >= self._anchor + gain):
                self._anchor = score
                self.last_gain = self.scored
            if accepted:
                self.last_archive_change = self.scored
        self._check()

    def shift(self, evaluations: list[dict[str, Any]]) -> None:
        """Only count events with a scored proposal, including their variants."""
        self.shift_pending = False
        scored = [row for row in evaluations if "score" in row and "error" not in row]
        if not scored:
            return
        self.shifts += 1
        self.stale_shifts = (
            0 if any(row.get("accepted") for row in scored) else self.stale_shifts + 1
        )
        self._check()

    def _check(self) -> None:
        settings = self.settings
        if settings is None or self.reason:
            return
        if len(self._recent) == settings.failure_window and (
            sum(self._recent) / settings.failure_window > settings.max_failure_rate
        ):
            self.reason = "high_failure_rate"
        elif (
            not self.shift_pending
            and self.scored - max(self.last_gain, self.last_archive_change) >= settings.patience
            and self.stale_shifts >= settings.stale_shifts
        ):
            self.reason = "stagnation"

    def summary(self) -> dict[str, Any]:
        """Return counters in scored-evaluation units for saved reports."""
        return {
            "attempts": self.scored + self.failed,
            "scored": self.scored,
            "failed": self.failed,
            "last_gain_at_score": self.last_gain,
            "last_archive_change_at_score": self.last_archive_change,
            "scored_shifts": self.shifts,
            "stale_shifts": self.stale_shifts,
            "early_stop": self.reason,
        }
