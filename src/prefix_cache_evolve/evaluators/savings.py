"""Robust relative recomputation savings for matched replay panels."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean


def lower_cvar(deltas: Sequence[float], fraction: float) -> float:
    """Average the lowest fraction of samples including partial boundary mass."""
    if not 0 < fraction <= 1 or not deltas:
        raise ValueError("Expected a nonempty sample and tail fraction in (0, 1]")
    if not all(math.isfinite(value) for value in deltas):
        raise ValueError("Expected finite training deltas")
    ordered = sorted(deltas)
    mass = fraction * len(ordered)
    whole = math.floor(mass)
    total = math.fsum(ordered[:whole])
    if whole < len(ordered):
        total += (mass - whole) * ordered[whole]
    return total / mass


def compute_savings(candidate_misses: float, baseline_misses: float) -> float:
    """Return the fraction of baseline recomputation avoided on a fixed panel.

    With a perfect baseline, matching it earns zero and each extra missed
    token counts as a one-token shortfall.
    """
    if not all(math.isfinite(x) and x >= 0 for x in (baseline_misses, candidate_misses)):
        raise ValueError("Expected nonnegative finite miss counts")
    return (baseline_misses - candidate_misses) / max(1.0, baseline_misses)


@dataclass(frozen=True)
class SavingsFitness:
    """Aggregate relative reductions in missed tokens across training domains."""

    tail_fraction: float | None = None

    def __post_init__(self) -> None:
        if self.tail_fraction is not None and not 0 < self.tail_fraction <= 1:
            raise ValueError("Tail fraction must be in (0, 1]")

    def evaluate(self, savings: Sequence[float]) -> dict[str, float]:
        """Optionally average mean savings with lower-tail savings."""
        if not savings or not all(math.isfinite(value) for value in savings):
            raise ValueError("Expected finite training savings")
        average = mean(savings)
        if self.tail_fraction is None:
            return {"mean_savings": average, "fitness": average}
        tail = lower_cvar(savings, self.tail_fraction)
        return {"mean_savings": average, "lower_cvar": tail, "fitness": (average + tail) / 2}
