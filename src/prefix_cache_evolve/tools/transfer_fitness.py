"""Selection fitness for equally weighted training domains."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean

from prefix_cache_evolve.evaluators.savings import (
    SavingsFitness as SavingsFitness,
)
from prefix_cache_evolve.evaluators.savings import (
    compute_savings as compute_savings,
)
from prefix_cache_evolve.evaluators.savings import (
    lower_cvar as lower_cvar,
)
from prefix_cache_evolve.tools.quality_diversity import Performance, composite_fitness


@dataclass(frozen=True)
class RiskFitness:
    """Score baseline-relative hit rates with explicit downside aversion."""

    tail_fraction: float = 0.2
    tail_weight: float = 0.4
    regression_weight: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.tail_fraction <= 1:
            raise ValueError("Tail fraction must be in (0, 1]")
        if not 0 <= self.tail_weight <= 1:
            raise ValueError("Tail weight must be in [0, 1]")
        if not math.isfinite(self.regression_weight) or self.regression_weight < 0:
            raise ValueError("Regression weight must be finite and nonnegative")

    def evaluate(self, deltas: Sequence[float]) -> dict[str, float]:
        """Use fractional mass at the CVaR boundary and charge each shortfall."""
        tail = lower_cvar(deltas, self.tail_fraction)
        average = mean(deltas)
        penalty = self.regression_weight * mean(max(0.0, -delta) for delta in deltas)
        return {
            "mean_delta": average,
            "lower_cvar": tail,
            "regression_penalty": penalty,
            "fitness": (1 - self.tail_weight) * average + self.tail_weight * tail - penalty,
        }


@dataclass(frozen=True)
class FoldSelection:
    """Bind a selection strategy to the training references for one fold."""

    objective: str | RiskFitness | SavingsFitness
    reference_hits: dict[str, float] | None = None
    lru_misses: dict[str, float] | None = None

    def __call__(self, domains: dict[str, Performance]) -> dict[str, float]:
        """Rank a candidate using only the matching training domains."""
        if isinstance(self.objective, RiskFitness):
            if self.reference_hits is None or self.reference_hits.keys() != domains.keys():
                raise ValueError("Expected hit references for exactly the training domains")
            return self.objective.evaluate(
                [value.hit_rate - self.reference_hits[name] for name, value in domains.items()]
            )
        if isinstance(self.objective, SavingsFitness):
            if self.lru_misses is None or self.lru_misses.keys() != domains.keys():
                raise ValueError("Expected LRU misses for exactly the training domains")
            return self.objective.evaluate(
                [
                    compute_savings(value.recompute_tokens, self.lru_misses[name])
                    for name, value in domains.items()
                ]
            )
        if self.objective == "token-hit":
            return {"fitness": mean(value.hit_rate for value in domains.values())}
        if self.objective == "current":
            return composite_fitness(domains)
        raise ValueError("Unknown fitness objective")
