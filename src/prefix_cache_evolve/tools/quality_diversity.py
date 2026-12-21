"""Seeded, regret-directed search over the compact policy's coefficients."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from statistics import mean

from prefix_cache_evolve.evaluators.contracts import PolicyFactory
from prefix_cache_evolve.evaluators.evaluation import PreparedPanel as Panel
from prefix_cache_evolve.evaluators.results import EvaluationResult
from prefix_cache_evolve.evaluators.verifier import require_single_score_identity
from prefix_cache_evolve.tools.eviction_guidance import MOVES, EvictionAudit
from prefix_cache_evolve.tools.tune_compact import (
    DEFAULT_PARAMETERS,
    Parameters,
    TunableCompactPolicy,
    _sample_parameters,
)


@dataclass(frozen=True)
class Performance:
    """Comparable per-domain averages with separate admission and eviction costs."""

    score: float
    hit_rate: float
    worst_quarter: float
    churn: float
    fairness_gap: float
    admission_rate: float
    accept_regret: float
    reject_regret: float
    eviction_regret: float
    recompute_tokens: float = 0.0

    @property
    def objectives(self) -> tuple[float, ...]:
        """Orient all Pareto objectives toward maximization."""
        return self.hit_rate, self.worst_quarter, -self.churn, -self.fairness_gap

    @property
    def cell(self) -> tuple[int, int]:
        """Group policies by admission fraction and eviction pressure."""
        return min(9, int(self.admission_rate * 10)), int(self.churn // 250)


def measure(result: EvaluationResult) -> Performance:
    """Summarize one domain, weighting its trials equally."""
    if not result.success or not result.trials:
        raise ValueError("A transfer panel failed or returned no trials")
    trials = result.trials
    return Performance(
        score=result.combined_score,
        recompute_tokens=sum(t.recompute_tokens for t in trials),
        hit_rate=mean(t.token_hit_rate for t in trials),
        worst_quarter=mean(t.worst_quarter_token_hit_rate for t in trials),
        churn=mean(t.cache_churn_per_1k for t in trials),
        fairness_gap=mean(t.tenant_fairness_penalty for t in trials),
        admission_rate=mean(t.admission_rate for t in trials),
        accept_regret=mean(t.avoidable_admission_regret_token_rate for t in trials),
        reject_regret=mean(t.avoidable_rejection_regret_token_rate for t in trials),
        eviction_regret=mean(t.value_weighted_avoidable_eviction_regret_token_rate for t in trials),
    )


def compact(parameters: Parameters) -> PolicyFactory:
    """Construct independent state for each simulation."""

    def factory(capacity: int, size: int, seed: int | None) -> TunableCompactPolicy:
        return TunableCompactPolicy(parameters)

    return factory


def mutate(
    parent: Parameters,
    metrics: Performance,
    rng: random.Random,
    gains: dict[tuple[str, float], float] | None = None,
) -> Parameters:
    """Target the dominant measured regret with occasional unrestricted exploration."""
    if rng.random() < 0.2:
        return _sample_parameters(rng)
    admission = metrics.accept_regret + metrics.reject_regret
    if gains:
        move = max(gains, key=gains.__getitem__)
        if gains[move] > 0 and (
            metrics.eviction_regret > admission
            or rng.random()
            < metrics.eviction_regret / max(1e-12, admission + metrics.eviction_regret)
        ):
            key, factor = move
            return replace(parent, **{key: getattr(parent, key) * factor})
    if admission == 0:
        return _sample_parameters(rng)
    direction = 1 if metrics.accept_regret > metrics.reject_regret else -1
    return replace(
        parent,
        admission_threshold=max(
            0.01, parent.admission_threshold + direction * rng.uniform(0.05, 0.4)
        ),
    )


def dominates(left: Performance, right: Performance) -> bool:
    """Test strict Pareto dominance across hit, tail, churn, and fairness."""
    return left.objectives != right.objectives and all(
        a >= b for a, b in zip(left.objectives, right.objectives, strict=True)
    )


Selection = Callable[[dict[str, Performance]], dict[str, float]]


def composite_fitness(domains: dict[str, Performance]) -> dict[str, float]:
    """Use the original mean domain score as the control."""
    return {"fitness": mean(item.score for item in domains.values())}


def evolve(
    panels: dict[str, Panel],
    seed: int,
    budget: int,
    *,
    select: Selection = composite_fitness,
    references: dict[str, EvaluationResult] | None = None,
) -> tuple[Parameters, dict]:
    """Retain a score elite per behavior cell and a global Pareto frontier."""
    rng = random.Random(seed)
    population: dict[Parameters, Performance] = {}
    fitness: dict[Parameters, float] = {}
    archive: dict[tuple[int, int], Parameters] = {}
    frontier: list[Parameters] = []
    history = []
    guidance: dict[Parameters, dict[tuple[str, float], float]] = {}
    if not panels or budget < 1:
        raise ValueError("Search requires training domains and a positive budget")
    if references is not None and references.keys() != panels.keys():
        raise ValueError("Panel references must match the training domains")
    for index in range(budget):
        parent = None
        if index == 0:
            candidate = DEFAULT_PARAMETERS
        elif index == 1:
            # Both depth costs are strictly positive in the random sampler.
            candidate = replace(
                DEFAULT_PARAMETERS, admission_deep_penalty=0.0, admission_depth_threshold=0.0
            )
        else:
            pool = frontier if index % 2 else list(archive.values())
            parent = rng.choice(pool)
            candidate = mutate(parent, population[parent], rng, guidance[parent])
            if candidate in population:
                candidate = _sample_parameters(rng)
        measurements = []
        estimates = []
        for name, panel in panels.items():
            audit = EvictionAudit(candidate)
            result = panel(audit.factory, eviction_observer=audit)
            if references is not None:
                require_single_score_identity(
                    (references[name], result), context=f"training domain {name}"
                )
            measurements.append(measure(result))
            estimates.append(audit.rates(result))
        guidance[candidate] = {move: mean(domain[move] for domain in estimates) for move in MOVES}
        metrics = Performance(
            **{
                field: mean(getattr(item, field) for item in measurements)
                for field in asdict(measurements[0])
            }
        )
        domains = dict(zip(panels, measurements, strict=True))
        breakdown = select(domains)
        fitness[candidate] = breakdown["fitness"]
        population[candidate] = metrics
        incumbent = archive.get(metrics.cell)
        if incumbent is None or fitness[candidate] > fitness[incumbent]:
            archive[metrics.cell] = candidate
        if not any(
            dominates(population[p], metrics)
            or (population[p].objectives == metrics.objectives and fitness[p] >= fitness[candidate])
            for p in frontier
        ):
            frontier = [
                p
                for p in frontier
                if not dominates(metrics, population[p])
                and population[p].objectives != metrics.objectives
            ]
            frontier.append(candidate)
        history.append(
            {
                "parameters": asdict(candidate),
                "parent": asdict(parent) if parent else None,
                "metrics": asdict(metrics),
                "selection": breakdown,
                "eviction_estimates": [
                    {"weight": key, "factor": factor, "net_regret_reduction_rate": gain}
                    for (key, factor), gain in guidance[candidate].items()
                ],
                "domains": {name: asdict(value) for name, value in domains.items()},
            }
        )
    winner = max(population, key=fitness.__getitem__)
    return winner, {
        "history": history,
        "pareto": [asdict(p) for p in frontier],
        "elites": [{"cell": cell, "parameters": asdict(p)} for cell, p in sorted(archive.items())],
    }
