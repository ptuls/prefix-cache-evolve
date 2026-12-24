"""Evaluation orchestration for registered baseline suites."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

from prefix_cache_evolve.evaluators.baselines import (
    BASELINE_REGISTRY,
    PolicyFactory,
)
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.evaluation import PrefixKVCacheEvaluator
from prefix_cache_evolve.evaluators.results import EvaluationResult
from prefix_cache_evolve.evaluators.workloads import WorkloadRequest

Runner = Callable[[PolicyFactory], EvaluationResult]


def _prepare_generated(evaluator: PrefixKVCacheEvaluator) -> Runner:
    """Support injected evaluators that only implement the callable interface."""
    return evaluator.prepare() if hasattr(evaluator, "prepare") else evaluator


class BaselineCapabilities(Protocol):
    """Capabilities needed to configure one baseline evaluation."""

    def requires_future_reuse(self, name: str) -> bool:
        """Return whether the named baseline requires future-reuse metadata."""
        ...


@dataclass(frozen=True)
class BaselineSuiteEvaluator:
    """Evaluates baseline mappings without coupling callers to simulator setup."""

    capabilities: BaselineCapabilities = BASELINE_REGISTRY
    evaluator_factory: Callable[..., PrefixKVCacheEvaluator] = PrefixKVCacheEvaluator

    def evaluate(
        self,
        config: EvaluatorConfig,
        baselines: Mapping[str, PolicyFactory],
        *,
        splits: tuple[str, ...],
    ) -> dict[str, EvaluationResult]:
        """Evaluate each baseline on generated workloads."""
        return self._run(config, baselines, splits, _prepare_generated)

    def evaluate_requests(
        self,
        config: EvaluatorConfig,
        baselines: Mapping[str, PolicyFactory],
        requests: tuple[WorkloadRequest, ...],
        *,
        workload: str = "trace_replay",
        split: str = "validation",
        seed: int = 0,
    ) -> dict[str, EvaluationResult]:
        """Evaluate each baseline on a fixed request sequence."""

        def prepare(evaluator: PrefixKVCacheEvaluator) -> Runner:
            if hasattr(evaluator, "prepare_requests"):
                return evaluator.prepare_requests(
                    requests, workload=workload, split=split, seed=seed
                )
            return lambda factory: evaluator.evaluate_requests(
                factory, requests, workload=workload, split=split, seed=seed
            )

        return self._run(config, baselines, (split,), prepare)

    def _run(
        self,
        config: EvaluatorConfig,
        baselines: Mapping[str, PolicyFactory],
        splits: tuple[str, ...],
        prepare: Callable[[PrefixKVCacheEvaluator], Runner],
    ) -> dict[str, EvaluationResult]:
        # Never share oracle observations with a deployable baseline.
        panels: dict[bool, Runner] = {}
        results = {}
        for name, factory in baselines.items():
            oracle = self.capabilities.requires_future_reuse(name)
            # Custom factories may return stateful, single-use evaluators.
            if oracle not in panels or self.evaluator_factory is not PrefixKVCacheEvaluator:
                evaluator = self.evaluator_factory(
                    config, splits=splits, expose_future_reuse=oracle
                )
                panels[oracle] = prepare(evaluator)
            results[name] = panels[oracle](factory)
        return results


BASELINE_SUITE_EVALUATOR = BaselineSuiteEvaluator()


def select_baselines(
    baselines: Mapping[str, PolicyFactory], names: tuple[str, ...]
) -> dict[str, PolicyFactory]:
    """Select each requested baseline once and reject unknown programmatic names."""
    unknown = sorted(set(names) - baselines.keys())
    if unknown:
        raise ValueError("unknown report baselines: " + ", ".join(unknown))
    return {name: baselines[name] for name in dict.fromkeys(names or tuple(baselines))}
