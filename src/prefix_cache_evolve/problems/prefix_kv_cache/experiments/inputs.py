"""Resolve candidate paths and define baseline evaluation dependencies."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.results import EvaluationResult
from prefix_cache_evolve.problems.prefix_kv_cache.candidate_panels import (
    SELECTION_PANEL,
)


class EvaluateBaselines(Protocol):
    """Select and evaluate a named subset of policies for an experiment."""

    def __call__(
        self,
        config: EvaluatorConfig,
        *,
        include_reporting: bool = False,
        splits: tuple[str, ...] = SELECTION_PANEL.splits,
        baseline_names: tuple[str, ...] = (),
    ) -> dict[str, EvaluationResult]:
        """Evaluate the requested suite."""
        ...


def _resolve_candidate_program(path: Path) -> Path:
    """Resolve an archived winner or an explicit source file."""
    if path.is_dir():
        path = path / "best_program.py"
    if not path.exists():
        raise FileNotFoundError(f"candidate program {path} does not exist")
    return path
