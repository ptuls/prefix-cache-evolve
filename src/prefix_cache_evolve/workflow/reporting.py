"""Human-readable reporting for completed evolution runs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from prefix_cache_evolve.workflow.execution import LeviRunResult


class EvolutionReporter:
    """Formats evolution results for terminal output."""

    def report(
        self,
        result: LeviRunResult,
        iterations: int,
        config_label: str,
    ) -> None:
        """Log a summary of one evolution result."""
        logger.info("\n{}", "=" * 60)
        logger.info("EVOLUTION SUMMARY")
        logger.info("{}", "=" * 60)
        logger.info("Config: {}", config_label)
        logger.info("Iterations: {}", iterations)
        metadata = getattr(result, "metadata", None) or {}
        verifier_version = metadata.get("verifier_version")
        if verifier_version is not None:
            logger.info("Verifier version: {}", verifier_version)
        evaluation_context = metadata.get("evaluation_context_sha256")
        if evaluation_context is not None:
            logger.info("Evaluation context: {}", evaluation_context)
        panel_sha = metadata.get("panel_sha256")
        if panel_sha is not None:
            logger.info("Panel SHA-256: {}", panel_sha)
        logger.info("Best score: {}", getattr(result, "best_score", "n/a"))
        logger.info("Evaluations: {}", getattr(result, "total_evaluations", "n/a"))
        if progress := metadata.get("search_progress"):
            logger.info("Search progress: {}", progress)
        total_cost = getattr(result, "total_cost", None)
        if total_cost is not None:
            logger.info("Levi reported cost: ${:.4f}", total_cost)
        self._report_run_cost(result)
        snippet = getattr(result, "best_program", "") or getattr(result, "best_code", "")
        logger.info("\nBest program snippet:\n{}...\n", snippet[:200])

    def _report_run_cost(self, result: LeviRunResult) -> None:
        metadata = getattr(result, "metadata", None) or {}
        run_cost = metadata.get("run_cost")
        if not run_cost:
            return

        logger.info(
            (
                "LLM usage: {} requests, {} prompt tokens "
                "({} cached), {} completion tokens, {} total tokens"
            ),
            run_cost.get("requests", 0),
            run_cost.get("prompt_tokens", 0),
            run_cost.get("cached_prompt_tokens", 0),
            run_cost.get("completion_tokens", 0),
            run_cost.get("total_tokens", 0),
        )

        estimated_cost_usd = run_cost.get("estimated_cost_usd")
        if estimated_cost_usd is None:
            logger.info("Estimated LLM cost (USD): n/a")
        else:
            logger.info("Estimated LLM cost (USD): ${:.4f}", estimated_cost_usd)

        summary_path = metadata.get("run_cost_summary_path")
        if summary_path:
            logger.info("Run cost summary: {}", summary_path)
