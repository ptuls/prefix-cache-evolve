"""Measure score-weight sensitivity and block-size robustness."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from prefix_cache_evolve.evaluators.baseline_suite import (
    BaselineSuiteEvaluator,
)
from prefix_cache_evolve.evaluators.baselines import BASELINES
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.evaluation import PrefixKVCacheEvaluator
from prefix_cache_evolve.evaluators.results import EvaluationResult
from prefix_cache_evolve.evaluators.verifier import (
    require_single_score_identity,
    require_single_verifier_version,
)
from prefix_cache_evolve.problems.prefix_kv_cache import reporting as baseline_reporting
from prefix_cache_evolve.problems.prefix_kv_cache.candidate_panels import (
    VALIDATION_PANEL,
    CandidatePanelBuilder,
)
from prefix_cache_evolve.problems.prefix_kv_cache.cli_options import (
    capacity_blocks_for_token_tiers as _capacity_blocks_for_token_tiers,
)
from prefix_cache_evolve.problems.prefix_kv_cache.cli_options import (
    format_int_tuple as _format_int_tuple,
)
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents.registry import (
    current_incumbent,
)

from .inputs import EvaluateBaselines, _resolve_candidate_program

_DEFAULT_SEED_PATH = current_incumbent("production").source_path
_BLOCK_SIZE_ROBUSTNESS_BASELINES = ("vllm_apc", "tinylfu_lru", "lru")
_QUICK_REPORT_WARNING = baseline_reporting.QUICK_REPORT_WARNING
_SENSITIVITY_WEIGHTS = (
    "churn_weight",
    "underfill_weight",
    "wasted_admission_weight",
    "avoidable_eviction_weight",
    "fairness_weight",
)
_SENSITIVITY_FACTORS = (0.0, 0.5, 1.0, 1.5, 2.0)


def _score_weight_sensitivity_rows(
    results: dict[str, EvaluationResult],
    config: EvaluatorConfig,
    *,
    weights: tuple[str, ...] = _SENSITIVITY_WEIGHTS,
    factors: tuple[float, ...] = _SENSITIVITY_FACTORS,
) -> list[dict[str, Any]]:
    """Rescore fixed trials over one-at-a-time score-weight perturbations."""
    rows = []
    for weight in weights:
        base_value = float(getattr(config, weight))
        for factor in factors:
            variant = config.with_updates(**{weight: base_value * factor})
            rescored_results = {}
            for name, result in results.items():
                complexity = int(result.candidate_metadata.get("scoring_fn_complexity", 0))
                rescored_results[name] = PrefixKVCacheEvaluator(variant).rescore_trials(
                    result.trials,
                    scoring_fn_complexity=complexity,
                )
            identity = require_single_score_identity(
                rescored_results.values(),
                context=f"score-weight sensitivity {weight} x {factor}",
            )
            rescored = {name: result.combined_score for name, result in rescored_results.items()}
            ranking = sorted(rescored, key=lambda name: rescored[name], reverse=True)
            rows.append(
                {
                    "verifier_version": identity.verifier_version,
                    "evaluation_context_sha256": identity.evaluation_context_sha256,
                    "panel_sha256": identity.panel_sha256,
                    "weight": weight,
                    "base_value": base_value,
                    "factor": factor,
                    "candidate_score": rescored.get("candidate", float("nan")),
                    "candidate_rank": (
                        ranking.index("candidate") + 1 if "candidate" in ranking else 0
                    ),
                    "best_policy": ranking[0],
                    "scores": rescored,
                }
            )
    return rows


def write_score_weight_sensitivity_report(
    *,
    config: EvaluatorConfig,
    output_path: Path,
    candidate_program: Path,
    panels: CandidatePanelBuilder,
    evaluate_baselines: EvaluateBaselines,
) -> Path:
    """Evaluate rank sensitivity to the verifier's principal penalty weights."""
    candidate_path = _resolve_candidate_program(candidate_program)
    results = panels.build_comparison(
        config,
        candidate_path,
        lambda: evaluate_baselines(config),
    )
    verifier_version = require_single_score_identity(
        results.values(),
        context="score-weight sensitivity report",
    ).verifier_version
    rows = _score_weight_sensitivity_rows(results, config)
    lines = [
        "# Prefix KV-Cache Score-Weight Sensitivity",
        "",
        f"Candidate: `{candidate_path}`",
        "",
        f"Verifier: `{verifier_version}`",
        "",
        (
            "Each row rescales one score weight while holding all simulator trials "
            "and other weights fixed. This isolates objective sensitivity from "
            "workload randomness."
        ),
        "",
        "| Weight | Base | Factor | Candidate score | Candidate rank | Best policy |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['weight']}` | {row['base_value']:.4g} | "
            f"{row['factor']:.1f} | {row['candidate_score']:.3f} | "
            f"{row['candidate_rank']} | `{row['best_policy']}` |"
        )
    lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"score_weight_sensitivity={output_path}")
    return output_path


def write_block_size_robustness_report(
    *,
    base: EvaluatorConfig,
    output_path: Path,
    candidate_program: Path | None,
    quick: bool,
    block_sizes: tuple[int, ...],
    panels: CandidatePanelBuilder,
    suite: BaselineSuiteEvaluator,
) -> Path:
    """Compare the incumbent and credibility baselines at fixed token capacities."""
    candidate_path = _resolve_candidate_program(candidate_program or _DEFAULT_SEED_PATH)
    capacity_tokens = base.effective_capacity_tokens()
    rows = []
    panel_builder = panels
    for block_size_tokens in block_sizes:
        capacity_blocks = _capacity_blocks_for_token_tiers(
            capacity_tokens,
            block_size_tokens=block_size_tokens,
        )
        config = base.with_updates(
            capacity_blocks=capacity_blocks[0],
            capacity_sweep_blocks=capacity_blocks,
            block_size_tokens=block_size_tokens,
        )
        results = panel_builder.build_comparison(
            config,
            candidate_path,
            lambda: suite.evaluate(
                config,
                {name: BASELINES[name] for name in _BLOCK_SIZE_ROBUSTNESS_BASELINES},
                splits=VALIDATION_PANEL.splits,
            ),
            panel=VALIDATION_PANEL,
        )
        for name, result in results.items():
            validation = result.split_metrics["validation"]
            complexity_cost = float(result.score_breakdown.get("complexity_cost", 0.0))
            rows.append(
                {
                    "verifier_version": result.verifier_version,
                    "evaluation_context_sha256": result.evaluation_context_sha256,
                    "panel_sha256": result.panel_sha256,
                    "block_size_tokens": block_size_tokens,
                    "capacity_blocks": capacity_blocks,
                    "capacity_tokens": capacity_tokens,
                    "policy": name,
                    "combined_score": result.combined_score,
                    "raw_score_before_complexity": result.combined_score + complexity_cost,
                    "complexity_cost": complexity_cost,
                    "token_hit_rate": float(validation["token_hit_rate"]),
                    "block_hit_rate": float(validation["block_hit_rate"]),
                    "worst_quarter_token_hit_rate": float(
                        validation["worst_quarter_token_hit_rate"]
                    ),
                    "policy_underfill_rate": float(validation["policy_underfill_rate"]),
                    "cache_churn_per_1k": float(validation["cache_churn_per_1k"]),
                }
            )

    verifier_version = require_single_verifier_version(
        rows,
        context="block-size robustness report",
    )
    identities = {
        block_size: require_single_score_identity(
            (row for row in rows if row["block_size_tokens"] == block_size),
            context=f"block-size robustness {block_size}-token comparison",
        )
        for block_size in block_sizes
    }
    lines = [
        "# Prefix KV-Cache Block-Size Robustness",
        "",
        f"Candidate: `{candidate_path}`",
        "",
        f"Verifier: `{verifier_version}`",
        "",
        "Evaluation contexts: "
        + ", ".join(
            f"`{block_size}={identity.evaluation_context_sha256}`"
            for block_size, identity in identities.items()
        ),
        "",
        "Panels: "
        + ", ".join(
            f"`{block_size}={identity.panel_sha256}`" for block_size, identity in identities.items()
        ),
        "",
        (
            "Each block size replays identical synthetic token streams and preserves "
            "the same cache-capacity tiers in tokens. The production-oriented primary "
            f"setting is `{base.block_size_tokens}` tokens per block."
        ),
        "",
        (
            f"Canonical workload token granularity: "
            f"`{base.effective_workload_token_granularity()}`. "
            f"Capacity tiers: `{capacity_tokens}` tokens."
        ),
        "",
    ]
    if quick:
        lines.extend([f"> **{_QUICK_REPORT_WARNING}**", ""])
    lines.extend(
        [
            "## Candidate Summary",
            "",
            "| Block size | Candidate score | Raw before complexity | Complexity cost | "
            "Rank | Best policy | Gap to best | Validation token hit | Churn per 1k |",
            "|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for block_size_tokens in block_sizes:
        block_rows = [row for row in rows if row["block_size_tokens"] == block_size_tokens]
        ranked = sorted(
            block_rows,
            key=lambda row: cast(float, row["combined_score"]),
            reverse=True,
        )
        candidate = next(row for row in block_rows if row["policy"] == "candidate")
        candidate_rank = next(
            rank for rank, row in enumerate(ranked, start=1) if row["policy"] == "candidate"
        )
        best = ranked[0]
        candidate_score = cast(float, candidate["combined_score"])
        best_score = cast(float, best["combined_score"])
        lines.append(
            f"| {block_size_tokens} | {candidate_score:.3f} | "
            f"{candidate['raw_score_before_complexity']:.3f} | "
            f"{candidate['complexity_cost']:.3f} | "
            f"{candidate_rank} / {len(ranked)} | `{best['policy']}` | "
            f"{candidate_score - best_score:.3f} | "
            f"{candidate['token_hit_rate']:.3f} | "
            f"{candidate['cache_churn_per_1k']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Detailed Results",
            "",
            "| Block size | Capacity blocks | Capacity tokens | Policy | Score | "
            "Raw before complexity | Complexity cost | Validation token hit | "
            "Validation block hit | Worst-quarter hit | Policy underfill | Churn per 1k |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['block_size_tokens']} | "
            f"{_format_int_tuple(cast(tuple[int, ...], row['capacity_blocks']))} | "
            f"{_format_int_tuple(cast(tuple[int, ...], row['capacity_tokens']))} | "
            f"`{row['policy']}` | {row['combined_score']:.3f} | "
            f"{row['raw_score_before_complexity']:.3f} | "
            f"{row['complexity_cost']:.3f} | "
            f"{row['token_hit_rate']:.3f} | {row['block_hit_rate']:.3f} | "
            f"{row['worst_quarter_token_hit_rate']:.3f} | "
            f"{row['policy_underfill_rate']:.3f} | "
            f"{row['cache_churn_per_1k']:.1f} |"
        )
    lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"block_size_robustness={output_path}")
    return output_path
