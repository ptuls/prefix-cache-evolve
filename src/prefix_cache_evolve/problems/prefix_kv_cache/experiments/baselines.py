"""Compare baseline policies on fixed evaluation panels."""

from __future__ import annotations

from pathlib import Path

from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.verifier import (
    require_single_score_identity,
)
from prefix_cache_evolve.problems.prefix_kv_cache import reporting as baseline_reporting
from prefix_cache_evolve.problems.prefix_kv_cache.candidate_panels import (
    CandidatePanelBuilder,
)
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents.registry import (
    current_incumbent,
)
from prefix_cache_evolve.problems.prefix_kv_cache.reporting import (
    baseline_report_command as _baseline_report_command,
)

from .inputs import EvaluateBaselines, _resolve_candidate_program

_DEFAULT_SEED_PATH = current_incumbent("production").source_path
_QUICK_REPORT_WARNING = baseline_reporting.QUICK_REPORT_WARNING
_baseline_group = baseline_reporting.baseline_group
write_baseline_comparison_report = baseline_reporting.write_baseline_comparison_report


def _baseline_comparison_output_path(candidate_path: Path) -> Path:
    """Keep generated reports outside immutable promoted-incumbent bundles."""
    incumbent_root = _DEFAULT_SEED_PATH.parent.parent.resolve()
    if candidate_path.resolve().is_relative_to(incumbent_root):
        return (
            Path("artifacts")
            / "prefix_kv_cache_reports"
            / candidate_path.parent.name
            / "baseline_comparison.md"
        )
    return candidate_path.parent / "baseline_comparison.md"


def compare_baselines(
    *,
    config: EvaluatorConfig,
    quick: bool,
    capacity_sweep_blocks: tuple[int, ...],
    candidate_program: Path | None,
    config_file: str,
    baseline_names: tuple[str, ...],
    panels: CandidatePanelBuilder,
    evaluate_baselines: EvaluateBaselines,
) -> None:
    """Evaluate and print the candidate and registered baselines."""
    if quick:
        print(_QUICK_REPORT_WARNING)
    if candidate_program is None:
        results = evaluate_baselines(config, include_reporting=True, baseline_names=baseline_names)
    else:
        candidate_path = _resolve_candidate_program(candidate_program)
        results = panels.build_comparison(
            config,
            candidate_path,
            lambda: evaluate_baselines(
                config, include_reporting=True, baseline_names=baseline_names
            ),
        )
        report_path = _baseline_comparison_output_path(candidate_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_baseline_comparison_report(
            report_path,
            results,
            candidate_path=candidate_path,
            command=_baseline_report_command(
                quick=quick,
                capacity_sweep_blocks=capacity_sweep_blocks,
                candidate_program=candidate_program,
                config_file=config_file,
                baseline_names=baseline_names,
            ),
            quick=quick,
            config=config,
        )
        print(f"baseline_comparison={report_path}")
    print(
        "verifier_version="
        + require_single_score_identity(
            results.values(),
            context="baseline console report",
        ).verifier_version
    )
    for name, result in results.items():
        print(f"{name}: combined_score={result.combined_score:.3f} [{_baseline_group(name)}]")
        for capacity, metrics in result.capacity_metrics.items():
            print(
                "  "
                f"{capacity}: token_hit_rate={metrics['token_hit_rate']:.3f}, "
                f"block_hit_rate={metrics['block_hit_rate']:.3f}, "
                f"churn_per_1k={metrics['cache_churn_per_1k']:.1f}"
            )
        for workload, metrics in result.workload_metrics.items():
            print(
                "  "
                f"{workload}: token_hit_rate={metrics['token_hit_rate']:.3f}, "
                f"block_hit_rate={metrics['block_hit_rate']:.3f}, "
                f"churn_per_1k={metrics['cache_churn_per_1k']:.1f}"
            )


def write_baseline_plots(
    *, config: EvaluatorConfig, output_dir: Path, evaluate_baselines: EvaluateBaselines
) -> tuple[Path, ...]:
    """Write lightweight SVG plots for baseline comparison and debugging."""
    results = evaluate_baselines(config)
    return baseline_reporting.write_baseline_plot_files(output_dir, results)
