"""Evaluate reserved hidden and probe panels."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prefix_cache_evolve.artifacts import write_json as _write_json
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.evaluation import PrefixKVCacheEvaluator
from prefix_cache_evolve.evaluators.verifier import (
    require_single_score_identity,
)
from prefix_cache_evolve.problems.prefix_kv_cache.candidate_panels import (
    HIDDEN_PANEL,
    PROBE_PANEL,
    CandidatePanelBuilder,
)
from prefix_cache_evolve.problems.prefix_kv_cache.experiment_reports import (
    evaluation_result_summary as _evaluation_result_summary,
)
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents import (
    build_current_incumbent as build_candidate,
)
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents.registry import (
    incumbent_record,
)

from .inputs import EvaluateBaselines, _resolve_candidate_program

_COMPACT_SEED_PATH = incumbent_record("historical_compact_20260607").source_path


def hidden_report(
    *,
    config: EvaluatorConfig,
    candidate_program: Path | None,
    baseline_names: tuple[str, ...],
    panels: CandidatePanelBuilder,
    evaluate_baselines: EvaluateBaselines,
) -> None:
    """Evaluate a candidate and baselines on the hidden split."""
    if candidate_program is None:
        print("default_candidate:")
        champion = PrefixKVCacheEvaluator(config, splits=HIDDEN_PANEL.splits)(build_candidate)
    else:
        candidate_path = _resolve_candidate_program(candidate_program)
        print(f"candidate={candidate_path}")
        champion = panels.evaluate(
            config,
            candidate_path,
            panel=HIDDEN_PANEL,
        )
    print(f"verifier_version={champion.verifier_version}")
    print(f"  combined_score={champion.combined_score:.3f}")
    results = evaluate_baselines(
        config,
        include_reporting=True,
        splits=HIDDEN_PANEL.splits,
        baseline_names=baseline_names,
    )
    for name, result in results.items():
        print(f"{name}: combined_score={result.combined_score:.3f}")


def probe_report(
    *,
    config: EvaluatorConfig,
    output_path: Path,
    candidate_program: Path | None,
    baseline_names: tuple[str, ...],
    panels: CandidatePanelBuilder,
    evaluate_baselines: EvaluateBaselines,
) -> dict[str, Any]:
    """Evaluate and report the quarantined structure-generalization probe."""
    candidate_path = _resolve_candidate_program(candidate_program or _COMPACT_SEED_PATH)
    results = panels.build_comparison(
        config,
        candidate_path,
        lambda: evaluate_baselines(
            config,
            include_reporting=True,
            splits=PROBE_PANEL.splits,
            baseline_names=baseline_names,
        ),
        panel=PROBE_PANEL,
    )
    identity = require_single_score_identity(
        results.values(),
        context="structure probe report",
    )
    payload = {
        "schema": "prefix-kv-cache-structure-probe-v1",
        "verifier_version": identity.verifier_version,
        "evaluation_context_sha256": identity.evaluation_context_sha256,
        "panel_sha256": identity.panel_sha256,
        "candidate": str(candidate_path),
        "selection_score_excludes_probe": True,
        "results": {name: _evaluation_result_summary(result) for name, result in results.items()},
    }
    _write_json(output_path, payload)
    print(f"structure_probe={output_path}")
    for name, result in sorted(
        results.items(), key=lambda item: item[1].combined_score, reverse=True
    ):
        print(f"{name}: probe_combined_score={result.combined_score:.3f}")
        for workload, metrics in result.workload_metrics.items():
            print(
                f"  {workload}: token_hit_rate={metrics['token_hit_rate']:.3f}, "
                f"block_hit_rate={metrics['block_hit_rate']:.3f}, "
                f"churn_per_1k={metrics['cache_churn_per_1k']:.1f}"
            )
    return payload
