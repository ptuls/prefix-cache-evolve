"""Exercise independent algorithm discovery and local refinement."""

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from prefix_cache_evolve.problems.prefix_kv_cache import evaluator, runner
from prefix_cache_evolve.problems.prefix_kv_cache.candidate_panels import CandidatePanelBuilder
from prefix_cache_evolve.problems.prefix_kv_cache.configuration import (
    load_evaluator_config,
    prefix_kv_config_environment,
)
from prefix_cache_evolve.tools.refine_policy import variants
from prefix_cache_evolve.workflow.execution import (
    LeviScoreFunction,
    _enable_levi_source_evaluation,
    _evaluate_levi_code,
)
from tests.support import score_identity

CONFIG = Path("configs/prefix_kv_cache_paradigm.yaml")
SEEDS = Path(evaluator.__file__).parent / "seeds"


def test_discovery_scores_visible_trials_only() -> None:
    with prefix_kv_config_environment(CONFIG, quick=True):
        for name in ("minimal_lru", "shadow_experts"):
            result = evaluator.evaluate_source((SEEDS / f"{name}.py").read_text())
            metrics = result.metrics
            assert metrics["success"], metrics
            assert set(result.artifacts["split_metrics"]) == {"train", "validation"}
            assert metrics["combined_score"] == pytest.approx(
                (metrics["mean_savings"] + metrics["lower_cvar_savings"]) / 2
            )
            assert len(metrics["feedback_per_example"]) == 5
            if name == "minimal_lru":
                assert metrics["combined_score"] == 0
            assert metrics["charged_combined_score"] != metrics["combined_score"]


def test_frozen_winner_has_separate_probe_verification(tmp_path: Path) -> None:
    source = (SEEDS / "minimal_lru.py").read_text()
    with prefix_kv_config_environment(CONFIG, quick=True):
        evaluated = evaluator.evaluate_source(source)
    config = load_evaluator_config(CONFIG).with_updates(
        request_count=36, seeds=(3,), family_request_multipliers={}
    )
    directory = runner.save_run_artifacts(
        SimpleNamespace(
            best_program=source, metrics=evaluated.metrics, artifacts=evaluated.artifacts
        ),
        tmp_path,
        iterations=1,
        config_label="test",
        report_config=config,
        report_config_file=str(CONFIG),
        baseline_names=("lru",),
    )
    summary = json.loads((directory / "run_summary.json").read_text())
    verified = json.loads((directory / "winner_verification.json").read_text())
    assert summary["panel_sha256"] == summary["workload_manifest"]["panel_sha256"]
    assert verified["panel_sha256"] != summary["panel_sha256"]
    assert set(verified["split_metrics"]) == {"train", "validation", "probe"}
    assert (directory / "baseline_comparison.md").is_file()


@pytest.mark.parametrize("error", [TimeoutError, FileNotFoundError])
def test_failed_winner_audit_preserves_completed_search(tmp_path, monkeypatch, error):
    config = load_evaluator_config(CONFIG)
    if error is FileNotFoundError:
        config = config.with_updates(
            trace_workloads=[
                {
                    "path": str(tmp_path / "missing.jsonl"),
                    "family": "missing_probe",
                    "split": "probe",
                    "sha256": "a" * 64,
                    "block_size_tokens": config.block_size_tokens,
                    "request_count": 10,
                }
            ]
        )
    calls = []

    def timeout(self, config, candidate_path, **kwargs):
        calls.append(candidate_path)
        directory = candidate_path.parent
        for name in (
            "metrics.json",
            "metadata.json",
            "artifacts.json",
            "config_snapshot.yaml",
            "workload_manifest.json",
        ):
            assert (directory / name).is_file()
        summary = json.loads((directory / "run_summary.json").read_text())
        assert summary["total_cost"] == 1.25
        assert summary["runtime_seconds"] == 42
        raise TimeoutError("probe timed out")

    monkeypatch.setattr(CandidatePanelBuilder, "evaluate", timeout)
    result = SimpleNamespace(
        best_program=(SEEDS / "minimal_lru.py").read_text(),
        metrics={**score_identity(), "combined_score": 0.0},
        artifacts=score_identity(),
        metadata={"search_progress": {"scored": 8}},
        total_cost=1.25,
        runtime_seconds=42,
    )
    directory = runner.save_run_artifacts(
        result,
        tmp_path,
        iterations=8,
        config_label="test",
        report_config=config,
        config_snapshot=CONFIG,
        baseline_names=("lru",),
    )
    summary = json.loads((directory / "run_summary.json").read_text())
    failure = json.loads((directory / "winner_verification_error.json").read_text())
    assert failure["error_type"] == error.__name__
    assert len(calls) == int(error is TimeoutError)
    assert summary["winner_verification"] == "failed"
    assert summary["surrogate_probe_tripwires"]["flagged"]
    assert summary["search_progress"] == {"scored": 8}
    assert summary["total_cost"] == 1.25
    assert summary["runtime_seconds"] == 42
    assert (tmp_path / "latest_run.txt").read_text() == str(directory)
    assert not (directory / "baseline_comparison.md").exists()


def test_refinement_preserves_original_and_changes_only_one_literal() -> None:
    original = 'label = "é"; TUNE_X = -0.5  # keep\r\n'
    assert variants(original, "TUNE_X", (-0.5, 1.0, 1.0)) == [
        (-0.5, original),
        (1.0, original.replace("-0.5", "1.0")),
    ]


@pytest.mark.parametrize(
    "source", ["X = 0.1", "TUNE_X = 1", "TUNE_X = f()", "TUNE_X = 0.1\nTUNE_X = 0.2"]
)
def test_refinement_requires_explicit_literal(source: str) -> None:
    with pytest.raises(ValueError):
        variants(source, "TUNE_X", (1.0,))


@pytest.mark.skipif(importlib.util.find_spec("levi") is None, reason="requires evolution extra")
def test_levi_worker_can_launch_supervised_evaluator() -> None:
    from levi.utils.resilient_pool import ResilientProcessPool

    _enable_levi_source_evaluation()
    score = LeviScoreFunction(evaluator.evaluate_factory, evaluator.evaluate_source)

    async def verify() -> None:
        pool = ResilientProcessPool(max_workers=1)
        try:
            result = await pool.run(
                _evaluate_levi_code,
                (SEEDS / "minimal_lru.py").read_text(),
                score,
                None,
                "build_candidate",
                timeout=30,
            )
            assert result["score"] == 0, result
        finally:
            pool.shutdown()

    with prefix_kv_config_environment(CONFIG, quick=True):
        asyncio.run(verify())
