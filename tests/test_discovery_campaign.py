"""Offline checks for long discovery runs and adaptive stopping."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from prefix_cache_evolve.tools import discovery_campaign
from prefix_cache_evolve.workflow.config import ConfigLoader, StoppingConfig
from prefix_cache_evolve.workflow.levi_compat import LeviRuntimeSettings, activate_levi_runtime
from prefix_cache_evolve.workflow.progress import SearchProgress
from tests.support import score_identity


def test_failure_window_requires_full_sample_and_strict_threshold():
    progress = SearchProgress(StoppingConfig(failure_window=10))
    for score in [0.1] * 7 + [None] * 3:
        progress.record(score)
    assert progress.reason is None
    progress.record(None)
    assert progress.reason == "high_failure_rate"
    assert progress.scored == 7
    assert progress.summary()["attempts"] == 11


def test_pending_shift_can_break_a_plateau():
    progress = SearchProgress(StoppingConfig(patience=1, stale_shifts=0))
    progress.record(0.0, True)
    progress.shift_pending = True
    progress.record(0.0)
    progress.record(0.5, True)
    progress.shift([{"score": 0.5, "accepted": True}])
    assert progress.reason is None
    progress.record(0.4)
    assert progress.reason == "stagnation"


def test_plateau_requires_stale_archive_fitness_and_completed_shifts():
    progress = SearchProgress(StoppingConfig(patience=2, stale_shifts=1))
    progress.record(0.0, True)
    progress.record(0.0006)
    progress.record(0.0011)
    assert progress.last_gain == 3
    progress.record(0.0, True)
    progress.record(None)
    progress.record(0.0)
    progress.shift([{"score": 0.0, "accepted": False}])
    assert progress.reason is None
    progress.shift([{"score": 0.0, "accepted": True}])
    progress.record(0.0)
    progress.shift([{"error": "timeout"}])
    assert progress.reason is None
    progress.shift([{"score": 0.0, "accepted": False}])
    assert progress.reason == "stagnation"
    assert progress.shifts == 3


@pytest.mark.skipif(importlib.util.find_spec("levi") is None, reason="requires evolution extra")
def test_progress_closes_only_active_levi_budget():
    from levi.config.models import BudgetConfig
    from levi.pipeline.state import PipelineState

    budget = BudgetConfig(evaluations=300, dollars=10, seconds=43200)
    progress = SearchProgress(StoppingConfig(failure_window=2))
    with activate_levi_runtime(LeviRuntimeSettings(search_seed=1, progress=progress)):
        state = PipelineState(budget)
        state.record_accept()
        state.record_score(0.1, True, "seed", 1)
        state.record_error("invalid")
        assert state.budget_exhausted
        assert state.budget.dollars == 10 and state.budget.seconds == 43200
    other = PipelineState(budget)
    other.record_error("invalid")
    assert not other.budget_exhausted
    assert progress.failed == 1


def test_campaign_is_offline_by_default_and_matches_workloads(tmp_path):
    output = tmp_path / "campaign"
    result = CliRunner().invoke(discovery_campaign.main, ["--output-dir", str(output)])
    assert result.exit_code == 0, result.exception
    plan = json.loads((output / "campaign.json").read_text())
    configs = [ConfigLoader().load(output / row["config"]) for row in plan["runs"]]
    assert len({cfg.search_seed for cfg in configs}) == 3
    assert len({cfg.output_dir for cfg in configs}) == 3
    assert all(cfg.raw["problem"] == configs[0].raw["problem"] for cfg in configs)
    assert all(cfg.max_iterations == 300 and cfg.budget_seconds == 43200 for cfg in configs)
    assert plan["status"] == "prepared"


@pytest.mark.parametrize("failure", [None, "high_failure_rate", "mixed_panels"])
def test_campaign_ranking_and_interruption(tmp_path: Path, monkeypatch, failure):
    calls = []

    def run(*, config_file, artifact_output):
        calls.append(config_file)
        changed = failure == "mixed_panels" and len(calls) == 2
        identity = score_identity(panel_sha256="b" * 64) if changed else score_identity()
        progress = {"scored": 1, "early_stop": failure if failure == "high_failure_rate" else None}
        return SimpleNamespace(
            best_program="policy",
            metadata={"search_progress": progress},
            total_cost=0.25,
            runtime_seconds=2,
            metrics={**identity, "success": True, "combined_score": float(len(calls))},
        )

    monkeypatch.setattr(discovery_campaign.runner, "demo_run_evolution", run)
    output = tmp_path / "campaign"
    result = CliRunner().invoke(discovery_campaign.main, ["--output-dir", str(output), "--execute"])
    plan = json.loads((output / "campaign.json").read_text())
    if failure:
        assert result.exit_code != 0
        assert plan["status"] == "interrupted"
        assert len(calls) == (1 if failure == "high_failure_rate" else 2)
        assert "best_seed" not in plan
    else:
        assert result.exit_code == 0, result.exception
        assert plan["best_seed"] == plan["runs"][-1]["seed"]
        assert len(calls) == 3
