"""Check era handoffs and persisted budgets without contacting a provider."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from prefix_cache_evolve.tools import discovery_campaign as campaign
from prefix_cache_evolve.workflow.config import ConfigLoader
from tests.support import score_identity


def _offline(monkeypatch, scores, *, cost=0.25, attempts=5):
    calls = []

    def run(*, config_file, artifact_output):
        config = ConfigLoader().load(Path(config_file))
        calls.append(config)
        score = scores[len(calls) - 1]
        return SimpleNamespace(
            metadata={
                "search_progress": {"early_stop": None, "scored": attempts, "attempts": attempts}
            },
            total_cost=cost,
            runtime_seconds=3,
            metrics={**score_identity(), "combined_score": score, "success": True},
            best_program=f"# candidate {len(calls)}\n",
        )

    monkeypatch.setattr(campaign.runner, "demo_run_evolution", run)
    return calls


def test_era_schedule_splits_budgets_and_restarts_per_seed(tmp_path):
    plan = campaign.prepare(tmp_path / "plan", (1, 2), 101, 1000, 5, 3)
    for run in plan["runs"]:
        eras = run["eras"]
        assert [e["phase"] for e in eras] == ["discover", "challenge", "refine"]
        assert eras[0]["seed"] == run["seed"]
        assert len({e["seed"] for e in eras}) == 3
        assert [e["iterations"] for e in eras] == [34, 34, 33]
        assert sum(e["budget_seconds"] for e in eras) == 1000
        assert sum(e["budget_dollars"] for e in eras) == pytest.approx(5)


def test_resume_preserves_best_on_ties_and_regressions(tmp_path, monkeypatch):
    output = tmp_path / "plan"
    calls = _offline(monkeypatch, [0.4, 0.2, 0.4, 0.1, 0.3, 0.6])
    plan = campaign.prepare(output, (1, 2), 300, 1000, 5, 3)
    campaign.execute(output, plan, pause_after=2)
    assert len(calls) == 2
    assert plan["status"] == "paused"
    args = ["--output-dir", str(output), "--resume", "--execute"]
    result = CliRunner().invoke(campaign.main, args)
    assert result.exit_code == 0, result.exception
    assert len(calls) == 6
    saved = json.loads((output / "campaign.json").read_text())
    first, second = saved["runs"]
    assert saved["best_seed"] == 2
    assert first["best_era"] == 1
    assert first["eras"][2]["parent_era"] == 1
    assert second["best_era"] == 3
    assert (output / first["eras"][2]["config"]).with_name(
        "seed_program.py"
    ).read_text() == "# candidate 1\n"
    assert calls[3].raw["search"]["seed_program"] == "builtin:minimal_lru"
    assert all(c.raw["problem"] == calls[0].raw["problem"] for c in calls)
    assert not calls[2].punctuated_equilibrium["enabled"]
    assert CliRunner().invoke(campaign.main, args).exit_code != 0
    assert len(calls) == 6


def test_overshoot_reduces_remaining_era_budget(tmp_path, monkeypatch):
    output = tmp_path / "plan"
    calls = _offline(monkeypatch, [0.1, 0.2], cost=4, attempts=13)
    plan = campaign.prepare(output, (1,), 24, 90, 6, 3)
    campaign.execute(output, plan)
    assert len(calls) == 2
    assert calls[1].budget_dollars == 2
    assert plan["runs"][0]["eras"][-1]["status"] == "budget_exhausted"


def test_resume_rejects_changed_program_before_launch(tmp_path, monkeypatch):
    output = tmp_path / "plan"
    calls = _offline(monkeypatch, [0.1])
    plan = campaign.prepare(output, (1,), 30, 90, 6, 2)
    campaign.execute(output, plan, pause_after=1)
    (output / plan["runs"][0]["program"]).write_text("# changed")
    result = CliRunner().invoke(
        campaign.main, ["--output-dir", str(output), "--resume", "--execute"]
    )
    assert result.exit_code != 0
    assert "changed campaign input" in result.output
    assert len(calls) == 1
