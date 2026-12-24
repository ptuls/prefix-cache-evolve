"""Regression tests for panel reuse and development-only transfer experiments."""

import json
import random
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import click
import pytest
from click.testing import CliRunner

from prefix_cache_evolve.evaluators import evaluation
from prefix_cache_evolve.evaluators.baseline_suite import BaselineSuiteEvaluator
from prefix_cache_evolve.evaluators.baselines import baseline_lru_blocks
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.panels import prepare_workloads
from prefix_cache_evolve.evaluators.telemetry import (
    EvictionCandidateSnapshot,
    EvictionDecisionSnapshot,
)
from prefix_cache_evolve.tools.cli import main
from prefix_cache_evolve.tools.eviction_guidance import MOVES, EvictionAudit
from prefix_cache_evolve.tools.quality_diversity import (
    Performance,
    compact,
    dominates,
    evolve,
    measure,
    mutate,
)
from prefix_cache_evolve.tools.transfer import _SYNTHETIC, prepare_domains, pressure_stream
from prefix_cache_evolve.tools.transfer_fitness import (
    FoldSelection,
    RiskFitness,
    SavingsFitness,
    compute_savings,
)
from prefix_cache_evolve.tools.tune_compact import DEFAULT_PARAMETERS


@pytest.mark.parametrize("fixed", [True, False])
def test_suite_shares_preparation_but_isolates_trials(fixed):
    config = EvaluatorConfig(request_count=6, train_families=("reasoning_burst",), seeds=(37,))
    suite = BaselineSuiteEvaluator()
    factories = dict.fromkeys(("lru", "tinylfu_lru"), baseline_lru_blocks)
    name = "request_panel_sha" if fixed else "prepare_workloads"
    with patch.object(evaluation, name, wraps=getattr(evaluation, name)) as prepare:
        if fixed:
            requests = pressure_stream(config, 4, 2, 4, 0.2)
            results = suite.evaluate_requests(config, factories, requests)
        else:
            results = suite.evaluate(config, factories, splits=("train",))
    assert prepare.call_count == 1
    first, second = results.values()
    assert first.success and second.success
    assert first.panel_sha256 == second.panel_sha256
    assert first.combined_score == second.combined_score
    assert first.trials[0] is not second.trials[0]


def test_regret_directs_mutation_and_pareto_retains_tradeoffs():
    metrics = Performance(1, 0.5, 0.2, 100, 0.1, 0.5, 0.3, 0.1, 0)
    parent = DEFAULT_PARAMETERS
    assert (
        mutate(parent, metrics, random.Random(11)).admission_threshold > parent.admission_threshold
    )
    rejection = replace(metrics, reject_regret=0.4)
    assert (
        mutate(parent, rejection, random.Random(11)).admission_threshold
        < parent.admission_threshold
    )
    eviction = mutate(
        parent,
        replace(metrics, eviction_regret=0.6),
        random.Random(11),
        {("eviction_age", 0.5): 0.01},
    )
    assert eviction != parent and eviction.admission_threshold == parent.admission_threshold
    assert dominates(replace(metrics, churn=50), metrics)
    assert not dominates(replace(metrics, churn=50, worst_quarter=0.1), metrics)
    assert not dominates(metrics, metrics)


@pytest.mark.parametrize("fitness", ["current", "cvar", "token-hit", "savings", "robust-savings"])
def test_transfer_reproduces_frozen_folds_and_replays_worst_shape(tmp_path, fitness):
    output = tmp_path / "report.json"
    args = [
        "experiments",
        "transfer",
        "--fitness",
        fitness,
        "--requests",
        "6",
        "--seed",
        "11",
        "--budget",
        "3",
        "--stress-cases",
        "2",
        "--output",
        str(output),
    ]
    runner = CliRunner()
    reports = []
    for _ in range(2):
        result = runner.invoke(main, args)
        assert result.exit_code == 0, result.exception
        reports.append(json.loads(output.read_text()))
    assert reports[0] == reports[1]
    assert reports[0]["fitness"]["name"] == fitness
    folds = reports[0]["folds"]
    assert len(folds) == 3
    for fold in folds:
        archive = fold["archive"]
        assert archive["pareto"] and archive["elites"]
        assert len(archive["history"]) == 3
        initial, neutral = archive["history"][:2]
        assert neutral["parameters"] == dict(
            initial["parameters"], admission_deep_penalty=0, admission_depth_threshold=0
        )
        assert fold["held_out"] not in fold["training"]
        for item in archive["history"]:
            assert set(item["domains"]) == set(fold["training"])
            if fitness == "cvar":
                references = fold["training_reference_hits"]
                assert set(references) == set(fold["training"])
                for domain, reference in references.items():
                    scores = next(f["scores"] for f in folds if f["held_out"] == domain)
                    assert reference == max(
                        v["hit_rate"] for k, v in scores.items() if k != "selected"
                    )
                deltas = [item["domains"][k]["hit_rate"] - v for k, v in references.items()]
                assert item["selection"] == RiskFitness().evaluate(deltas)
            elif fitness in ("savings", "robust-savings"):
                misses = fold["training_lru_misses"]
                assert set(misses) == set(fold["training"])
                values = []
                for domain, baseline in misses.items():
                    scores = next(f["scores"] for f in folds if f["held_out"] == domain)
                    assert baseline == scores["lru"]["recompute_tokens"]
                    values.append(
                        (baseline - item["domains"][domain]["recompute_tokens"]) / max(baseline, 1)
                    )
                expected = sum(values) / len(values)
                if fitness == "robust-savings":
                    expected = (expected + min(values)) / 2
                assert item["selection"]["fitness"] == pytest.approx(expected)
            elif fitness == "token-hit":
                assert item["selection"]["fitness"] == item["metrics"]["hit_rate"]
            else:
                assert item["selection"]["fitness"] == item["metrics"]["score"]
        best = max(archive["history"], key=lambda row: row["selection"]["fitness"])
        assert fold["winner"] == best["parameters"]
        stress = fold["stress"]
        worst = max(stress["search"], key=lambda row: row["lru_advantage"])
        assert stress["fresh_replay"]["shape"] == worst["shape"]
        assert stress["fresh_replay"]["seed"] != worst["seed"]


@pytest.mark.parametrize("duplicate", [True, False])
def test_transfer_rejects_duplicate_sources_and_shared_sessions(tmp_path, duplicate):
    row = dict(
        timestamp_ms=0,
        tenant_hash="a",
        session_hash="s",
        request_type="agent",
        priority=0,
        prompt_length=4,
        output_length=1,
        predicted_output_length=1,
        prefix_path=["root"],
    )
    output = tmp_path / "report.json"
    args = ["experiments", "transfer", "--output", str(output)]
    for index in range(2):
        path = tmp_path / f"{index}.jsonl"
        path.write_text(json.dumps(dict(row, timestamp_ms=0 if duplicate else index)) + "\n")
        args.extend(["--trace", str(index), str(path), "4"])
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 1
    assert ("distinct name and source" if duplicate else "overlapping sessions") in result.output
    assert not output.exists()


def test_eviction_audit_counts_benefits_and_new_mistakes():
    audit = EvictionAudit(DEFAULT_PARAMETERS)
    policy = audit.factory(2, 16, 0)

    def candidate(key, last, hits, value):
        block = SimpleNamespace(
            prefix_hash=key, last_accessed_at=last, hit_count=hits, descendant_count=0
        )
        return EvictionCandidateSnapshot(block, policy.score_eviction(block, 3), None, value)

    old = candidate(1, 0, 1, 0)
    recent = candidate(2, 3, 0, 32)
    assert recent.score > old.score
    audit.on_eviction_decision(EvictionDecisionSnapshot(3, 2, (old, recent)))
    assert audit.savings["eviction_age", 1.5] == 32
    assert audit.savings["eviction_frequency", 0.5] == 32
    assert audit.savings["eviction_age", 0.5] == 0
    assert audit.savings["eviction_frequency", 1.5] == 0
    costly = replace(old, future_value_tokens=80)
    audit.on_eviction_decision(EvictionDecisionSnapshot(3, 2, (costly, recent)))
    assert audit.savings["eviction_age", 1.5] == -16


@pytest.mark.parametrize(("weight", "factor"), MOVES)
def test_mutation_uses_best_positive_direction_only(weight, factor):
    metrics = Performance(1, 0.5, 0.2, 100, 0.1, 0.5, 0.1, 0.01, 0.6)
    parent = DEFAULT_PARAMETERS
    gains = dict.fromkeys(MOVES, -0.05)
    fallback = mutate(parent, metrics, random.Random(11), gains)
    assert fallback == replace(parent, admission_threshold=fallback.admission_threshold)
    gains[weight, factor] = 0.1
    child = mutate(parent, metrics, random.Random(11), gains)
    assert child == replace(parent, **{weight: getattr(parent, weight) * factor})


def test_training_observer_preserves_trial_results():
    config = EvaluatorConfig(
        request_count=64,
        capacity_blocks=32,
        block_size_tokens=16,
        capacity_sweep_blocks=(),
        train_families=("agentic_tool_workflows",),
        seeds=(37,),
    )
    panel = evaluation.PrefixKVCacheEvaluator(config, splits=("train",)).prepare()
    audit = EvictionAudit(DEFAULT_PARAMETERS)
    observed = panel(audit.factory, eviction_observer=audit)
    ordinary = panel(compact(DEFAULT_PARAMETERS))
    assert measure(observed) == measure(ordinary)
    assert max(audit.rates(observed).values()) > 0


def test_lower_cvar_counts_fractional_tail_and_charges_shortfalls():
    result = RiskFitness(tail_fraction=0.5).evaluate([0.4, -0.2, 0.1])
    assert result["mean_delta"] == pytest.approx(0.1)
    assert result["lower_cvar"] == pytest.approx(-0.1)
    assert result["regression_penalty"] == pytest.approx(0.2 / 3)
    assert result["fitness"] == pytest.approx(0.06 - 0.04 - 0.2 / 3)
    assert RiskFitness().evaluate([0.2, 0.3])["regression_penalty"] == 0
    assert RiskFitness(tail_fraction=1).evaluate([0.25, -0.25])["lower_cvar"] == 0


def test_regression_penalty_changes_ranking_at_equal_mean():
    risk = RiskFitness(tail_weight=0)
    assert risk.evaluate([0.25, 0])["fitness"] > risk.evaluate([0.5, -0.25])["fitness"]


@pytest.mark.parametrize(
    "args", [(0, 0, 1), (1.1, 0, 1), (1, -1, 1), (1, 1, -1), (1, 1, float("nan"))]
)
def test_invalid_fitness_settings_are_rejected(args):
    with pytest.raises(ValueError):
        RiskFitness(*args)


@pytest.mark.parametrize(
    ("misses", "baseline", "expected"),
    [(5, 10, 0.5), (120, 100, -0.2), (0, 0, 0), (1, 0, -1), (0, 100, 1)],
)
def test_relative_missed_token_savings(misses, baseline, expected):
    assert compute_savings(misses, baseline) == pytest.approx(expected)


def test_robust_savings_can_prefer_a_lower_mean_with_smaller_losses():
    specialist = [-0.25, 0.5, 0.5]
    balanced = [0.1, 0.1, 0.1]
    average = SavingsFitness()
    robust = SavingsFitness(0.2)
    assert average.evaluate(specialist)["fitness"] > average.evaluate(balanced)["fitness"]
    assert robust.evaluate(specialist)["fitness"] < robust.evaluate(balanced)["fitness"]
    assert robust.evaluate(specialist)["fitness"] == pytest.approx(0)


def test_savings_rejects_held_out_reference():
    select = FoldSelection(SavingsFitness(), lru_misses={"training": 50, "held-out": 10})
    with pytest.raises(ValueError, match="exactly"):
        select({"training": Performance(1, 0.5, 0.2, 100, 0.1, 0.5, 0.3, 0.1, 0)})


def test_synthetic_transfer_families_share_no_prompts():
    config = EvaluatorConfig(request_count=128, seeds=(37,), block_size_tokens=16)
    seen = set()
    for family in _SYNTHETIC:
        (stream,) = prepare_workloads(
            config.with_updates(train_families=(family,)), splits=("train",)
        )
        prompts = {r.prompt_tokens for r in stream.requests}
        assert prompts.isdisjoint(seen)
        seen.update(prompts)


def test_transfer_rejects_implicit_traces_before_opening_files():
    config = EvaluatorConfig().model_copy(update={"trace_workloads": (object(),)})
    with pytest.raises(ValueError, match="explicitly"):
        prepare_domains(config, ())


def test_training_rejects_mixed_reference_panels():
    config = EvaluatorConfig(request_count=6, capacity_sweep_blocks=(4,))
    evaluator = evaluation.PrefixKVCacheEvaluator(config)
    training = evaluator.prepare_requests(pressure_stream(config, 1, 2, 4, 0.5))
    other = evaluator.prepare_requests(pressure_stream(config, 2, 2, 4, 0.5))
    with pytest.raises(ValueError, match="mixed"):
        evolve(
            {"training": training},
            seed=11,
            budget=1,
            references={"training": other(baseline_lru_blocks)},
        )


def test_anonymous_duplicate_sample_and_trace_capacity_sweep(tmp_path):
    row = dict(
        timestamp_ms=0,
        tenant_hash="a",
        session_hash=None,
        request_type="agent",
        priority=0,
        prompt_length=4,
        output_length=1,
        predicted_output_length=1,
        prefix_path=["root"],
    )
    first, second = tmp_path / "one.jsonl", tmp_path / "two.jsonl"
    first.write_text(json.dumps(row) + "\n")
    second.write_text(json.dumps(row, sort_keys=True) + "\n")
    config = EvaluatorConfig(
        request_count=2, block_size_tokens=16, capacity_sweep_blocks=(2, 4), seeds=(37,)
    )
    panels, _ = prepare_domains(config, (("one", first, 4),))
    assert [trial.capacity_blocks for trial in panels["one"](baseline_lru_blocks).trials] == [8, 16]
    with pytest.raises(click.ClickException, match="same sampled prompt stream"):
        prepare_domains(config, (("one", first, 4), ("two", second, 4)))


@pytest.mark.parametrize(
    ("objective", "option"),
    [
        ("current", "--tail-weight"),
        ("savings", "--tail-fraction"),
        ("robust-savings", "--regression-weight"),
    ],
)
def test_irrelevant_options_cannot_silently_change_experiment_labels(tmp_path, objective, option):
    result = CliRunner().invoke(
        main,
        [
            "experiments",
            "transfer",
            "--fitness",
            objective,
            option,
            "0.2",
            "--output",
            str(tmp_path / "report.json"),
        ],
    )
    assert result.exit_code == 2
    assert "does not apply" in result.output


@pytest.mark.parametrize("value", [float("inf"), float("nan"), -1])
def test_savings_rejects_bad_counts(value):
    with pytest.raises(ValueError, match="miss counts"):
        compute_savings(value, 10)
