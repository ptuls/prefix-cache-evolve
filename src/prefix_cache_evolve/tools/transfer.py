"""Leave one workload domain out of every search and audit the frozen winner."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path

import click

from prefix_cache_evolve.artifacts import file_sha256, write_json
from prefix_cache_evolve.evaluators.baselines import baseline_lru_blocks, baseline_tinylfu_lru
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.contracts import PolicyFactory
from prefix_cache_evolve.evaluators.evaluation import PrefixKVCacheEvaluator
from prefix_cache_evolve.evaluators.trace_replay import load_anonymized_trace
from prefix_cache_evolve.evaluators.verifier import require_single_score_identity
from prefix_cache_evolve.evaluators.workloads import WorkloadRequest
from prefix_cache_evolve.evaluators.workloads.shared import _block, _request
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents import build_current_incumbent
from prefix_cache_evolve.tools.quality_diversity import (
    Panel,
    compact,
    evolve,
    measure,
)
from prefix_cache_evolve.tools.transfer_fitness import FoldSelection, RiskFitness, SavingsFitness

# stochastic_serving_mix embeds agentic_tool_workflows and repeats its prompts.
_SYNTHETIC = ("agentic_tool_workflows", "rolling_template_versions", "reasoning_burst")


def prepare_domains(
    config: EvaluatorConfig, traces: tuple[tuple[str, Path, int], ...]
) -> tuple[dict[str, Panel], dict]:
    """Build independent synthetic and explicitly supplied metadata domains."""
    if config.trace_workloads:
        raise ValueError(
            "Pass development traces explicitly to avoid mixing them into synthetic panels"
        )
    panels: dict[str, Panel] = {}
    for family in _SYNTHETIC:
        domain = config.with_updates(train_families=(family,))
        panels[family] = PrefixKVCacheEvaluator(domain, splits=("train",)).prepare()
    sources = set()
    provenance = {}
    sessions: set[int] = set()
    samples: set[tuple[tuple[int, ...], ...]] = set()
    for name, path, size in traces:
        digest = file_sha256(path)
        if name in panels or digest in sources:
            raise click.ClickException("Each transfer domain requires a distinct name and source")
        sources.add(digest)
        requests = load_anonymized_trace(
            path, block_size_tokens=size, request_limit=config.request_count, expected_sha256=digest
        )
        identities = {r.info.session_id for r in requests if r.info.session_id is not None}
        if sessions & identities:
            raise click.ClickException("Trace domains have overlapping sessions")
        sessions.update(identities)
        sample = tuple(request.prompt_tokens for request in requests)
        if sample in samples:
            raise click.ClickException("Trace domains contain the same sampled prompt stream")
        samples.add(sample)
        capacities = config.effective_capacity_tokens()
        if size <= 0 or any(capacity % size for capacity in capacities):
            raise click.ClickException("Trace block size must divide the token budget")
        provenance[name] = {"sha256": digest, "block_size_tokens": size, "requests": len(requests)}
        geometry = config.with_updates(
            block_size_tokens=size,
            capacity_blocks=capacities[0] // size,
            capacity_sweep_blocks=tuple(capacity // size for capacity in capacities)
            if len(capacities) > 1
            else (),
        )
        panels[name] = PrefixKVCacheEvaluator(geometry).prepare_requests(requests, workload=name)
    return panels, provenance


def pressure_stream(
    config: EvaluatorConfig, seed: int, hot_set: int, depth: int, noise: float
) -> tuple[WorkloadRequest, ...]:
    """Interleave recurring branches and one-use scans at a chosen depth."""
    rng = random.Random(seed)
    requests = []
    for i in range(config.request_count):
        branch = f"scan-{i}" if rng.random() < noise else f"hot-{rng.randrange(hot_set)}"
        blocks = [_block(f"{branch}-{level}", config.block_size_tokens) for level in range(depth)]
        requests.append(
            _request(
                request_id=i,
                tenant_id=0,
                session_id=i,
                blocks=blocks,
                request_type="pressure",
                true_output_length=8,
            )
        )
    return tuple(requests)


def stress(config: EvaluatorConfig, policy: PolicyFactory, seed: int, attempts: int) -> dict:
    """Search for the largest LRU hit-rate advantage and replay on fresh draws."""
    rng = random.Random(seed)
    evaluator = PrefixKVCacheEvaluator(config)

    def gap(shape: dict, draw: int) -> dict:
        panel = evaluator.prepare_requests(
            pressure_stream(config, draw, **shape), workload="pressure", seed=draw
        )
        lru = panel(baseline_lru_blocks)
        candidate = panel(policy)
        return {
            "shape": shape,
            "seed": draw,
            "panel_sha256": lru.panel_sha256,
            "lru_advantage": measure(lru).hit_rate - measure(candidate).hit_rate,
        }

    cases = []
    for _ in range(attempts):
        shape = {
            "hot_set": rng.randint(1, 8),
            "depth": rng.randint(2, 12),
            "noise": rng.uniform(0.1, 0.8),
        }
        cases.append(gap(shape, seed))
    worst = max(cases, key=lambda entry: entry["lru_advantage"])
    return {"search": cases, "fresh_replay": gap(worst["shape"], seed + 1)}


def run_transfer(
    config: EvaluatorConfig,
    panels: dict[str, Panel],
    seeds: tuple[int, ...],
    budget: int,
    attempts: int,
    objective: str | RiskFitness | SavingsFitness = "current",
) -> dict:
    """Freeze each search before evaluating its excluded domain."""
    folds = []
    if len(panels) < 2:
        raise ValueError("Transfer requires at least two independent domains")
    baselines = {
        "lru": baseline_lru_blocks,
        "tinylfu_lru": baseline_tinylfu_lru,
        "production": build_current_incumbent,
    }
    controls = {
        domain: {name: panel(factory) for name, factory in baselines.items()}
        for domain, panel in panels.items()
    }
    for domain, results in controls.items():
        require_single_score_identity(results.values(), context=f"baselines for {domain}")
    for held_out, test in panels.items():
        training = {name: panel for name, panel in panels.items() if name != held_out}
        references = None
        misses = None
        if isinstance(objective, RiskFitness):
            references = {
                domain: max(measure(result).hit_rate for result in controls[domain].values())
                for domain in training
            }
        elif isinstance(objective, SavingsFitness):
            misses = {
                domain: measure(controls[domain]["lru"]).recompute_tokens for domain in training
            }
        select = FoldSelection(objective, references, misses)
        for seed in seeds:
            winner, archive = evolve(
                training,
                seed,
                budget,
                select=select,
                references={name: controls[name]["lru"] for name in training},
            )
            policy = compact(winner)
            results = {"selected": test(policy), **controls[held_out]}
            require_single_score_identity(results.values(), context="transfer fold")
            selected = results["selected"]
            folds.append(
                {
                    "held_out": held_out,
                    "training": list(training),
                    "training_reference_hits": references,
                    "training_lru_misses": misses,
                    "search_seed": seed,
                    "winner": asdict(winner),
                    "archive": archive,
                    "panel_sha256": selected.panel_sha256,
                    "evaluation_context_sha256": selected.evaluation_context_sha256,
                    "verifier_version": selected.verifier_version,
                    "scores": {name: asdict(measure(result)) for name, result in results.items()},
                    "stress": stress(config, policy, seed, attempts),
                }
            )
    if isinstance(objective, SavingsFitness):
        name = "robust-savings" if objective.tail_fraction is not None else "savings"
        settings = {"name": name, "baseline": "lru", **asdict(objective)}
    elif isinstance(objective, RiskFitness):
        settings = {"name": "cvar", **asdict(objective)}
    else:
        settings = {"name": objective}
    return {
        "schema": "prefix-kv-cache-transfer-v1",
        "fitness": settings,
        "config": config.model_dump(mode="json"),
        "folds": folds,
    }


@click.command()
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option(
    "--trace",
    multiple=True,
    type=(str, click.Path(exists=True, dir_okay=False, path_type=Path), click.IntRange(min=1)),
    help="Domain name, metadata JSONL and native block size. Use independent development data.",
)
@click.option(
    "--fitness",
    type=click.Choice(["current", "cvar", "token-hit", "savings", "robust-savings"]),
    default="current",
    show_default=True,
)
@click.option(
    "--tail-fraction", type=click.FloatRange(0, 1, min_open=True), default=0.2, show_default=True
)
@click.option("--tail-weight", type=click.FloatRange(0, 1), default=0.4, show_default=True)
@click.option("--regression-weight", type=click.FloatRange(min=0), default=1.0, show_default=True)
@click.option("--requests", default=32, show_default=True, type=click.IntRange(min=2))
@click.option("--budget", default=8, show_default=True, type=click.IntRange(min=1))
@click.option("--seed", "seeds", multiple=True, type=click.IntRange(min=0), default=(11, 23))
@click.option("--stress-cases", default=4, show_default=True, type=click.IntRange(min=1))
def main(
    output: Path,
    trace: tuple[tuple[str, Path, int], ...],
    requests: int,
    budget: int,
    seeds: tuple[int, ...],
    stress_cases: int,
    fitness: str,
    tail_fraction: float,
    tail_weight: float,
    regression_weight: float,
) -> None:
    """Evolve a compact policy per excluded domain and search seed."""
    config = EvaluatorConfig(
        block_size_tokens=16,
        capacity_blocks=32,
        capacity_sweep_blocks=(),
        seeds=(37,),
        request_count=requests,
        train_families=(),
        validation_families=(),
        probe_families=(),
        hidden_families=(),
    )
    if len(set(seeds)) != len(seeds):
        raise click.ClickException("Search seeds must be distinct")
    if any(output.resolve() == path.resolve() for _, path, _ in trace):
        raise click.ClickException("Output must differ from input traces")
    context = click.get_current_context()
    for option in ("tail_fraction", "tail_weight", "regression_weight"):
        if context.get_parameter_source(option) == click.core.ParameterSource.DEFAULT:
            continue
        if fitness != "cvar" and not (fitness == "robust-savings" and option == "tail_fraction"):
            raise click.UsageError(f"--{option.replace('_', '-')} does not apply to {fitness}")
    objective: str | RiskFitness | SavingsFitness = fitness
    try:
        if fitness == "cvar":
            objective = RiskFitness(tail_fraction, tail_weight, regression_weight)
        elif fitness in ("savings", "robust-savings"):
            objective = SavingsFitness(tail_fraction if fitness == "robust-savings" else None)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    panels, provenance = prepare_domains(config, trace)
    report = run_transfer(config, panels, seeds, budget, stress_cases, objective)
    report["traces"] = provenance
    write_json(output, report)
    click.echo(f"Saved {len(report['folds'])} transfer folds to {output}")
