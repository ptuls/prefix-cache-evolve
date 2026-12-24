"""Profile development traffic and evaluate frozen policies on later windows."""

from dataclasses import asdict, replace
from pathlib import Path

import click

from prefix_cache_evolve.artifacts import file_sha256, write_json
from prefix_cache_evolve.evaluators.baselines import baseline_lru_blocks, baseline_tinylfu_lru
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.contracts import PolicyFactory
from prefix_cache_evolve.evaluators.evaluation import PrefixKVCacheEvaluator
from prefix_cache_evolve.evaluators.trace_replay import load_anonymized_trace
from prefix_cache_evolve.evaluators.verifier import require_single_score_identity
from prefix_cache_evolve.evaluators.workload_profile import coverage, profile
from prefix_cache_evolve.evaluators.workloads import WorkloadRequest, build_workload
from prefix_cache_evolve.evaluators.workloads.conversations import (
    ConversationParameters,
    conversations,
    sample_conversation,
)
from prefix_cache_evolve.evaluators.workloads.registry import workload_families
from prefix_cache_evolve.tools.adaptive_admission import adaptive
from prefix_cache_evolve.tools.quality_diversity import Panel, compact, evolve, measure
from prefix_cache_evolve.tools.transfer import _SYNTHETIC
from prefix_cache_evolve.tools.transfer_fitness import (
    FoldSelection,
    SavingsFitness,
    compute_savings,
)

Stream = tuple[WorkloadRequest, ...]


def temporal_windows(requests: Stream, count: int, windows: int) -> list[Stream]:
    """Reserve the first window and exclude sessions seen in earlier windows."""
    if count < 1 or windows < 1 or len(requests) < count * (windows + 1):
        raise ValueError("Insufficient trace requests for complete chronological windows")
    seen: set[int | None] = set()
    result = []
    for index in range(windows + 1):
        raw = requests[index * count : (index + 1) * count]
        if any(r.info.session_id is None for r in raw):
            raise ValueError("Session-disjoint replay requires known trace sessions")
        keep = [r for r in raw if r.info.session_id not in seen]
        seen.update(r.info.session_id for r in raw)
        if not keep:
            raise ValueError("No new sessions remain in a chronological window")
        if index:
            start = keep[0].arrival_step or 0
            result.append(
                tuple(replace(r, arrival_step=(r.arrival_step or 0) - start) for r in keep)
            )
    return result


def training_sets(
    config: EvaluatorConfig, calibration: Stream, draws: int, seed: int
) -> tuple[dict[str, dict[str, Panel]], dict]:
    """Profile the catalog and build matched fixed and randomized extensions."""
    size = config.block_size_tokens
    capacity = config.capacity_blocks * size
    evaluator = PrefixKVCacheEvaluator(config)
    reference = profile(calibration, size, capacity)
    catalog = {}
    original = {}
    for name in workload_families():
        requests = build_workload(
            name,
            request_count=config.request_count,
            block_size_tokens=config.effective_workload_token_granularity(),
            seed=seed,
        )
        catalog[name] = profile(requests, size, capacity)
        if name in _SYNTHETIC:
            original[name] = evaluator.prepare_requests(
                requests, workload=name, split="train", seed=seed
            )
    sets = {"original": original}
    diagnostics: dict = {
        "development": reference,
        "catalog": catalog,
        "catalog_coverage": coverage(reference, catalog),
        "extensions": {},
    }
    for mode in ("fixed", "randomized"):
        panels = original.copy()
        profiles = {k: catalog[k] for k in original}
        samples = {}
        for i in range(draws):
            draw = seed + i + 1
            params = ConversationParameters() if mode == "fixed" else sample_conversation(draw)
            stream = conversations(config.request_count, size, draw, params)
            name = f"conversation_{i}"
            panels[name] = evaluator.prepare_requests(
                stream, workload=name, split="train", seed=draw
            )
            profiles[name] = profile(stream, size, capacity)
            samples[name] = {"seed": draw, "parameters": asdict(params), "profile": profiles[name]}
        sets[mode] = panels
        diagnostics["extensions"][mode] = {
            "samples": samples,
            "coverage": coverage(reference, profiles),
        }
    diagnostics["original_coverage"] = coverage(reference, {k: catalog[k] for k in original})
    return sets, diagnostics


def train(
    sets: dict[str, dict[str, Panel]], seed: int, budget: int
) -> tuple[dict[str, PolicyFactory], dict]:
    """Select on synthetic savings only, then freeze static and adaptive pairs."""
    policies: dict[str, PolicyFactory] = {
        "lru": baseline_lru_blocks,
        "tinylfu_lru": baseline_tinylfu_lru,
    }
    searches = {}
    for mode, panels in sets.items():
        refs = {k: panel(baseline_lru_blocks) for k, panel in panels.items()}
        misses = {k: measure(v).recompute_tokens for k, v in refs.items()}
        select = FoldSelection(SavingsFitness(0.2), lru_misses=misses)
        winner, archive = evolve(panels, seed, budget, select=select, references=refs)
        policies[mode] = compact(winner)
        policies[mode + "_adaptive"] = adaptive(winner)
        if mode == "original":
            policies["original_consecutive"] = adaptive(winner, consecutive_only=True)
        searches[mode] = {
            "winner": asdict(winner),
            "lru_misses": misses,
            "panels": {k: v.panel_sha256 for k, v in refs.items()},
            "archive": archive,
        }
    return policies, searches


def evaluate_windows(
    config: EvaluatorConfig,
    windows: list[Stream],
    capacities: tuple[int, ...],
    policies: dict[str, PolicyFactory],
) -> list[dict]:
    """Start every matched policy and cache cold at each window and capacity."""
    rows = []
    for index, requests in enumerate(windows, 1):
        for capacity in capacities:
            if capacity <= 0 or capacity % config.block_size_tokens:
                raise ValueError("Expected a positive integral block capacity")
            geometry = config.with_updates(
                capacity_blocks=capacity // config.block_size_tokens, capacity_sweep_blocks=()
            )
            panel = PrefixKVCacheEvaluator(geometry).prepare_requests(
                requests, workload=f"later_{index}"
            )
            results = {name: panel(factory) for name, factory in policies.items()}
            identity = require_single_score_identity(
                results.values(), context="temporal comparison"
            )
            scores = {name: measure(result) for name, result in results.items()}
            baseline = scores["lru"].recompute_tokens
            rows.append(
                {
                    "window": index,
                    "requests": len(requests),
                    "capacity_tokens": capacity,
                    "identity": asdict(identity),
                    "scores": {
                        k: {**asdict(v), "savings": compute_savings(v.recompute_tokens, baseline)}
                        for k, v in scores.items()
                    },
                }
            )
    return rows


def synthetic_replay(
    config: EvaluatorConfig, seed: int, policies: dict[str, PolicyFactory]
) -> dict:
    """Test the same frozen variants on fresh draws of the original families."""
    scores = {}
    for family in _SYNTHETIC:
        stream = build_workload(
            family,
            request_count=config.request_count,
            block_size_tokens=config.effective_workload_token_granularity(),
            seed=seed,
        )
        (row,) = evaluate_windows(
            config, [stream], (config.capacity_blocks * config.block_size_tokens,), policies
        )
        scores[family] = row
    return {"seed": seed, "families": scores}


@click.command()
@click.option(
    "--trace", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True
)
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--requests", type=click.IntRange(min=2), default=128, show_default=True)
@click.option("--windows", type=click.IntRange(min=1), default=2, show_default=True)
@click.option("--block-size", type=click.IntRange(min=1), default=16, show_default=True)
@click.option("--train-capacity", type=click.IntRange(min=1), default=512, show_default=True)
@click.option(
    "--capacity",
    multiple=True,
    type=click.IntRange(min=1),
    default=(256, 512, 1024),
    show_default=True,
)
@click.option("--draws", type=click.IntRange(min=1), default=3, show_default=True)
@click.option("--workload-seed", type=click.IntRange(min=0), default=1037, show_default=True)
@click.option(
    "--replay-seed",
    type=click.IntRange(min=0),
    help="Replay original synthetic families with a fresh workload seed.",
)
@click.option("--seed", type=click.IntRange(min=0), default=11, show_default=True)
@click.option("--budget", type=click.IntRange(min=2), default=8, show_default=True)
@click.option(
    "--profile-only", is_flag=True, help="Read the first window and skip policy search and replay."
)
def main(
    trace: Path,
    output: Path,
    requests: int,
    windows: int,
    block_size: int,
    train_capacity: int,
    capacity: tuple[int, ...],
    draws: int,
    workload_seed: int,
    replay_seed: int | None,
    seed: int,
    budget: int,
    profile_only: bool,
) -> None:
    """Measure synthetic coverage and replay frozen policies on development metadata."""
    if output.resolve() == trace.resolve() or (output.exists() and output.samefile(trace)):
        raise click.UsageError("Output must differ from trace")
    if any(value % block_size for value in (*capacity, train_capacity)):
        raise click.UsageError("Capacities in tokens must be divisible by the block size")
    if len(set(capacity)) != len(capacity):
        raise click.UsageError("Duplicate evaluation capacities")
    if replay_seed is not None and (profile_only or replay_seed == workload_seed):
        raise click.UsageError(
            "A fresh replay seed requires a search and must differ from the workload seed"
        )
    config = EvaluatorConfig(
        block_size_tokens=block_size,
        capacity_blocks=train_capacity // block_size,
        capacity_sweep_blocks=(),
        seeds=(workload_seed,),
        request_count=requests,
        train_families=(),
        validation_families=(),
        probe_families=(),
        hidden_families=(),
    )
    digest = file_sha256(trace)
    try:
        records = load_anonymized_trace(
            trace,
            block_size_tokens=block_size,
            expected_sha256=digest,
            request_limit=requests if profile_only else requests * (windows + 1),
        )
        if len(records) < requests:
            raise ValueError("Insufficient trace requests for calibration")
        later = [] if profile_only else temporal_windows(records, requests, windows)
        sets, diagnostics = training_sets(config, records[:requests], draws, workload_seed)
        report: dict = {
            "schema": "prefix-kv-generalisation-v1",
            "trace_sha256": digest,
            "config": config.model_dump(mode="json"),
            "profiles": diagnostics,
        }
        if not profile_only:
            policies, searches = train(sets, seed, budget)
            if replay_seed is not None:
                report["synthetic_replay"] = synthetic_replay(config, replay_seed, policies)
            report.update(
                search_seed=seed,
                budget=budget,
                searches=searches,
                objective="robust-savings",
                evaluation=evaluate_windows(config, later, capacity, policies),
            )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    write_json(output, report)
    click.echo(f"Saved generalisation report to {output}")
