"""Benchmark fixed LRU replays with independent timing and memory samples."""

from __future__ import annotations

import cProfile
import gc
import json
import time
import tracemalloc
from pathlib import Path
from statistics import median

import click

from prefix_cache_evolve.artifacts import write_json
from prefix_cache_evolve.evaluators.baselines import baseline_lru_blocks
from prefix_cache_evolve.evaluators.fingerprints import request_stream_sha256
from prefix_cache_evolve.evaluators.simulator import PrefixKVCacheSimulator
from prefix_cache_evolve.evaluators.trace_replay import load_anonymized_trace
from prefix_cache_evolve.evaluators.workloads import WorkloadRequest, build_workload

_CAPACITY = 128
_SEED = 11


def replay(requests: tuple[WorkloadRequest, ...], mode: str, size: int):
    """Simulate one trial with a new cache and policy."""
    simulator = PrefixKVCacheSimulator(
        capacity_blocks=_CAPACITY,
        block_size_tokens=size,
        kv_capacity_mode=mode,
        prefill_cost_per_token=1.0,
        lookup_cost_per_block=0.1,
        eviction_cost_per_block=0.2,
    )
    result = simulator.run(
        baseline_lru_blocks(_CAPACITY, size, _SEED),
        requests,
        split="validation",
        workload="benchmark",
        seed=_SEED,
    )
    if result.invalid:
        raise click.ClickException(result.invalid_reason)
    return result


def benchmark(requests: tuple[WorkloadRequest, ...], mode: str, size: int, repeats: int) -> dict:
    """Measure fresh simulations of one prepared stream."""
    expected = replay(requests, mode, size)
    elapsed = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter()
        result = replay(requests, mode, size)
        elapsed.append(time.perf_counter() - start)
        if result != expected:
            raise click.ClickException("Non-deterministic trial results")
    gc.collect()
    tracemalloc.start()
    try:
        replay(requests, mode, size)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    seconds = median(elapsed)
    return {
        "request_stream_sha256": request_stream_sha256(requests),
        "requests": len(requests),
        "median_seconds": seconds,
        "requests_per_second": len(requests) / seconds,
        "peak_python_bytes": peak,
        "token_hit_rate": expected.token_hit_rate,
        "evictions": expected.eviction_count,
    }


def check_regressions(report: dict, reference: dict, tolerance: float) -> None:
    """Require equivalent inputs and bound increases relative to the same host."""
    if (
        report["settings"] != reference["settings"]
        or report["cases"].keys() != reference["cases"].keys()
    ):
        raise click.ClickException("Benchmark configurations differ")
    regressions = []
    for name, current in report["cases"].items():
        previous = reference["cases"][name]
        if current["request_stream_sha256"] != previous["request_stream_sha256"]:
            raise click.ClickException(f"{name} request streams differ")
        for metric in ("median_seconds", "peak_python_bytes"):
            change = current[metric] / previous[metric] - 1
            if change > tolerance:
                regressions.append(f"{name} {metric} increased {change:.1%}")
    if regressions:
        raise click.ClickException("; ".join(regressions))


@click.command()
@click.option("--requests", type=click.IntRange(min=1), default=128, show_default=True)
@click.option("--repeats", type=click.IntRange(min=1), default=7, show_default=True)
@click.option("--block-size", type=click.IntRange(min=1), default=16, show_default=True)
@click.option("--trace", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--output", type=click.Path(path_type=Path))
@click.option("--reference", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--tolerance", type=click.FloatRange(min=0), default=0.35, show_default=True)
@click.option(
    "--profile", type=click.Path(path_type=Path), help="Write a separate cProfile replay."
)
def main(
    requests: int,
    repeats: int,
    block_size: int,
    trace: Path | None,
    output: Path | None,
    reference: Path | None,
    tolerance: float,
    profile: Path | None,
) -> None:
    """Measure simulator throughput and peak Python allocations on fixed inputs."""
    baseline = json.loads(reference.read_text(encoding="utf-8")) if reference else None
    streams = {
        family: build_workload(
            family, request_count=requests, block_size_tokens=block_size, seed=_SEED
        )
        for family in ("stochastic_serving_mix", "reasoning_burst")
    }
    if trace:
        streams["trace"] = load_anonymized_trace(
            trace, block_size_tokens=block_size, request_limit=requests
        )
    cases = {}
    for family, stream in streams.items():
        for mode in ("prefix_only", "shared"):
            cases[f"{family}/{mode}"] = benchmark(stream, mode, block_size, repeats)
    report = {
        "settings": {
            "capacity": _CAPACITY,
            "block_size": block_size,
            "seed": _SEED,
            "repeats": repeats,
        },
        "cases": cases,
    }
    click.echo(json.dumps(report, indent=2))
    if output:
        write_json(output, report)
    if baseline is not None:
        check_regressions(report, baseline, tolerance)
    if profile:
        profiler = cProfile.Profile()
        profiler.runcall(
            replay, streams["trace" if trace else "stochastic_serving_mix"], "shared", block_size
        )
        profiler.dump_stats(str(profile))


if __name__ == "__main__":
    main()
