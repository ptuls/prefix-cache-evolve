"""Refine a discovered architecture with matched numerical trials."""

import ast
import hashlib
import math
from pathlib import Path

import click

from prefix_cache_evolve.artifacts import write_json
from prefix_cache_evolve.evaluators.verifier import require_single_score_identity
from prefix_cache_evolve.problems.prefix_kv_cache.configuration import (
    load_evaluator_config,
    prefix_kv_config_environment,
)
from prefix_cache_evolve.problems.prefix_kv_cache.evaluator import evaluate_source
from prefix_cache_evolve.problems.prefix_kv_cache.sandbox import docker_evaluation_scope


def variants(source: str, name: str, values: tuple[float, ...]) -> list[tuple[float, str]]:
    """Replace one explicitly exposed floating-point literal, preserving other bytes."""
    matches = [
        node.value
        for node in ast.parse(source).body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == name
    ]
    if len(matches) != 1 or not name.startswith("TUNE_"):
        raise ValueError("Expected a unique top-level TUNE_ assignment")
    node = matches[0]
    original = ast.literal_eval(node)
    if not isinstance(original, float) or not all(math.isfinite(v) for v in (original, *values)):
        raise ValueError("Expected finite floating-point values")
    if node.lineno != node.end_lineno or node.end_col_offset is None:
        raise ValueError("Use a single-line numeric literal")
    lines = source.encode().splitlines(keepends=True)
    line = lines[node.lineno - 1]
    result = [(original, source)]
    for value in dict.fromkeys(values):
        if value == original:
            continue
        lines[node.lineno - 1] = (
            line[: node.col_offset] + repr(value).encode() + line[node.end_col_offset :]
        )
        result.append((value, b"".join(lines).decode()))
    return result


@click.command()
@click.option(
    "--config", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True
)
@click.option(
    "--program", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True
)
@click.option("--parameter", required=True)
@click.option("--value", "values", multiple=True, type=float, required=True)
@click.option("--output-dir", type=click.Path(path_type=Path), required=True)
def main(
    config: Path, program: Path, parameter: str, values: tuple[float, ...], output_dir: Path
) -> None:
    """Compare an unchanged parent and explicit values without calling a model."""
    settings = load_evaluator_config(config)
    if settings.search_score_mode != "robust_savings":
        raise click.UsageError("Refinement requires a robust_savings discovery config")
    if output_dir.exists():
        raise click.UsageError("Choose a new output directory")
    try:
        candidates = variants(program.read_bytes().decode(), parameter, values)
    except (ValueError, SyntaxError) as exc:
        raise click.UsageError(str(exc)) from exc
    trials: list[dict] = []
    with prefix_kv_config_environment(config), docker_evaluation_scope(settings.sandbox_image):
        for value, source in candidates:
            metrics = evaluate_source(source).metrics
            if not metrics.get("success"):
                raise click.ClickException(f"Evaluation failed at {value}: {metrics.get('error')}")
            trials.append(
                {
                    "value": value,
                    "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                    "metrics": metrics,
                }
            )
    require_single_score_identity((t["metrics"] for t in trials), context="refinement")
    best = max(range(len(trials)), key=lambda i: trials[i]["metrics"]["combined_score"])
    output_dir.mkdir(parents=True)
    (output_dir / "best_program.py").write_bytes(candidates[best][1].encode())
    write_json(
        output_dir / "refinement.json", {"parameter": parameter, "winner": best, "trials": trials}
    )
    click.echo(f"Selected {parameter}={candidates[best][0]} after {len(trials)} evaluations")
