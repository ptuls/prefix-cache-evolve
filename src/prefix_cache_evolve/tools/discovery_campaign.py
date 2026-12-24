"""Prepare or launch independent long searches from the paradigm preset."""

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import click
import yaml

from prefix_cache_evolve.artifacts import file_sha256, write_json
from prefix_cache_evolve.evaluators.verifier import require_single_score_identity
from prefix_cache_evolve.problems.prefix_kv_cache import runner
from prefix_cache_evolve.problems.prefix_kv_cache.configuration import bundled_config_path
from prefix_cache_evolve.tools import discovery_eras
from prefix_cache_evolve.workflow.config import ConfigLoader, StoppingConfig


def prepare(
    output: Path,
    seeds: tuple[int, ...],
    iterations: int,
    seconds: int,
    dollars: float,
    eras: int = 1,
) -> dict[str, Any]:
    """Keep workload randomness fixed and isolate each search's files and RNG."""
    if len(set(seeds)) != len(seeds):
        raise click.UsageError("Search seeds must be distinct")
    if not math.isfinite(dollars) or dollars <= 0:
        raise click.UsageError("Expected a positive finite dollar budget")
    if eras > min(iterations, seconds):
        raise click.UsageError("Each era needs at least one attempt and one second")
    preset = ConfigLoader().load(bundled_config_path("prefix_kv_cache_paradigm.yaml"))
    config = preset.raw
    config.update(max_iterations=iterations, budget_seconds=seconds, budget_dollars=dollars)
    config["init"].update(n_diverse_seeds=8, n_variants_per_seed=2)
    config["punctuated_equilibrium"].update(interval=20, n_variants=4)
    config["search"]["stopping"] = StoppingConfig().model_dump()
    plan: dict[str, Any] = {
        "status": "prepared",
        "eras_per_run": eras,
        "maximum_attempts": iterations * len(seeds),
        "budget_dollars": dollars * len(seeds),
        "budget_seconds": seconds * len(seeds),
        "runs": [],
    }
    output.mkdir(parents=True, exist_ok=False)
    for seed in seeds:
        directory = output / f"seed-{seed}"
        directory.mkdir()
        config["output_dir"] = str((directory / "levi").resolve())
        config["search"]["seed"] = seed
        path = directory / "evolution.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        run: dict[str, Any] = {
            "seed": seed,
            "config": str(path.relative_to(output)),
            "config_sha256": file_sha256(path),
            "status": "pending",
        }
        if eras > 1:
            run["eras"] = discovery_eras.schedule(eras, seed, iterations, seconds, dollars)
        plan["runs"].append(run)
    write_json(output / "campaign.json", plan)
    return plan


def _evaluate(config: Path, record: dict, plan: dict) -> str:
    """Record costs even if the winner fails a comparison check."""
    result = runner.demo_run_evolution(
        config_file=str(config), artifact_output=config.parent / "runs"
    )
    progress = result.metadata["search_progress"]
    record.update(progress=progress, cost=result.total_cost, seconds=result.runtime_seconds)
    if any(not math.isfinite(x) or x < 0 for x in (result.total_cost, result.runtime_seconds)):
        raise click.ClickException("Cannot account for the run's cost or elapsed time")
    if progress["early_stop"] == "high_failure_rate":
        raise click.ClickException("High failure rate. Remaining searches paused for diagnosis.")
    metrics = result.metrics
    if (
        not progress["scored"]
        or not metrics.get("success")
        or not math.isfinite(metrics["combined_score"])
    ):
        raise click.ClickException("Search did not yield a verified winner")
    identity = require_single_score_identity(
        [plan.get("identity", metrics), metrics], context="discovery campaign"
    )
    plan["identity"] = asdict(identity)
    record["score"] = metrics["combined_score"]
    return result.best_program


def _advance(output: Path, run: dict, era: dict, plan: dict) -> bool:
    """Execute one restart and select the earliest best policy on ties."""
    config = discovery_eras.configure(output, run, era)
    if config is None:
        era["status"] = "budget_exhausted"
        return False
    era["status"] = "running"
    write_json(output / "campaign.json", plan)
    source = _evaluate(config, era, plan)
    program = config.parent / "winner.py"
    program.write_bytes(source.encode())
    era.update(
        status="completed",
        program=str(program.relative_to(output)),
        sha256=file_sha256(program),
        attempts=era["progress"]["attempts"],
    )
    completed = [item for item in run["eras"] if item["status"] == "completed"]
    best = max(completed, key=lambda e: e["score"])
    run.update(
        best_era=best["number"],
        program=best["program"],
        score=best["score"],
        **{key: sum(item[key] for item in completed) for key in ("cost", "seconds", "attempts")},
    )
    return True


def execute(output: Path, plan: dict[str, Any], pause_after: int | None = None) -> None:
    """Run sequentially and rank frozen winners on matched visible scores only."""
    path = output / "campaign.json"
    for run in plan["runs"]:
        if run["status"] == "completed":
            continue
        try:
            if "eras" in run:
                for era in run["eras"]:
                    if era["status"] != "pending":
                        continue
                    if pause_after == 0:
                        plan["status"] = "paused"
                        write_json(path, plan)
                        return
                    plan["status"] = run["status"] = "running"
                    if _advance(output, run, era, plan) and pause_after is not None:
                        pause_after -= 1
                    plan["status"] = run["status"] = "paused"
                    write_json(path, plan)
            else:
                plan["status"] = run["status"] = "running"
                write_json(path, plan)
                _evaluate(output / run["config"], run, plan)
            run["status"] = "completed"
        except (Exception, KeyboardInterrupt):
            for item in run.get("eras", []):
                if item["status"] == "running":
                    item["status"] = "interrupted"
            run["status"] = plan["status"] = "interrupted"
            write_json(path, plan)
            raise
        write_json(path, plan)
    best = max(plan["runs"], key=lambda run: run["score"])
    plan.update(status="completed", best_seed=best["seed"])
    write_json(path, plan)


@click.command()
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False, resolve_path=True),
    required=True,
)
@click.option(
    "--search-seed",
    "seeds",
    multiple=True,
    type=click.IntRange(0, 2**32 - 1),
    default=(20261221, 21261221, 22261221),
    show_default=True,
)
@click.option(
    "--eras",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Divide each search budget across fresh archives.",
)
@click.option(
    "--pause-after",
    type=click.IntRange(min=1),
    help="Pause after this many new eras across the campaign.",
)
@click.option("--resume", is_flag=True, help="Load an existing prepared or paused era campaign.")
@click.option("--iterations", type=click.IntRange(min=1), default=300, show_default=True)
@click.option("--seconds-per-run", type=click.IntRange(min=1), default=43200, show_default=True)
@click.option("--dollars-per-run", type=float, default=10.0, show_default=True)
@click.option(
    "--execute", "launch", is_flag=True, help="Launch paid model calls after preparation."
)
def main(
    output_dir: Path,
    seeds: tuple[int, ...],
    iterations: int,
    seconds_per_run: int,
    dollars_per_run: float,
    launch: bool,
    eras: int,
    pause_after: int | None,
    resume: bool,
) -> None:
    """Write independent discovery configs in a new directory. Offline by default."""
    if resume:
        if not launch:
            raise click.UsageError("Use --resume with --execute to launch the saved plan")
        context = click.get_current_context()
        for name in ("eras", "seeds", "iterations", "seconds_per_run", "dollars_per_run"):
            if context.get_parameter_source(name) == click.core.ParameterSource.COMMANDLINE:
                raise click.UsageError("Resume uses the saved seeds, era count and budgets")
        path = output_dir / "campaign.json"
        if not path.is_file():
            raise click.UsageError("No campaign.json in the requested directory")
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan.get("eras_per_run", 1) < 2 or plan["status"] not in ("prepared", "paused"):
            raise click.UsageError("Only prepared or paused era campaigns can resume")
        try:
            for run in plan["runs"]:
                discovery_eras.checked_file(output_dir, run["config"], run["config_sha256"])
                for era in run["eras"]:
                    if era["status"] == "completed":
                        discovery_eras.checked_file(output_dir, era["program"], era["sha256"])
                        discovery_eras.checked_file(output_dir, era["config"], era["config_sha256"])
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    else:
        if output_dir.exists():
            raise click.UsageError("Choose a new output directory")
        if pause_after and (eras == 1 or not launch):
            raise click.UsageError("--pause-after requires --execute and multiple eras")
        plan = prepare(output_dir, seeds, iterations, seconds_per_run, dollars_per_run, eras)
    click.echo(
        f"{len(plan['runs'])} searches, {plan['eras_per_run']} eras each, "
        f"${plan['budget_dollars']:.2f} total configured budget"
    )
    if launch:
        execute(output_dir, plan, pause_after)
        if plan["status"] == "completed":
            click.echo(f"Best visible score from search seed {plan['best_seed']}")
        else:
            click.echo("Paused at an era checkpoint")
    click.echo(str(output_dir / "campaign.json"))
