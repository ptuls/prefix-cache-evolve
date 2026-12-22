"""Plan budgeted restarts and preserve the strongest visible policy for each seed."""

import math
import random
from pathlib import Path
from typing import Any

import yaml

from prefix_cache_evolve.artifacts import file_sha256
from prefix_cache_evolve.workflow.config import ConfigLoader


def schedule(
    count: int, seed: int, iterations: int, seconds: int, dollars: float
) -> list[dict[str, Any]]:
    """Split integer budgets exactly and assign reproducible search seeds."""

    def share(total: int, index: int) -> int:
        return total // count + int(index < total % count)

    phases = []
    rng = random.Random(seed)
    seeds = {seed}
    for index in range(count):
        phase = "discover" if index == 0 else "refine" if index == count - 1 else "challenge"
        if index:
            seed = rng.randrange(2**32)
            while seed in seeds:
                seed = rng.randrange(2**32)
            seeds.add(seed)
        phases.append(
            {
                "number": index + 1,
                "phase": phase,
                "seed": seed,
                "iterations": share(iterations, index),
                "budget_seconds": share(seconds, index),
                "budget_dollars": dollars / count,
                "status": "pending",
            }
        )
    return phases


def checked_file(output: Path, relative: str, digest: str) -> Path:
    """Reject edited or missing campaign inputs before launching another model."""
    path = (output / relative).resolve()
    if (
        not path.is_relative_to(output.resolve())
        or not path.is_file()
        or file_sha256(path) != digest
    ):
        raise ValueError(f"Missing or changed campaign input {relative}")
    return path


def configure(output: Path, run: dict, era: dict) -> Path | None:
    """Generate an isolated Levi config with a share of the original run budget."""
    base = checked_file(output, run["config"], run["config_sha256"])
    config = ConfigLoader().load(base).raw
    completed = [e for e in run["eras"] if e["status"] == "completed"]
    for key, actual in (
        ("max_iterations", "attempts"),
        ("budget_seconds", "seconds"),
        ("budget_dollars", "cost"),
    ):
        allocated = era["iterations" if key == "max_iterations" else key]
        remaining = config[key] - math.fsum(e[actual] for e in completed)
        limit = min(allocated, remaining)
        if limit <= 0:
            return None
        config[key] = int(limit) if key == "max_iterations" else limit

    phase = era["phase"]
    directory = base.parent / f"era-{era['number']:02d}-{phase}"
    directory.mkdir()
    config["output_dir"] = str(directory / "levi")
    config["search"]["seed"] = era["seed"]
    if completed:
        winner = max(completed, key=lambda e: e["score"])
        seed = checked_file(output, winner["program"], winner["sha256"])
        (directory / "seed_program.py").write_bytes(seed.read_bytes())
        config["search"]["seed_program"] = "seed_program.py"
        era["parent_era"] = winner["number"]

    # Reserve most trials for evolution even with short eras.
    attempts = config["max_iterations"]
    variants = 0 if phase == "refine" or attempts < 24 else 1
    diversity = min(8 if phase == "discover" else 4, attempts // 8)
    config["init"].update(
        n_diverse_seeds=0 if phase == "refine" else diversity, n_variants_per_seed=variants
    )
    shifts = config["punctuated_equilibrium"]
    shifts.update(
        enabled=phase != "refine",
        interval=max(2, min(20, attempts // 5)),
        n_variants=min(4, attempts // 10),
    )
    stopping = config["search"]["stopping"]
    stopping.update(
        patience=min(stopping["patience"], max(5, attempts // 2)),
        stale_shifts=0 if phase == "refine" else min(5, attempts // shifts["interval"] // 2),
    )
    if phase == "challenge":
        config["search"]["notes"] = (
            "Challenge the strongest policy so far with alternative state "
            "representations and decision rules."
        )
    elif phase == "refine":
        config["search"]["notes"] = (
            "Refine the strongest policy. Focus on its weakest observed scenarios "
            "and simplify redundant state."
        )
    path = directory / "evolution.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    era["config"] = str(path.relative_to(output))
    era["config_sha256"] = file_sha256(path)
    return path
