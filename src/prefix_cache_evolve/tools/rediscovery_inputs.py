"""Resolve archived programs and search seeds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _resolve_run_program(run_dir: Path) -> tuple[Path, str]:
    """Select the strongest generated mutation when available."""
    generated = run_dir / "best_generated_mutation.py"
    if generated.is_file():
        return generated, "best_generated_mutation"
    winner = run_dir / "best_program.py"
    if winner.is_file():
        return winner, "best_program"
    raise FileNotFoundError(
        f"{run_dir} contains neither best_generated_mutation.py nor best_program.py"
    )


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object when present."""
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _resolve_run_seed(run_dir: Path, summary: dict[str, Any]) -> Path:
    """Resolve the exact source used to initialize a saved evolution run."""
    persisted = run_dir / "seed_program.py"
    if persisted.is_file():
        return persisted
    seed_label = summary.get("seed_program")
    if isinstance(seed_label, str):
        path = Path(seed_label)
        if path.is_file():
            return path
        repository_path = _REPOSITORY_ROOT / path
        if repository_path.is_file():
            return repository_path
    raise FileNotFoundError(
        f"{run_dir} does not contain seed_program.py and its run summary seed is unavailable"
    )
