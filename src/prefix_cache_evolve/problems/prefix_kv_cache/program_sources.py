"""Resolve and normalize archived program sources."""

from __future__ import annotations

from typing import Any

from prefix_cache_evolve.artifacts import write_json as write_json


def elite_source(elite: dict[str, Any]) -> str:
    """Return source text from a Levi snapshot elite."""
    return str(elite.get("content") or elite.get("code") or "")


def normalized_source(source: str) -> str:
    """Normalize source for exact seed-versus-generated identity checks."""
    return source.strip()
