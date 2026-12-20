"""Parse and normalize experiment geometry options."""

from __future__ import annotations

from prefix_cache_evolve.artifacts import write_json as write_json


def parse_positive_int_csv(value: str, *, option_name: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive integers."""
    if not value.strip():
        return ()
    values = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    if not values:
        return ()
    if any(item <= 0 for item in values):
        raise ValueError(f"{option_name} values must be positive")
    return values


def parse_unique_positive_int_csv(value: str, *, option_name: str) -> tuple[int, ...]:
    """Parse positive integers while preserving order and removing duplicates."""
    values = parse_positive_int_csv(value, option_name=option_name)
    return tuple(dict.fromkeys(values))


def capacity_blocks_for_token_tiers(
    capacity_tokens: tuple[int, ...],
    *,
    block_size_tokens: int,
) -> tuple[int, ...]:
    """Convert fixed token-capacity tiers into exact block counts."""
    if block_size_tokens <= 0:
        raise ValueError("block size tokens must be positive")
    if not capacity_tokens or any(capacity <= 0 for capacity in capacity_tokens):
        raise ValueError("capacity token tiers must be positive")
    if any(capacity % block_size_tokens for capacity in capacity_tokens):
        raise ValueError("capacity token tiers must be divisible by every block size")
    return tuple(capacity // block_size_tokens for capacity in capacity_tokens)


def format_int_tuple(values: tuple[int, ...]) -> str:
    """Format a tuple of integers for compact Markdown tables."""
    return " / ".join(str(value) for value in values)
