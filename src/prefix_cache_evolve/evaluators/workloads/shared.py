"""Request contracts and deterministic prompt construction."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from prefix_cache_evolve.evaluators.contracts import RequestInfo
from prefix_cache_evolve.evaluators.utilities import (
    prefix_role_from_label as _prefix_role_from_label,
)
from prefix_cache_evolve.evaluators.utilities import (
    stable_hash as _stable_hash,
)


@dataclass(frozen=True)
class WorkloadRequest:
    """Simulator-internal request, including true output length."""

    info: RequestInfo
    true_output_length: int
    prompt_tokens: tuple[int, ...] = ()
    prompt_token_roles: tuple[str, ...] = ()
    arrival_step: int | None = None


@dataclass(frozen=True)
class _PromptBlock:
    """Generated prompt block with explicit role metadata."""

    tokens: tuple[int, ...]
    role: str


def _block(
    label: str,
    block_size_tokens: int,
    token_count: int | None = None,
) -> _PromptBlock:
    count = block_size_tokens if token_count is None else max(1, token_count)
    base = _stable_hash(label) % 1_000_000
    tokens = tuple(base + index for index in range(count))
    return _PromptBlock(tokens=tokens, role=_prefix_role_from_label(label))


def _partial_tail(label: str, block_size_tokens: int) -> _PromptBlock:
    token_count = 1 + (_stable_hash(label) % max(block_size_tokens - 1, 1))
    return _block(label, block_size_tokens, token_count=token_count)


def _request(
    *,
    request_id: int,
    tenant_id: int,
    session_id: int,
    blocks: Sequence[_PromptBlock],
    request_type: str,
    priority: int = 0,
    true_output_length: int = 96,
    predicted_output_length: int | None = None,
    arrival_step: int | None = None,
) -> WorkloadRequest:
    tokens = tuple(token for block in blocks for token in block.tokens)
    token_roles = tuple(block.role for block in blocks for _ in block.tokens)
    return WorkloadRequest(
        info=RequestInfo(
            request_id=request_id,
            tenant_id=tenant_id,
            session_id=session_id,
            prompt_length=len(tokens),
            priority=priority,
            request_type=request_type,
            prompt_tokens=(),
            predicted_output_length=predicted_output_length,
        ),
        true_output_length=true_output_length,
        prompt_tokens=tokens,
        prompt_token_roles=token_roles,
        arrival_step=arrival_step,
    )


def _reindex_request(
    request: WorkloadRequest,
    *,
    request_id: int,
    request_type: str,
    arrival_step: int | None = None,
) -> WorkloadRequest:
    """Copies a workload request with a new position and descriptive type."""
    info = request.info
    return WorkloadRequest(
        info=RequestInfo(
            request_id=request_id,
            tenant_id=info.tenant_id,
            session_id=info.session_id,
            prompt_length=info.prompt_length,
            priority=info.priority,
            request_type=request_type,
            prompt_tokens=info.prompt_tokens,
            predicted_output_length=info.predicted_output_length,
        ),
        true_output_length=request.true_output_length,
        prompt_tokens=request.prompt_tokens,
        prompt_token_roles=request.prompt_token_roles,
        arrival_step=request.arrival_step if arrival_step is None else arrival_step,
    )
