"""Shared templates, retrieval, and session workloads."""

from __future__ import annotations

import random

from prefix_cache_evolve.evaluators.workloads.shared import (
    WorkloadRequest,
    _block,
    _partial_tail,
    _PromptBlock,
    _request,
)


def _shared_system_prompt(count: int, block_size: int, rng: random.Random) -> list[WorkloadRequest]:
    system = [
        _block("shared-system/a", block_size),
        _block("shared-system/b", block_size),
    ]
    tasks = [_block(f"shared-task/{idx}", block_size) for idx in range(5)]
    requests = []
    for request_id in range(count):
        task = tasks[request_id % len(tasks)]
        tail = _partial_tail(f"shared-tail/{request_id % 11}", block_size)
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=request_id % 8,
                blocks=[*system, task, tail],
                request_type="chat",
                true_output_length=64 + rng.randrange(96),
            )
        )
    return requests


def _rag_template_reuse(count: int, block_size: int, rng: random.Random) -> list[WorkloadRequest]:
    template = [
        _block("rag/template/a", block_size),
        _block("rag/template/b", block_size),
    ]
    chunks = [_block(f"rag/chunk/{idx}", block_size) for idx in range(8)]
    requests = []
    for request_id in range(count):
        chunk = chunks[(request_id // 2 + request_id) % len(chunks)]
        suffix = _partial_tail(f"rag/query/{request_id % 17}", block_size)
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=request_id % 13,
                blocks=[*template, chunk, suffix],
                request_type="rag",
                true_output_length=48 + rng.randrange(80),
            )
        )
    return requests


def _long_context_mixed(count: int, block_size: int, rng: random.Random) -> list[WorkloadRequest]:
    docs = [[_block(f"doc/{doc}/block/{idx}", block_size) for idx in range(6)] for doc in range(4)]
    requests = []
    for request_id in range(count):
        doc = docs[(request_id // 3) % len(docs)]
        length = 3 + (request_id % 4)
        tail = _partial_tail(f"doc/tail/{request_id % 19}", block_size)
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=request_id % 9,
                blocks=[*doc[:length], tail],
                request_type="long_context",
                true_output_length=96 + rng.randrange(160),
            )
        )
    return requests


def _session_continuation_growth(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    system = [
        _block("session/shared-system/a", block_size),
        _block("session/shared-system/b", block_size),
    ]
    session_count = 4
    session_roots = {
        session_id: _block(f"session/{session_id}/root", block_size)
        for session_id in range(session_count)
    }
    histories: dict[int, list[_PromptBlock]] = {
        session_id: [] for session_id in range(session_count)
    }
    requests = []
    for request_id in range(count):
        session_id = request_id % session_count
        turn = _block(
            f"session/{session_id}/turn/{len(histories[session_id])}",
            block_size,
        )
        histories[session_id].append(turn)
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=session_id,
                blocks=[*system, session_roots[session_id], *histories[session_id]],
                request_type="session_continuation",
                true_output_length=64 + rng.randrange(128),
            )
        )
    return requests


def _tenant_session_reentry(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    tenant_roots = {
        tenant: [_block(f"reentry/tenant/{tenant}/root/{index}", block_size) for index in range(2)]
        for tenant in range(3)
    }
    session_contexts = {
        (tenant, session): [
            _block(
                f"reentry/tenant/{tenant}/session/{session}/context/{index}",
                block_size,
            )
            for index in range(3)
        ]
        for tenant in range(3)
        for session in range(4)
    }
    tenant_pattern = (0, 1, 0, 2, 0, 1, 2, 0)
    visits = {key: 0 for key in session_contexts}
    requests = []
    for request_id in range(count):
        tenant = tenant_pattern[request_id % len(tenant_pattern)]
        session = (request_id // len(tenant_pattern) + 3 * tenant) % 4
        visits[(tenant, session)] += 1
        stable_context = session_contexts[(tenant, session)]
        stable_depth = 2 if visits[(tenant, session)] == 1 else 3
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=tenant,
                session_id=tenant * 100 + session,
                blocks=[
                    *tenant_roots[tenant],
                    *stable_context[:stable_depth],
                    _partial_tail(
                        f"reentry/tail/{tenant}/{session}/{request_id}",
                        block_size,
                    ),
                ],
                request_type="tenant_session_reentry",
                true_output_length=48 + rng.randrange(96),
            )
        )
    return requests
