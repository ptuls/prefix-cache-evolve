"""Serving mixes, evolving templates, and prefix lengths."""

from __future__ import annotations

import random

from prefix_cache_evolve.evaluators.workloads.agentic import _agentic_tool_workflows
from prefix_cache_evolve.evaluators.workloads.pressure import _adversarial_unique_prompts
from prefix_cache_evolve.evaluators.workloads.reasoning import _concurrent_long_generation
from prefix_cache_evolve.evaluators.workloads.sessions import (
    _rag_template_reuse,
    _shared_system_prompt,
)
from prefix_cache_evolve.evaluators.workloads.shared import (
    WorkloadRequest,
    _block,
    _partial_tail,
    _reindex_request,
    _request,
)


def _stochastic_serving_mix(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _stochastic_serving_mix_workload(count, block_size, rng, shifted=False)


def _stochastic_serving_mix_shifted(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _stochastic_serving_mix_workload(count, block_size, rng, shifted=True)


def _stochastic_serving_mix_workload(
    count: int,
    block_size: int,
    rng: random.Random,
    *,
    shifted: bool,
) -> list[WorkloadRequest]:
    source_requests = {
        "chat": _shared_system_prompt(count, block_size, rng),
        "rag": _rag_template_reuse(count, block_size, rng),
        "agent": _agentic_tool_workflows(count, block_size, rng),
        "long": _concurrent_long_generation(count, block_size, rng),
        "oneoff": _adversarial_unique_prompts(count, block_size, rng),
    }
    source_indices = {source_name: 0 for source_name in source_requests}
    regimes: tuple[tuple[tuple[str, float], ...], ...]
    if shifted:
        regimes = (
            (
                ("chat", 0.20),
                ("rag", 0.15),
                ("agent", 0.35),
                ("long", 0.20),
                ("oneoff", 0.10),
            ),
            (
                ("chat", 0.10),
                ("rag", 0.10),
                ("agent", 0.25),
                ("long", 0.35),
                ("oneoff", 0.20),
            ),
            (
                ("chat", 0.10),
                ("rag", 0.10),
                ("agent", 0.15),
                ("long", 0.20),
                ("oneoff", 0.45),
            ),
        )
        burst_probability = 0.70
        max_burst_length = 7
        arrival_gaps = (0, 1, 2, 5)
        arrival_gap_weights = (0.55, 0.30, 0.10, 0.05)
    else:
        regimes = (
            (
                ("chat", 0.45),
                ("rag", 0.25),
                ("agent", 0.15),
                ("long", 0.10),
                ("oneoff", 0.05),
            ),
            (
                ("chat", 0.15),
                ("rag", 0.20),
                ("agent", 0.35),
                ("long", 0.20),
                ("oneoff", 0.10),
            ),
            (
                ("chat", 0.25),
                ("rag", 0.15),
                ("agent", 0.10),
                ("long", 0.15),
                ("oneoff", 0.35),
            ),
        )
        burst_probability = 0.55
        max_burst_length = 5
        arrival_gaps = (0, 1, 2, 5)
        arrival_gap_weights = (0.35, 0.45, 0.15, 0.05)

    requests = []
    active_source = ""
    remaining_burst = 0
    arrival_step = 0
    for request_id in range(count):
        if request_id:
            arrival_step += rng.choices(arrival_gaps, weights=arrival_gap_weights, k=1)[0]
        regime_index = min(2, request_id * len(regimes) // max(1, count))
        regime = regimes[regime_index]
        choices = tuple(choice for choice, _ in regime)
        weights = tuple(weight for _, weight in regime)
        if remaining_burst <= 0:
            active_source = rng.choices(choices, weights=weights, k=1)[0]
            if rng.random() < burst_probability:
                remaining_burst = rng.randrange(2, max_burst_length + 1) - 1
        else:
            remaining_burst -= 1

        source_index = source_indices[active_source]
        source_request = source_requests[active_source][source_index % count]
        source_indices[active_source] += 1
        requests.append(
            _reindex_request(
                source_request,
                request_id=request_id,
                request_type=f"mix_{active_source}_{source_request.info.request_type}",
                arrival_step=arrival_step,
            )
        )
    return requests


def _rolling_template_versions(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _rolling_template_versions_workload(count, block_size, rng, shifted=False)


def _rolling_template_versions_shifted(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _rolling_template_versions_workload(count, block_size, rng, shifted=True)


def _rolling_template_versions_workload(
    count: int,
    block_size: int,
    rng: random.Random,
    *,
    shifted: bool,
) -> list[WorkloadRequest]:
    shared_root = _block("rolling/root/shared", block_size)
    templates = {
        0: [
            shared_root,
            _block("rolling/version/0/instructions", block_size),
            _block("rolling/version/0/schema", block_size),
        ],
        1: [
            shared_root,
            _block("rolling/version/1/instructions", block_size),
            _block("rolling/version/1/schema", block_size),
        ],
        2: [
            _block("rolling/root/revised", block_size),
            _block("rolling/version/2/instructions", block_size),
            _block("rolling/version/2/schema", block_size),
        ],
    }
    tasks = [_block(f"rolling/task/{index}", block_size) for index in range(6)]
    requests = []
    for request_id in range(count):
        phase = min(3, request_id * 4 // max(1, count))
        if shifted:
            if phase == 0:
                version = 0
            elif phase == 1:
                version = int(request_id % 3 == 0)
            elif phase == 2:
                version = 1
            else:
                version = 2 if request_id % 3 else 1
        elif phase == 0:
            version = 0
        elif phase == 1:
            version = int(request_id % 4 == 0)
        elif phase == 2:
            version = int(request_id % 4 != 0)
        else:
            version = int(request_id % 5 == 0)

        task_index = (request_id + version * 2) % len(tasks)
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=request_id % 12,
                blocks=[
                    *templates[version],
                    tasks[task_index],
                    _partial_tail(f"rolling/tail/{request_id}", block_size),
                ],
                request_type=f"rolling_template_v{version}",
                true_output_length=80 + rng.randrange(112),
            )
        )
    return requests


def _heavy_tailed_prefix_lengths(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _heavy_tailed_prefix_lengths_workload(count, block_size, rng, shifted=False)


def _heavy_tailed_prefix_lengths_shifted(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _heavy_tailed_prefix_lengths_workload(count, block_size, rng, shifted=True)


def _heavy_tailed_prefix_lengths_workload(
    count: int,
    block_size: int,
    rng: random.Random,
    *,
    shifted: bool,
) -> list[WorkloadRequest]:
    alpha = 1.25 if shifted else 1.55
    max_depth = 32 if shifted else 20
    doc_count = 6 if shifted else 4
    docs = [
        [_block(f"heavy/doc/{doc_index}/chunk/{depth}", block_size) for depth in range(max_depth)]
        for doc_index in range(doc_count)
    ]
    doc_weights = list(range(doc_count, 0, -1))
    root = [
        _block("heavy/root/system", block_size),
        _block("heavy/root/instructions", block_size),
    ]
    requests = []
    for request_id in range(count):
        doc_index = rng.choices(range(doc_count), weights=doc_weights, k=1)[0]
        body_depth = min(
            max_depth,
            max(2, int(1 + rng.paretovariate(alpha) * (3 if shifted else 2))),
        )
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=request_id % 3,
                session_id=request_id % 16,
                blocks=[
                    *root,
                    *docs[doc_index][:body_depth],
                    _partial_tail(f"heavy/tail/{request_id}", block_size),
                ],
                request_type="heavy_tailed_prefix",
                true_output_length=64 + rng.randrange(224),
            )
        )
    return requests
