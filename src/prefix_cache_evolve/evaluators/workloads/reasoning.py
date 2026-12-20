"""Concurrent generation and reasoning bursts."""

from __future__ import annotations

import random

from prefix_cache_evolve.evaluators.workloads.shared import (
    WorkloadRequest,
    _block,
    _partial_tail,
    _request,
)


def _concurrent_long_generation(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    root = [
        _block("concurrent/root/a", block_size),
        _block("concurrent/root/b", block_size),
    ]
    branches = [_block(f"concurrent/branch/{index}", block_size) for index in range(12)]
    requests = []
    for request_id in range(count):
        branch_index = request_id % len(branches)
        predicted_output_length = 512 + 64 * (request_id % 4)
        true_output_length = predicted_output_length + rng.randrange(-64, 65)
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=branch_index,
                blocks=[
                    *root,
                    branches[branch_index],
                    _partial_tail(f"concurrent/tail/{request_id % 24}", block_size),
                ],
                request_type="long_generation",
                true_output_length=true_output_length,
                predicted_output_length=predicted_output_length,
                arrival_step=request_id // 2,
            )
        )
    return requests


def _reasoning_burst(count: int, block_size: int, rng: random.Random) -> list[WorkloadRequest]:
    return _reasoning_burst_workload(count, block_size, rng, shifted=False)


def _reasoning_burst_shifted(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _reasoning_burst_workload(count, block_size, rng, shifted=True)


def _reasoning_burst_workload(
    count: int,
    block_size: int,
    rng: random.Random,
    *,
    shifted: bool,
) -> list[WorkloadRequest]:
    """Builds microbursts with noisy, heavy-tailed reasoning outputs."""
    root = [
        _block("reasoning/system", block_size),
        _block("reasoning/developer", block_size),
        _block("reasoning/shared-task", block_size),
    ]
    branches = [_block(f"reasoning/branch/{index}", block_size) for index in range(10)]
    tools = [_block(f"reasoning/schema/{index}", block_size) for index in range(4)]
    long_lengths = (768, 1280, 2048, 3072) if shifted else (384, 640, 1024, 1536)
    burst_width = 4 if shifted else 3
    requests = []
    for request_id in range(count):
        is_reasoning = request_id % 4 != 3
        branch_index = (request_id * (3 if shifted else 1)) % len(branches)
        if is_reasoning:
            true_output_length = long_lengths[request_id % len(long_lengths)]
            prediction_scale = rng.choice((0.60, 0.75, 0.90, 1.10, 1.25))
            request_type = "reasoning_generation_shifted" if shifted else "reasoning_generation"
        else:
            true_output_length = 32 + 16 * (request_id % 4)
            prediction_scale = rng.choice((0.80, 1.00, 1.20))
            request_type = "reasoning_followup_shifted" if shifted else "reasoning_followup"
        predicted_output_length = max(1, round(true_output_length * prediction_scale))
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=request_id % 2,
                session_id=branch_index,
                blocks=[
                    *root,
                    branches[branch_index],
                    tools[branch_index % len(tools)],
                    _partial_tail(
                        f"reasoning/tail/{branch_index}/{request_id % 3}",
                        block_size,
                    ),
                ],
                request_type=request_type,
                priority=int(request_id % 7 == 0),
                true_output_length=true_output_length,
                predicted_output_length=predicted_output_length,
                arrival_step=request_id // burst_width,
            )
        )
    return requests
