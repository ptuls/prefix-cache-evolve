"""Priority bursts and recovery workloads."""

from __future__ import annotations

import random

from prefix_cache_evolve.evaluators.workloads.shared import (
    WorkloadRequest,
    _block,
    _partial_tail,
    _request,
)


def _priority_burst_recovery(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _priority_burst_recovery_workload(count, block_size, rng, shifted=False)


def _priority_burst_recovery_shifted(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _priority_burst_recovery_workload(count, block_size, rng, shifted=True)


def _priority_burst_recovery_workload(
    count: int,
    block_size: int,
    rng: random.Random,
    *,
    shifted: bool,
) -> list[WorkloadRequest]:
    high_priority = 5 if shifted else 3
    medium_priority = 2 if shifted else 1
    hot_prompt_count = 6 if shifted else 4
    scan_depth = 8 if shifted else 6
    high_during_burst_interval = 7 if shifted else 5
    root = [
        _block("priority/root/system", block_size),
        _block("priority/root/instructions", block_size),
    ]
    hot_prompts = [
        [
            *root,
            _block(f"priority/hot/{index}/branch", block_size),
            _block(f"priority/hot/{index}/context", block_size),
            _partial_tail(f"priority/hot/{index}/tail", block_size),
        ]
        for index in range(hot_prompt_count)
    ]
    medium_prompts = [
        [
            *root,
            _block(f"priority/medium/{index}/branch", block_size),
            _partial_tail(f"priority/medium/{index}/tail", block_size),
        ]
        for index in range(3)
    ]
    warm_end = max(1, count // 4)
    burst_end = max(warm_end + 1, 3 * count // 4)
    requests = []
    arrival_step = 0
    for request_id in range(count):
        if request_id < warm_end:
            hot_index = request_id % len(hot_prompts)
            blocks = hot_prompts[hot_index]
            priority = high_priority
            request_type = "priority_hot_warm"
        elif request_id < burst_end:
            burst_index = request_id - warm_end
            if burst_index % high_during_burst_interval == 0:
                hot_index = (request_id + burst_index // 2) % len(hot_prompts)
                blocks = hot_prompts[hot_index]
                priority = high_priority
                request_type = "priority_hot_during_burst"
            else:
                blocks = [
                    _block(
                        f"priority/background/{request_id}/block/{depth}",
                        block_size,
                    )
                    for depth in range(scan_depth)
                ]
                blocks[-1] = _partial_tail(f"priority/background/{request_id}/tail", block_size)
                priority = 0
                request_type = "priority_background_scan"
        elif request_id % 5 == 0:
            medium_index = request_id % len(medium_prompts)
            blocks = medium_prompts[medium_index]
            priority = medium_priority
            request_type = "priority_medium_recovery"
        else:
            hot_index = request_id % len(hot_prompts)
            blocks = hot_prompts[hot_index]
            priority = high_priority
            request_type = "priority_hot_recovery"

        if request_id:
            arrival_step += (
                rng.choice((0, 0, 1))
                if warm_end <= request_id < burst_end
                else rng.choice((1, 1, 2))
            )
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=priority * 100 + request_id % max(1, hot_prompt_count),
                blocks=blocks,
                request_type=request_type,
                priority=priority,
                true_output_length=(
                    128 + rng.randrange(160) if priority > 0 else 24 + rng.randrange(48)
                ),
                arrival_step=arrival_step,
            )
        )
    return requests


def _priority_one_off_noise(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _priority_one_off_noise_workload(count, block_size, rng, shifted=False)


def _priority_one_off_noise_shifted(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _priority_one_off_noise_workload(count, block_size, rng, shifted=True)


def _priority_one_off_noise_workload(
    count: int,
    block_size: int,
    rng: random.Random,
    *,
    shifted: bool,
) -> list[WorkloadRequest]:
    """Mixes reusable normal traffic with high-priority one-off requests."""
    normal_root = [
        _block("priority-noise/normal/root/system", block_size),
        _block("priority-noise/normal/root/instructions", block_size),
    ]
    normal_prompt_count = 7 if shifted else 5
    normal_prompts = [
        [
            *normal_root,
            _block(f"priority-noise/normal/{index}/branch", block_size),
            _block(f"priority-noise/normal/{index}/context", block_size),
            _partial_tail(f"priority-noise/normal/{index}/tail", block_size),
        ]
        for index in range(normal_prompt_count)
    ]
    high_priority_root = _block("priority-noise/high/root/shared", block_size)
    sequence_length = 5
    high_priority_positions = {2, 3, 4} if shifted else {3, 4}
    high_priority = 6 if shifted else 4
    unique_depth = 8 if shifted else 6
    requests = []
    for request_id in range(count):
        if request_id % sequence_length in high_priority_positions:
            blocks = [
                high_priority_root,
                *[
                    _block(
                        f"priority-noise/high/{request_id}/unique/{depth}",
                        block_size,
                    )
                    for depth in range(unique_depth - 1)
                ],
            ]
            blocks[-1] = _partial_tail(
                f"priority-noise/high/{request_id}/tail",
                block_size,
            )
            priority = high_priority
            request_type = "priority_one_off_noise"
            session_id = 10_000 + request_id
        else:
            normal_index = (request_id // sequence_length + request_id) % len(normal_prompts)
            blocks = normal_prompts[normal_index]
            priority = 0
            request_type = "priority_normal_recurring"
            session_id = normal_index
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=session_id,
                blocks=blocks,
                request_type=request_type,
                priority=priority,
                true_output_length=(
                    160 + rng.randrange(192) if priority > 0 else 48 + rng.randrange(80)
                ),
            )
        )
    return requests
