"""Cache pressure, hot sets, and tenant skew."""

from __future__ import annotations

import math
import random

from prefix_cache_evolve.evaluators.workloads.shared import (
    WorkloadRequest,
    _block,
    _partial_tail,
    _request,
)


def _multi_tenant_skew(count: int, block_size: int, rng: random.Random) -> list[WorkloadRequest]:
    tenant_roots = {
        tenant: [_block(f"tenant/{tenant}/root/{idx}", block_size) for idx in range(2)]
        for tenant in range(3)
    }
    requests = []
    for request_id in range(count):
        tenant = 0 if request_id % 6 in {0, 1, 2, 3} else (1 if request_id % 6 == 4 else 2)
        branch = _block(f"tenant/{tenant}/branch/{request_id % 5}", block_size)
        tail = _partial_tail(f"tenant/{tenant}/tail/{request_id % 13}", block_size)
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=tenant,
                session_id=tenant * 100 + request_id % 9,
                blocks=[*tenant_roots[tenant], branch, tail],
                request_type="tenant",
                true_output_length=64 + rng.randrange(128),
            )
        )
    return requests


def _phase_shift_prompts(count: int, block_size: int, rng: random.Random) -> list[WorkloadRequest]:
    phases = [
        [_block(f"phase/{phase}/root/{idx}", block_size) for idx in range(2)] for phase in range(2)
    ]
    requests = []
    for request_id in range(count):
        phase = 0 if request_id < count // 2 else 1
        branch = _block(f"phase/{phase}/branch/{request_id % 6}", block_size)
        tail = _partial_tail(f"phase/{phase}/tail/{request_id % 11}", block_size)
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=request_id % 10,
                blocks=[*phases[phase], branch, tail],
                request_type="phase_shift",
                true_output_length=64 + rng.randrange(128),
            )
        )
    return requests


def _hotset_cold_scan(count: int, block_size: int, rng: random.Random) -> list[WorkloadRequest]:
    hot_root = [
        _block("hotset/root/a", block_size),
        _block("hotset/root/b", block_size),
    ]
    hot_prompts = [
        [
            *hot_root,
            _block(f"hotset/branch/{index}", block_size),
            _partial_tail(f"hotset/tail/{index}", block_size),
        ]
        for index in range(4)
    ]
    warm_count = count // 3
    scan_end = 2 * warm_count
    requests = []
    for request_id in range(count):
        if warm_count <= request_id < scan_end:
            blocks = [_block(f"scan/{request_id}/block/{index}", block_size) for index in range(4)]
            blocks[-1] = _partial_tail(f"scan/{request_id}/tail", block_size)
            request_type = "cold_scan"
        else:
            hot_index = request_id % len(hot_prompts)
            blocks = hot_prompts[hot_index]
            request_type = "hotset"
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=request_id % len(hot_prompts),
                blocks=blocks,
                request_type=request_type,
                true_output_length=32 + rng.randrange(64),
            )
        )
    return requests


def _cyclic_working_set_pressure(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _cyclic_working_set_pressure_workload(
        count,
        block_size,
        rng,
        shifted=False,
    )


def _cyclic_working_set_pressure_shifted(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _cyclic_working_set_pressure_workload(
        count,
        block_size,
        rng,
        shifted=True,
    )


def _cyclic_working_set_pressure_workload(
    count: int,
    block_size: int,
    rng: random.Random,
    *,
    shifted: bool,
) -> list[WorkloadRequest]:
    """Builds cyclic working sets slightly larger than common cache capacities."""
    root = [
        _block("cyclic/root/system", block_size),
        _block("cyclic/root/instructions", block_size),
    ]
    small_set_size = 12 if shifted else 9
    large_set_size = 22 if shifted else 17
    prompt_count = large_set_size
    prompts = [
        [
            *root,
            _block(f"cyclic/prompt/{index}/branch", block_size),
            _block(f"cyclic/prompt/{index}/context", block_size),
            _partial_tail(f"cyclic/prompt/{index}/tail", block_size),
        ]
        for index in range(prompt_count)
    ]
    requests = []
    for request_id in range(count):
        in_large_phase = request_id >= count // 2
        working_set_size = large_set_size if in_large_phase else small_set_size
        cycle_position = request_id if not shifted else request_id * 5
        prompt_index = cycle_position % working_set_size
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=prompt_index,
                blocks=prompts[prompt_index],
                request_type=(
                    "cyclic_working_set_large" if in_large_phase else "cyclic_working_set_small"
                ),
                true_output_length=48 + rng.randrange(96),
            )
        )
    return requests


def _tenant_phase_shift_cycles(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _tenant_phase_shift_cycles_workload(count, block_size, rng, shifted=False)


def _tenant_phase_shift_cycles_shifted(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    return _tenant_phase_shift_cycles_workload(count, block_size, rng, shifted=True)


def _tenant_phase_shift_cycles_workload(
    count: int,
    block_size: int,
    rng: random.Random,
    *,
    shifted: bool,
) -> list[WorkloadRequest]:
    """Builds repeated tenant phase shifts with pollution and delayed recovery."""
    tenant_count = 5 if shifted else 4
    hot_prompt_count = 5 if shifted else 4
    pollution_depth = 10 if shifted else 7
    cycle_count = 8 if shifted else 6
    tenant_roots = {
        tenant: [
            _block(f"tenant-cycle/{tenant}/root/system", block_size),
            _block(f"tenant-cycle/{tenant}/root/instructions", block_size),
        ]
        for tenant in range(tenant_count)
    }
    hot_prompts = {
        tenant: [
            [
                *tenant_roots[tenant],
                _block(f"tenant-cycle/{tenant}/hot/{index}/branch", block_size),
                _block(f"tenant-cycle/{tenant}/hot/{index}/context", block_size),
                _partial_tail(f"tenant-cycle/{tenant}/hot/{index}/tail", block_size),
            ]
            for index in range(hot_prompt_count)
        ]
        for tenant in range(tenant_count)
    }
    cycle_length = max(12, math.ceil(count / cycle_count))
    warm_length = max(3, cycle_length // 4)
    pollution_end = max(warm_length + 3, 3 * cycle_length // 4)
    requests = []
    arrival_step = 0
    for request_id in range(count):
        cycle = min(cycle_count - 1, request_id // cycle_length)
        cycle_offset = request_id - cycle * cycle_length
        active_tenant = cycle % tenant_count
        if cycle_offset < warm_length:
            hot_index = (request_id + cycle) % hot_prompt_count
            tenant = active_tenant
            blocks = hot_prompts[tenant][hot_index]
            request_type = "tenant_cycle_warm"
            output_length = 96 + rng.randrange(160)
        elif cycle_offset < pollution_end:
            tenant = (active_tenant + 1 + cycle_offset) % tenant_count
            blocks = [
                *tenant_roots[tenant],
                *[
                    _block(
                        f"tenant-cycle/{cycle}/pollution/{request_id}/{depth}",
                        block_size,
                    )
                    for depth in range(pollution_depth - 2)
                ],
            ]
            blocks[-1] = _partial_tail(
                f"tenant-cycle/{cycle}/pollution/{request_id}/tail",
                block_size,
            )
            request_type = "tenant_cycle_pollution"
            output_length = 24 + rng.randrange(64)
        else:
            hot_index = (request_id + cycle) % hot_prompt_count
            tenant = active_tenant
            blocks = hot_prompts[tenant][hot_index]
            request_type = "tenant_cycle_recovery"
            output_length = 96 + rng.randrange(160)

        if request_id:
            arrival_step += (
                rng.choice((0, 0, 1))
                if request_type == "tenant_cycle_pollution"
                else rng.choice((1, 1, 2, 3))
            )
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=tenant,
                session_id=tenant * 100 + request_id % hot_prompt_count,
                blocks=blocks,
                request_type=request_type,
                true_output_length=output_length,
                arrival_step=arrival_step,
            )
        )
    return requests


def _adversarial_unique_prompts(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    requests = []
    for request_id in range(count):
        blocks = [
            _block(f"unique/{request_id}/block/{idx}/{rng.randrange(10_000)}", block_size)
            for idx in range(4)
        ]
        blocks[-1] = _partial_tail(
            f"unique/{request_id}/block/partial/{rng.randrange(10_000)}",
            block_size,
        )
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=request_id % 4,
                session_id=request_id,
                blocks=blocks,
                request_type="adversarial",
                true_output_length=32 + rng.randrange(64),
            )
        )
    return requests
