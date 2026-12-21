"""Measure prefix demand independent of cache policy and eviction decisions."""

from collections import Counter
from collections.abc import Sequence
from statistics import mean

from prefix_cache_evolve.evaluators.utilities import percentile, request_prefix_hashes
from prefix_cache_evolve.evaluators.workloads import WorkloadRequest

Profile = dict[str, float | None]


def profile(requests: Sequence[WorkloadRequest], size: int, capacity: int) -> Profile:
    """Measure block reuse, prefix growth and demand in request order.

    Size and capacity are in tokens. Each distinct prefix costs one cache slot,
    including a partially filled last block. Distances count intervening steps
    in request order, so consecutive observations have distance one.
    """
    if not requests or size < 1 or capacity < size or capacity % size:
        raise ValueError("Expected requests and an integral positive block capacity")
    seen: dict[int, int] = {}
    sessions: Counter[tuple[int, int]] = Counter()
    tenants: Counter[int] = Counter()
    lengths: list[float] = []
    outputs: list[float] = []
    distances: list[float] = []
    depths: list[float] = []
    reused = deep = tokens = 0
    parents: set[int] = set()
    halves: list[set[int]] = [set(), set()]
    for index, request in enumerate(requests):
        info = request.info
        lengths.append(info.prompt_length)
        outputs.append(request.true_output_length)
        tenants[info.tenant_id] += 1
        if info.session_id is not None:
            sessions[info.tenant_id, info.session_id] += 1
        keys = request_prefix_hashes(request, size)
        parents.update(keys[:-1])
        halves[int(index >= len(requests) / 2)].update(keys)
        for depth, key in enumerate(keys, 1):
            count = min(size, info.prompt_length - (depth - 1) * size)
            tokens += count
            if key in seen:
                distances.append(index - seen[key])
                depths.append(depth)
                reused += count
                if depth > 8:
                    deep += count
            seen[key] = index
    return {
        "prompt_p50": percentile(lengths, 50),
        "prompt_p95": percentile(lengths, 95),
        "output_p95": percentile(outputs, 95),
        "output_to_capacity": mean(outputs) / capacity,
        "reuse_token_fraction": reused / tokens if tokens else 0,
        "deep_reuse_token_fraction": deep / tokens if tokens else 0,
        "reuse_depth_p95": percentile(depths, 95) if depths else None,
        "reuse_distance_p50": percentile(distances, 50) if distances else None,
        "next_request_reuse_fraction": distances.count(1) / len(distances) if distances else None,
        "distinct_blocks_to_capacity": len(seen) * size / capacity,
        "mean_children": len(seen) / (len(parents) + 1),
        "session_coverage": sessions.total() / len(requests),
        "requests_per_known_session": mean(sessions.values()) if sessions else None,
        "largest_tenant_share": max(tenants.values()) / len(requests),
        "second_half_new_fraction": len(halves[1] - halves[0]) / len(halves[1])
        if halves[1]
        else None,
    }


def coverage(reference: Profile, profiles: dict[str, Profile]) -> dict[str, dict]:
    """Compare a reference with each feature's observed synthetic range."""
    result: dict[str, dict] = {}
    for key, target in reference.items():
        values = [v for p in profiles.values() if (v := p[key]) is not None]
        if not values or target is None:
            result[key] = {"status": "unknown"}
            continue
        low, high = min(values), max(values)
        result[key] = {
            "min": low,
            "max": high,
            "status": "below" if target < low else "above" if target > high else "within",
        }
    return result
