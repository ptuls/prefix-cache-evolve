"""Synthetic family dispatch and cross-family mixtures."""

from __future__ import annotations

import random

from prefix_cache_evolve.evaluators.contracts import RequestInfo
from prefix_cache_evolve.evaluators.workloads.agentic import (
    _agent_trace_branching,
    _agentic_tool_workflows,
)
from prefix_cache_evolve.evaluators.workloads.conversations import (
    conversations,
    sample_conversation,
)
from prefix_cache_evolve.evaluators.workloads.pressure import (
    _adversarial_unique_prompts,
    _cyclic_working_set_pressure,
    _cyclic_working_set_pressure_shifted,
    _hotset_cold_scan,
    _multi_tenant_skew,
    _phase_shift_prompts,
    _tenant_phase_shift_cycles,
    _tenant_phase_shift_cycles_shifted,
)
from prefix_cache_evolve.evaluators.workloads.priority import (
    _priority_burst_recovery,
    _priority_burst_recovery_shifted,
    _priority_one_off_noise,
    _priority_one_off_noise_shifted,
)
from prefix_cache_evolve.evaluators.workloads.reasoning import (
    _concurrent_long_generation,
    _reasoning_burst,
    _reasoning_burst_shifted,
)
from prefix_cache_evolve.evaluators.workloads.serving import (
    _heavy_tailed_prefix_lengths,
    _heavy_tailed_prefix_lengths_shifted,
    _rolling_template_versions,
    _rolling_template_versions_shifted,
    _stochastic_serving_mix,
    _stochastic_serving_mix_shifted,
)
from prefix_cache_evolve.evaluators.workloads.sessions import (
    _long_context_mixed,
    _rag_template_reuse,
    _session_continuation_growth,
    _shared_system_prompt,
    _tenant_session_reentry,
)
from prefix_cache_evolve.evaluators.workloads.shared import WorkloadRequest


def build_workload(
    family: str,
    *,
    request_count: int,
    block_size_tokens: int,
    seed: int,
) -> tuple[WorkloadRequest, ...]:
    """Build one deterministic synthetic workload family."""
    rng = random.Random(seed)
    builder = _BUILDERS.get(family)
    if builder is None:
        raise ValueError(f"unknown workload family {family!r}")
    return tuple(builder(request_count, block_size_tokens, rng))


def _cross_family_mixture(count: int, block_size: int, rng: random.Random) -> list[WorkloadRequest]:
    shared = _shared_system_prompt(count // 3, block_size, rng)
    phase = _phase_shift_prompts(count // 3, block_size, rng)
    unique = _adversarial_unique_prompts(count - len(shared) - len(phase), block_size, rng)
    requests = []
    for request_id, request in enumerate([*shared, *phase, *unique]):
        info = request.info
        requests.append(
            WorkloadRequest(
                info=RequestInfo(
                    request_id=request_id,
                    tenant_id=info.tenant_id,
                    session_id=info.session_id,
                    prompt_length=info.prompt_length,
                    priority=info.priority,
                    request_type=f"hidden_{info.request_type}",
                    prompt_tokens=info.prompt_tokens,
                    predicted_output_length=info.predicted_output_length,
                ),
                true_output_length=request.true_output_length,
                prompt_tokens=request.prompt_tokens,
                prompt_token_roles=request.prompt_token_roles,
                arrival_step=request.arrival_step,
            )
        )
    return requests


def _randomized_conversations(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    """Sample parameters and traffic from independent deterministic draws."""
    params = sample_conversation(rng.getrandbits(64))
    return list(conversations(count, block_size, rng.getrandbits(64), params))


_BUILDERS = {
    "randomized_conversations": _randomized_conversations,
    "shared_system_prompt": _shared_system_prompt,
    "rag_template_reuse": _rag_template_reuse,
    "agentic_tool_workflows": _agentic_tool_workflows,
    "agent_trace_branching": _agent_trace_branching,
    "multi_tenant_skew": _multi_tenant_skew,
    "phase_shift_prompts": _phase_shift_prompts,
    "long_context_mixed": _long_context_mixed,
    "session_continuation_growth": _session_continuation_growth,
    "hotset_cold_scan": _hotset_cold_scan,
    "cyclic_working_set_pressure": _cyclic_working_set_pressure,
    "cyclic_working_set_pressure_shifted": _cyclic_working_set_pressure_shifted,
    "concurrent_long_generation": _concurrent_long_generation,
    "reasoning_burst": _reasoning_burst,
    "reasoning_burst_shifted": _reasoning_burst_shifted,
    "stochastic_serving_mix": _stochastic_serving_mix,
    "stochastic_serving_mix_shifted": _stochastic_serving_mix_shifted,
    "rolling_template_versions": _rolling_template_versions,
    "rolling_template_versions_shifted": _rolling_template_versions_shifted,
    "heavy_tailed_prefix_lengths": _heavy_tailed_prefix_lengths,
    "heavy_tailed_prefix_lengths_shifted": _heavy_tailed_prefix_lengths_shifted,
    "priority_burst_recovery": _priority_burst_recovery,
    "priority_burst_recovery_shifted": _priority_burst_recovery_shifted,
    "priority_one_off_noise": _priority_one_off_noise,
    "priority_one_off_noise_shifted": _priority_one_off_noise_shifted,
    "tenant_phase_shift_cycles": _tenant_phase_shift_cycles,
    "tenant_phase_shift_cycles_shifted": _tenant_phase_shift_cycles_shifted,
    "adversarial_unique_prompts": _adversarial_unique_prompts,
    "cross_family_mixture": _cross_family_mixture,
    "tenant_session_reentry": _tenant_session_reentry,
}


def workload_families() -> tuple[str, ...]:
    """Return the available synthetic family names in stable order."""
    return tuple(sorted(_BUILDERS))
