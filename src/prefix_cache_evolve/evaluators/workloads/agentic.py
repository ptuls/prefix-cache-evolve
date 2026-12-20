"""Agent tool use and branching traces."""

from __future__ import annotations

import random

from prefix_cache_evolve.evaluators.workloads.shared import (
    WorkloadRequest,
    _block,
    _partial_tail,
    _PromptBlock,
    _request,
)


def _agentic_tool_workflows(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    """Build interleaved tool workflows with forks, resumptions, and replans."""
    root = [
        _block("agentic/root/system", block_size),
        _block("agentic/root/instructions", block_size),
    ]
    schemas = [
        _block("agentic/schema/actions", block_size),
        _block("agentic/schema/observations", block_size),
    ]
    workflow_count = 6
    workflow_roots = {
        workflow_id: _block(f"agentic/workflow/{workflow_id}/branch/root", block_size)
        for workflow_id in range(workflow_count)
    }
    action_blocks = [
        _block(f"agentic/tool/action/{action_id}", block_size) for action_id in range(10)
    ]
    shared_observations = [
        _block(f"agentic/tool/observation/shared/{observation_id}", block_size)
        for observation_id in range(12)
    ]
    routes: dict[tuple[int, int], list[_PromptBlock]] = {
        (workflow_id, route_id): []
        for workflow_id in range(workflow_count)
        for route_id in range(2)
    }
    active_routes = {workflow_id: 0 for workflow_id in range(workflow_count)}
    workflow_visits = {workflow_id: 0 for workflow_id in range(workflow_count)}
    workflow_schedule = (0, 1, 2, 0, 3, 1, 4, 0, 5, 2, 1, 3)
    requests = []
    for request_id in range(count):
        workflow_id = workflow_schedule[request_id % len(workflow_schedule)]
        visit_index = workflow_visits[workflow_id]
        workflow_visits[workflow_id] += 1
        route_id = active_routes[workflow_id]
        history = list(routes[(workflow_id, route_id)])
        other_route_id = 1 - route_id
        other_history = routes[(workflow_id, other_route_id)]
        request_type = "agentic_step"

        if visit_index % 11 == 5:
            route_id = other_route_id
            history = list(history)
            active_routes[workflow_id] = route_id
            request_type = "agentic_fork"
        elif visit_index % 13 == 9 and len(history) >= 6:
            rollback_blocks = min(len(history), 2 + visit_index % 3)
            history = history[:-rollback_blocks]
            request_type = "agentic_replan"
        elif visit_index % 7 == 6 and other_history:
            route_id = other_route_id
            history = list(other_history)
            active_routes[workflow_id] = route_id
            request_type = "agentic_resume"

        step_count = 1 + int(request_id % 4 == 0) + int(request_id % 15 == 0)
        for step_index in range(step_count):
            action_id = (request_id * 3 + workflow_id * 5 + route_id + step_index) % len(
                action_blocks
            )
            history.append(action_blocks[action_id])
            if (request_id + workflow_id + step_index) % 3 == 0:
                observation_id = (action_id + request_id // 3 + route_id) % len(shared_observations)
                history.append(shared_observations[observation_id])
            else:
                history.append(
                    _block(
                        "agentic/tool/observation/unique/"
                        f"{workflow_id}/{route_id}/{request_id}/{step_index}",
                        block_size,
                    )
                )
        routes[(workflow_id, route_id)] = history
        tail = _partial_tail(
            f"agentic/tail/{workflow_id}/{route_id}/{request_id}",
            block_size,
        )
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=workflow_id * 10 + route_id,
                blocks=[
                    *root,
                    *schemas,
                    workflow_roots[workflow_id],
                    *history,
                    tail,
                ],
                request_type=request_type,
                true_output_length=80 + rng.randrange(224),
            )
        )
    return requests


def _agent_trace_branching(
    count: int, block_size: int, rng: random.Random
) -> list[WorkloadRequest]:
    root = [_block("agent/root/a", block_size), _block("agent/root/b", block_size)]
    schema = [_block(f"agent/schema/{index}", block_size) for index in range(3)]
    branches = [_block(f"agent/branch/{idx}", block_size) for idx in range(4)]
    tool_calls = [_block(f"agent/tool-call/{idx}", block_size) for idx in range(6)]
    tool_results = [_block(f"agent/tool-result/shared/{idx}", block_size) for idx in range(8)]
    histories: dict[int, list[_PromptBlock]] = {
        branch_index: [] for branch_index in range(len(branches))
    }
    requests = []
    for request_id in range(count):
        branch_idx = (request_id // 2 + request_id) % len(branches)
        history = list(histories[branch_idx])
        request_type = "agent_loop"
        if request_id % 11 == 10 and len(history) >= 4:
            history = history[:-2]
            request_type = "agent_retry"

        loop_count = 1 + int(request_id % 3 == 0)
        for loop_index in range(loop_count):
            tool_index = (request_id + branch_idx * 3 + loop_index) % len(tool_calls)
            history.append(tool_calls[tool_index])
            if (request_id + loop_index) % 4 == 0:
                result_index = (tool_index + request_id // 4) % len(tool_results)
                history.append(tool_results[result_index])
            else:
                history.append(
                    _block(
                        f"agent/tool-result/unique/{branch_idx}/{request_id}/{loop_index}",
                        block_size,
                    )
                )
        histories[branch_idx] = history
        tail = _partial_tail(f"agent/tail/{branch_idx}/{request_id}", block_size)
        requests.append(
            _request(
                request_id=request_id,
                tenant_id=0,
                session_id=branch_idx,
                blocks=[*root, *schema, branches[branch_idx], *history, tail],
                request_type=request_type,
                true_output_length=96 + rng.randrange(192),
            )
        )
    return requests
