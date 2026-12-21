"""Seeded interleaved conversations with growing and branching histories."""

import random
from dataclasses import dataclass, replace

from prefix_cache_evolve.evaluators.workloads.shared import WorkloadRequest, _block, _request


@dataclass(frozen=True)
class ConversationParameters:
    """Control session locality and prompt growth in native blocks."""

    active_sessions: int = 4
    tenants: int = 16
    max_turns: int = 6
    initial_blocks: int = 12
    growth_blocks: int = 18
    continuation: float = 0.95
    fork_probability: float = 0.05
    arrival_gap: int = 10

    def __post_init__(self) -> None:
        if (
            min(
                self.active_sessions,
                self.tenants,
                self.max_turns,
                self.initial_blocks,
                self.growth_blocks,
                self.arrival_gap,
            )
            < 1
        ):
            raise ValueError("Conversation counts and gaps must be positive")
        if not 0 <= self.continuation <= 1 or not 0 <= self.fork_probability <= 1:
            raise ValueError("Conversation probabilities must be in [0, 1]")


def sample_conversation(seed: int) -> ConversationParameters:
    """Draw a repeatable mix of session pressure, locality and depth."""
    rng = random.Random(seed)
    return ConversationParameters(
        active_sessions=rng.choice((1, 4, 8, 16)),
        tenants=rng.choice((4, 16, 32)),
        max_turns=rng.randint(3, 10),
        initial_blocks=rng.choice((2, 6, 12, 24)),
        growth_blocks=rng.choice((4, 12, 20, 32)),
        continuation=rng.uniform(0.4, 1),
        fork_probability=rng.uniform(0, 0.25),
        arrival_gap=rng.choice((1, 4, 10)),
    )


def conversations(
    count: int, size: int, seed: int, params: ConversationParameters
) -> tuple[WorkloadRequest, ...]:
    """Generate requests retaining prior inputs and opaque generated turns."""
    if count < 1 or size < 1:
        raise ValueError("Expected positive request count and block size")
    rng = random.Random(seed)
    # Keep only active sessions. A fork resumes an earlier completed turn.
    active: dict[int, tuple[int, int, int, list[tuple[int, ...]]]] = {}
    requests = []
    slot = 0
    for index in range(count):
        if index and params.active_sessions > 1 and rng.random() >= params.continuation:
            slot = (slot + rng.randrange(1, params.active_sessions)) % params.active_sessions
        if slot not in active:
            active[slot] = (
                index,
                rng.randrange(params.tenants),
                rng.randint(1, params.max_turns),
                [],
            )
        session, tenant, limit, history = active[slot]
        prefix: tuple[int, ...] = ()
        if history:
            prefix = history[-1]
            if len(history) > 1 and rng.random() < params.fork_probability:
                prefix = rng.choice(history[:-1])
        length = rng.randint(1, size * (2 if history else 2 * params.initial_blocks))
        output = rng.randint(1, 2 * size * params.growth_blocks)
        user = _block(f"conversation/{seed}/{index}/user", size, length)
        answer = _block(f"conversation/{seed}/{index}/answer", size, output)
        prompt = prefix + user.tokens
        request = _request(
            request_id=index,
            tenant_id=tenant,
            session_id=session,
            blocks=[replace(user, tokens=prompt)],
            request_type="conversation",
            true_output_length=output,
            arrival_step=index * params.arrival_gap,
        )
        requests.append(request)
        history.append(prompt + answer.tokens)
        if len(history) == limit:
            del active[slot]
    return tuple(requests)
