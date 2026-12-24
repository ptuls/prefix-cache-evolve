"""Estimate single-weight changes on the legal victims of training decisions."""

from prefix_cache_evolve.evaluators.results import EvaluationResult
from prefix_cache_evolve.evaluators.telemetry import EvictionDecisionSnapshot
from prefix_cache_evolve.tools.tune_compact import EvictionTerms, Parameters, TunableCompactPolicy

MOVES = tuple((key, factor) for key in EvictionTerms._fields for factor in (0.5, 1.5))


class EvictionAudit:
    """Observe a sequential panel without passing future values into the policy."""

    def __init__(self, parameters: Parameters):
        self.parameters = parameters
        self.savings = dict.fromkeys(MOVES, 0.0)

    def factory(self, capacity: int, size: int, seed: int | None) -> TunableCompactPolicy:
        """Keep a read-only view of the current trial's scored features."""
        self.policy = TunableCompactPolicy(self.parameters)
        return self.policy

    def on_eviction_decision(self, snapshot: EvictionDecisionSnapshot) -> None:
        """Charge harmful victim changes as well as crediting beneficial ones."""
        candidates = snapshot.candidates
        if len(candidates) < 2:
            return
        actual = next(
            c.future_value_tokens
            for c in candidates
            if c.block.prefix_hash == snapshot.victim_prefix_hash
        )
        if all(c.future_value_tokens == actual for c in candidates):
            return
        terms = [self.policy.eviction_terms(c.block, snapshot.now) for c in candidates]
        for key, factor in MOVES:
            best = None
            for candidate, contributions in zip(candidates, terms, strict=True):
                score = candidate.score + (factor - 1) * getattr(contributions, key)
                rank = (score, candidate.block.prefix_hash)
                if best is None or rank > best:
                    best = rank
                    alternative = candidate.future_value_tokens
            self.savings[key, factor] += actual - alternative

    def rates(self, result: EvaluationResult) -> dict[tuple[str, float], float]:
        """Normalize by domain token count before averaging across domains."""
        tokens = sum(t.prefill_tokens_saved + t.recompute_tokens for t in result.trials)
        return {move: saved / max(1, tokens) for move, saved in self.savings.items()}
