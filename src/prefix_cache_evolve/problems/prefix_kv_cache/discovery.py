"""Score independent algorithm proposals against matched visible LRU trials."""

from functools import lru_cache

from prefix_cache_evolve.evaluators.baselines import baseline_lru_blocks
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.evaluation import PrefixKVCacheEvaluator
from prefix_cache_evolve.evaluators.results import EvaluationResult, TrialMetrics
from prefix_cache_evolve.evaluators.savings import SavingsFitness, compute_savings
from prefix_cache_evolve.evaluators.verifier import require_single_score_identity


@lru_cache(maxsize=4)
def _reference(config_json: str, panel_sha: str) -> EvaluationResult:
    """Reuse a verified control within a worker for one immutable panel."""
    config = EvaluatorConfig.model_validate_json(config_json)
    result = PrefixKVCacheEvaluator(config, splits=("train", "validation"))(baseline_lru_blocks)
    if not result.success or result.panel_sha256 != panel_sha:
        raise ValueError("LRU reference failed or differs from the search panel")
    return result


def _scenario(trial: TrialMetrics) -> tuple[str, str, int, int, int]:
    return trial.split, trial.workload, trial.seed, trial.block_size_tokens, trial.capacity_blocks


def discovery_metrics(candidate: EvaluationResult, config: EvaluatorConfig) -> dict:
    """Return robust savings and descriptive feedback without prescribing edits."""
    reference = _reference(config.model_dump_json(), candidate.panel_sha256)
    require_single_score_identity((candidate, reference), context="discovery")
    if len(candidate.trials) != len(reference.trials):
        raise ValueError("Incomplete discovery panel")
    outcomes = []
    for trial, control in zip(candidate.trials, reference.trials, strict=True):
        if trial.split not in ("train", "validation") or _scenario(trial) != _scenario(control):
            raise ValueError("Unexpected discovery trial")
        if trial.invalid or control.invalid:
            raise ValueError("Invalid discovery trial")
        delta = compute_savings(trial.recompute_tokens, control.recompute_tokens)
        outcomes.append((delta, trial))
    outcomes.sort(key=lambda row: row[0])
    scores = SavingsFitness(0.2).evaluate([value for value, _ in outcomes])
    worst = outcomes[:5]
    return {
        "combined_score": scores["fitness"],
        "mean_savings": scores["mean_savings"],
        "lower_cvar_savings": scores["lower_cvar"],
        "per_example_scores": [value for value, _ in worst],
        "feedback_per_example": [
            f"{trial.split}/{trial.workload} seed={trial.seed} capacity={trial.capacity_blocks} "
            f"blocks of {trial.block_size_tokens} tokens, savings vs LRU={value:.4f}, "
            f"hit={trial.token_hit_rate:.4f}, churn per 1000={trial.cache_churn_per_1k:.1f}, "
            f"admission waste={trial.wasted_admission_token_rate:.4f}"
            for value, trial in worst
        ],
    }
