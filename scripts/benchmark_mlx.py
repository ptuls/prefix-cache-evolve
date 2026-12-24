"""Run a local, sequential MLX-LM serving experiment with whole-sequence KV entries."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import click
import mlx.core as mx
from mlx_lm import server
from mlx_lm.models.cache import LRUPromptCache
from mlx_lm.models.llama import Model, ModelArgs
from mlx_lm.tokenizer_utils import TokenizerWrapper
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from prefix_cache_evolve.artifacts import file_sha256, write_json
from prefix_cache_evolve.evaluators.contracts import PrefixBlockInfo, RequestInfo
from prefix_cache_evolve.evaluators.utilities import stable_hash
from prefix_cache_evolve.problems.prefix_kv_cache.incumbents import build_current_incumbent
from prefix_cache_evolve.tools.quality_diversity import compact
from prefix_cache_evolve.tools.tune_compact import Parameters


class PolicyOrder(LRUPromptCache.CacheOrder):
    """Rank MLX sequence entries using a supplied eviction function."""

    def __init__(self, policy):
        super().__init__()
        self.policy = policy
        self.entries = {}
        self.now = 0
        self.evictions = 0
        self.elapsed = 0.0

    def push(self, model, tokens, cache_type="assistant"):
        """Associate the inserted sequence with its prompt observations."""
        super().push(model, tokens, cache_type)
        self.entries[(model, tuple(tokens))] = self.pending_block

    def remove(self, model, tokens):
        """Forget replaced and compacted snapshots."""
        super().remove(model, tokens)
        self.entries.pop((model, tuple(tokens)), None)

    def pop(self):
        """Select a victim under count or byte pressure."""
        start = time.perf_counter()
        victim = max(
            self.entries, key=lambda key: self.policy.score_eviction(self.entries[key], self.now)
        )
        model, tokens = victim
        self.remove(model, list(tokens))
        self.evictions += 1
        self.elapsed += time.perf_counter() - start
        return model, list(tokens)


class EvolvedPromptCache(LRUPromptCache):
    """Map one sequential text prompt to one admission and eviction decision."""

    def __init__(self, capacity, factory=build_current_incumbent):
        super().__init__(max_size=capacity)
        self._lru = PolicyOrder(factory(capacity, 16, 0))
        self.pending = None
        self.rejected = 0

    def fetch_nearest_cache(self, model, tokens):
        """Observe the actual number of tokens served by the native cache."""
        cache, rest = super().fetch_nearest_cache(model, tokens)
        start = time.perf_counter()
        order = self._lru
        order.now += 1
        now = order.now
        hits = len(tokens) - len(rest)
        key = stable_hash((model, tuple(tokens)))
        request = RequestInfo(
            now,
            0,
            None,
            len(tokens),
            0,
            "request",
            (),
            recent_admission_pressure=float(len(self) >= self.max_size),
            recent_miss_rate=1 - hits / max(1, len(tokens)),
        )
        policy = order.policy
        policy.on_request_start(request, now)
        block = PrefixBlockInfo(
            block_id=key,
            prefix_hash=key,
            parent_hash=None,
            depth=1,
            start_token=0,
            end_token=len(tokens),
            token_count=len(tokens),
            tenant_id=0,
            created_at=now,
            last_accessed_at=now,
            hit_count=0,
            descendant_count=0,
            active_ref_count=0,
            estimated_recompute_cost=float(len(tokens)),
        )
        if hits:
            match = self._trie.search(model, tokens)
            source = match.exact
            if source is None:
                source = (
                    match.longer
                    if match.common_prefix > len(match.shorter or [])
                    else match.shorter
                )
            if source is not None:
                resident = (model, tuple(source))
                previous = order.entries[resident]
                updated = replace(
                    previous,
                    last_accessed_at=now,
                    hit_count=previous.hit_count + 1,
                    prev_last_accessed_at=previous.last_accessed_at,
                    last_access_gap=now - previous.last_accessed_at,
                )
                order.entries[resident] = updated
                policy.on_cache_hit(updated, request, now)
                if previous.prefix_hash == key:
                    block = updated
        if not hits or block.hit_count == 0:
            policy.on_cache_miss(block, request, now)
        self.pending = (model, tuple(tokens), block, policy.score_admission(block, now) > 0)
        order.elapsed += time.perf_counter() - start
        return cache, rest

    def insert_cache(self, model, tokens, prompt_cache, *, cache_type="assistant"):
        """Apply admission to the completed response for the pending prompt."""
        if self.pending is None:
            raise RuntimeError("Expected a sequential MLX completion")
        owner, prompt, block, admit = self.pending
        self.pending = None
        if owner != model or tuple(tokens[: len(prompt)]) != prompt:
            raise RuntimeError("MLX completion does not match the pending prompt")
        if not admit:
            self.rejected += 1
            return
        # Native insertion may replace an existing key before calling push.
        self._lru.pending_block = block
        super().insert_cache(model, tokens, prompt_cache, cache_type=cache_type)


def provider(model_path):
    """Load local weights or build a small seeded Llama for offline checks."""
    options = SimpleNamespace(
        model=str(model_path) if model_path else None,
        adapter_path=None,
        draft_model=None,
        trust_remote_code=False,
        chat_template=None,
        pipeline=False,
        use_default_chat_template=False,
        kv_bits=None,
        kv_group_size=64,
        quantized_kv_start=0,
        prefill_step_size=512,
    )
    result = server.ModelProvider(options)
    if model_path:
        result.load_default()
        return result
    mx.random.seed(7)
    model = Model(ModelArgs("llama", 64, 2, 128, 4, 1e-5, 256))
    mx.eval(model.parameters())
    vocab = {str(i): i for i in range(255)}
    vocab["[UNK]"] = 255
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    result.tokenizer = TokenizerWrapper(
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    )
    result.model_key = (None, None, None)
    result.model = model
    return result


def run(model_path, cache, prompts):
    """Measure sequential response-generator latency and generated token IDs."""
    models_provider = provider(model_path)
    args = server.GenerationArguments(
        model=server.ModelDescription("default_model", None, None),
        sampling=server.SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.0),
        logits=server.LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
        stop_words=[],
        max_tokens=4,
        num_draft_tokens=0,
        logprobs=False,
        top_logprobs=0,
        seed=7,
        chat_template_kwargs=None,
    )
    generator = server.ResponseGenerator(models_provider, cache)
    outputs = []
    first = []
    latencies = []
    cached = total = 0
    mx.reset_peak_memory()
    try:
        for prompt in prompts:
            request = server.CompletionRequest("text", prompt, [], None, None)
            start = time.perf_counter()
            context, response = generator.generate(request, args)
            tokens = [next(response).token]
            first.append(time.perf_counter() - start)
            tokens.extend(item.token for item in response)
            latencies.append(time.perf_counter() - start)
            outputs.append(tokens)
            total += len(context.prompt)
            cached += context.prompt_cache_count
    finally:
        generator.stop_and_join()
    metrics = {
        "mean_ttft_ms": mean(first) * 1000,
        "mean_latency_ms": mean(latencies) * 1000,
        "tokens_per_second": sum(map(len, outputs)) / sum(latencies),
        "cached_fraction": cached / total,
        "peak_mlx_bytes": mx.get_peak_memory(),
        "resident_kv_bytes": cache.nbytes,
    }
    if isinstance(cache, EvolvedPromptCache):
        metrics.update(
            evictions=cache._lru.evictions,
            rejections=cache.rejected,
            policy_ms=1000 * cache._lru.elapsed,
        )
    return metrics, outputs


def load_winner(path: Path, domain: str, seed: int) -> Parameters:
    """Read coefficients from exactly one frozen transfer fold."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["schema"] != "prefix-kv-cache-transfer-v1":
            raise ValueError("Unknown transfer schema")
        (fold,) = (
            row
            for row in report["folds"]
            if row["held_out"] == domain and row["search_seed"] == seed
        )
        return Parameters(**fold["winner"])
    except (KeyError, TypeError, ValueError) as exc:
        raise click.ClickException(
            f"Invalid or missing transfer fold for {domain}, seed {seed}"
        ) from exc


@click.command()
@click.option(
    "--winner",
    type=(click.Path(exists=True, dir_okay=False, path_type=Path), str, int),
    help="Transfer report, held-out domain and search seed.",
)
@click.option("--model", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--capacity", type=click.IntRange(min=1), default=4)
@click.option("--rounds", type=click.IntRange(min=1), default=3)
def main(model, output, capacity, rounds, winner):
    """Compare MLX-LM's default cache and the evolved whole-sequence adapter."""
    if winner and winner[0].resolve() == output.resolve():
        raise click.ClickException("Output must differ from the transfer report")
    parameters = load_winner(*winner) if winner else None
    prompts = [" ".join([str(i)] * 64) for i in (1, 2, 1, 3, 4, 5, 1, 6, 2, 1) * rounds]
    run(model, LRUPromptCache(1), prompts[:2])
    native, tokens = run(model, LRUPromptCache(capacity), prompts)
    evolved, other = run(model, EvolvedPromptCache(capacity), prompts)
    if tokens != other:
        raise click.ClickException("Cache variants produced different token sequences")
    report = {
        "model": str(model or "seeded-random-llama"),
        "capacity_sequences": capacity,
        "requests": len(prompts),
        "native": native,
        "production": evolved,
        "tokens_equal": True,
    }
    if parameters is not None:
        selected, candidate_tokens = run(
            model, EvolvedPromptCache(capacity, compact(parameters)), prompts
        )
        if tokens != candidate_tokens:
            raise click.ClickException("Transfer winner produced different token sequences")
        path, domain, seed = winner
        report["selected"] = selected
        report["selection"] = {"sha256": file_sha256(path), "held_out": domain, "search_seed": seed}
    write_json(output, report)
    click.echo(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
