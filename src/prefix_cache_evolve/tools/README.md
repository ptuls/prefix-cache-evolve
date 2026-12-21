# Analysis And Report Tools

`prefix-cache-tools analyze policy-costs` compares raw behavior, implementation
AST, callback wall/CPU distributions, eviction scans and sampled retained state
in the same pinned Docker image. Repeat `--candidate` and `--baseline` to compare
policies; `--reference` checks exact visible-behavior simplifications. See the
[two-stage search and measurement guide](../../../docs/policy_costs.md).

This directory owns the consolidated `prefix-cache-tools` command tree for
diagnostic analysis, causal experiments, controlled ablations, and deterministic
tuning. Run commands from the repository root after installing the development
environment:

```bash
make setup-dev
.venv/bin/prefix-cache-tools --help
```

Use JSON artifacts as the machine-readable record. Markdown outputs are
convenience summaries, while the interpretation and retained lessons belong in
the research log. Do not compare scores with different `verifier_version`,
`panel_sha256`, or `evaluation_context_sha256` values.

## Command Tree

```text
prefix-cache-tools
├── analyze
│   ├── eviction
│   ├── reasoning-kv
│   ├── rediscovery
│   └── regret
├── ablate
│   └── structured
├── datasets
│   ├── lmcache-agentic
│   ├── mooncake
│   ├── trace-panel
│   ├── temporal-trace-panel
│   └── wildchat
├── incumbents
│   ├── list
│   └── validate
└── tune
    └── compact
```

Run any command with `--help` for its complete option list:

```bash
.venv/bin/prefix-cache-tools analyze regret --help
```

## Incumbent Registry

List the immutable promoted-policy bundles and validate their source,
provenance, complexity, and benchmark pins:

```bash
.venv/bin/prefix-cache-tools incumbents list
.venv/bin/prefix-cache-tools incumbents validate
```

Promotion creates a new bundle and changes the current role in
`incumbents/registry.json`; existing bundle source is never overwritten.

## Analyses

### Eviction Specialist Analysis

Compares eviction choices, measures same-state avoidable choices, evaluates
specialist variants, and reports compact distillations.

```bash
.venv/bin/prefix-cache-tools analyze eviction
```

Default outputs:

- `artifacts/prefix_kv_cache_eviction_analysis.json`
- `artifacts/prefix_kv_cache_eviction_analysis.md`

This analysis can identify useful eviction mechanisms, but it does not promote a
candidate. Promotion still requires complete-policy composition and fail-closed
cross-panel adjudication.

### Admission And Eviction Regret

The default mode audits avoidable admission, avoidable rejection, and
value-weighted avoidable eviction by workload-capacity-seed group.

```bash
.venv/bin/prefix-cache-tools analyze regret
```

Default outputs:

- `artifacts/prefix_kv_cache_admission_eviction_regret_audit.json`
- `artifacts/prefix_kv_cache_admission_eviction_regret_audit.md`

The same command exposes three mutually exclusive mechanism experiments.

Measure oracle and policy-implied admission shadow-price trajectories:

```bash
.venv/bin/prefix-cache-tools analyze regret \
  --shadow-price \
  --splits validation \
  --capacity-blocks 8 --capacity-blocks 16 \
  --capacity-blocks 24 --capacity-blocks 48
```

Default output:
`artifacts/prefix_kv_cache_shadow_price_tracking.json`.

Run the crossed incumbent/oracle admission-by-eviction causal factorial:

```bash
.venv/bin/prefix-cache-tools analyze regret --causal-components
```

Default output:
`artifacts/prefix_kv_cache_causal_component_factorial.json`.

Cross every distinct built-in admission policy with representative eviction
rules:

```bash
.venv/bin/prefix-cache-tools analyze regret --all-admission-policies
```

Default outputs:

- `artifacts/prefix_kv_cache_admission_eviction_policy_matrix.json`
- `artifacts/prefix_kv_cache_admission_eviction_policy_matrix.md`

Use repeated `--splits`, `--workloads`, `--seeds`, and, where supported,
`--capacity-blocks` options to select a smaller panel. These narrower runs are
diagnostics unless the scope is explicitly part of a declared experiment.

### Shared Reasoning-KV Pressure

Replays registered policies with active decode KV charged against the same
capacity as reusable prefixes.

```bash
.venv/bin/prefix-cache-tools analyze reasoning-kv
```

Default outputs:

- `artifacts/prefix_kv_cache_reasoning_kv_analysis.json`
- `artifacts/prefix_kv_cache_reasoning_kv_analysis.md`

This is a robustness analysis. It demonstrates when prefix eviction alone is
insufficient; it is not a scheduler benchmark.

### Weak-Seed Rediscovery

Adjudicates saved weak-seed evolution runs against the unchanged canonical
selection, probe, and hidden panels.

```bash
.venv/bin/prefix-cache-tools analyze rediscovery \
  --run artifacts/prefix_kv_cache_rediscovery_runs/weak_initial/<run-a> \
  --run artifacts/prefix_kv_cache_rediscovery_runs/weak_initial/<run-b>
```

Default output:
`artifacts/prefix_kv_cache_rediscovery_analysis.json`.

A generated candidate is behaviorally close only when it is valid, deployable,
passes the agentic gate, and recovers the configured weak-seed-to-incumbent
charged-score gap on every canonical panel. Two distinct successful search seeds
are required to support the discoverability claim. `--quick` is smoke-only and
must not be used for the final verdict.

## Ablation And Tuning

### Structured Policy Ablation

Disables structured policy terms one at a time to measure which mechanisms
carry behavior.

```bash
.venv/bin/prefix-cache-tools ablate structured
```

Default outputs:

- `artifacts/prefix_kv_cache_structured_ablation.json`
- `artifacts/prefix_kv_cache_structured_ablation.md`

### Compact Policy Tuning

Samples compact-policy coefficients on a quick panel, then evaluates the top
samples on the full panel. Results are emitted as JSON lines on standard output.

```bash
.venv/bin/prefix-cache-tools tune compact --samples 180 --full-top 12
```

Use `--decay-ablation` to evaluate explicit frequency and priority half-lives:

```bash
.venv/bin/prefix-cache-tools tune compact \
  --decay-ablation \
  --frequency-half-life 12 \
  --priority-half-life 1.5
```

Tuning proposes parameter sets; it does not edit or promote a policy source.

## Evaluator-Owned Reports

The main `prefix-cache-evolve` runner owns reports that directly evaluate a
candidate or replay a trace. Inspect all available report modes with:

```bash
.venv/bin/prefix-cache-evolve --help
```

Common reports include:

```bash
# Baseline comparison.
.venv/bin/prefix-cache-evolve \
  --baseline-report \
  --candidate-program src/prefix_cache_evolve/problems/prefix_kv_cache/incumbents/production_16tok_20260609/policy.py

# Quarantined probe and hidden final-adjudication panels.
.venv/bin/prefix-cache-evolve \
  --probe-report \
  --candidate-program src/prefix_cache_evolve/problems/prefix_kv_cache/incumbents/production_16tok_20260609/policy.py
.venv/bin/prefix-cache-evolve \
  --hidden-report \
  --candidate-program src/prefix_cache_evolve/problems/prefix_kv_cache/incumbents/production_16tok_20260609/policy.py

# Block-size robustness and score-weight sensitivity.
.venv/bin/prefix-cache-evolve \
  --block-size-report \
  --candidate-program src/prefix_cache_evolve/problems/prefix_kv_cache/incumbents/production_16tok_20260609/policy.py
.venv/bin/prefix-cache-evolve \
  --sensitivity-report \
  --candidate-program src/prefix_cache_evolve/problems/prefix_kv_cache/incumbents/production_16tok_20260609/policy.py
```

Trace calibration and replay consume user-supplied anonymized metadata:

```bash
.venv/bin/prefix-cache-evolve --calibrate-trace trace.jsonl
.venv/bin/prefix-cache-evolve \
  --replay-trace trace.jsonl \
  --candidate-program src/prefix_cache_evolve/problems/prefix_kv_cache/incumbents/production_16tok_20260609/policy.py
```

See `configs/prefix_kv_trace_schema.json` and `docs/reproducibility.md` before
publishing trace-derived results.

### WildChat Conversion

Install the optional dataset and tokenizer dependencies, then stream the
official [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M)
dataset or convert a local JSON, JSONL, or Parquet export:

```bash
make setup-wildchat
export PREFIX_CACHE_TRACE_HASH_KEY="$(openssl rand -hex 32)"

.venv/bin/prefix-cache-tools datasets wildchat \
  --conversation-limit 10000 \
  --minimum-requests-per-conversation 2
```

Default outputs:

- `artifacts/traces/wildchat.jsonl`
- `artifacts/traces/wildchat.jsonl.manifest.json`

The manifest records the resolved Hugging Face commit, tokenizer, HMAC-key
fingerprint, conversion parameters, source limitations, and output SHA-256.
The converter does not write raw messages or identifiers to the trace,
manifest, or temporary sorting database. Hugging Face and local source caching
remain governed by the source loader. The same private HMAC key is required to
reproduce identical prefix hashes.

WildChat supplies assistant response-completion timestamps and a timestamp for
the last response in each conversation. By default these recorded message times
serve as replay proxies. Missing times use `--turn-spacing-ms`, bounded by
neighboring recorded responses and anchored at the last response when needed.
`--timestamp-mode synthetic` ignores message timestamps and spaces every turn.
The manifest counts recorded and synthetic timestamps. Turn IDs distinguish
sessions with identical content and deduplicate overlapping snapshots. Recorded
times override inferred duplicates; inferred times are adjusted when necessary
to preserve conversation order across snapshots.
The canonical chat serialization cannot reproduce the provider's private system
prompt or exact serving template, and completion times are not request arrivals.
Report this as conversation-derived replay, not production-trace replay.

### LMCache Agentic Conversion

The LMCache Agentic Traces already provide cumulative agent-session inputs,
output lengths, and measured gaps between tool iterations. Convert a pinned
Hugging Face revision or a local JSON, JSONL, or Parquet file:

```bash
export PREFIX_CACHE_TRACE_HASH_KEY="$(openssl rand -hex 32)"

.venv/bin/prefix-cache-tools datasets lmcache-agentic \
  --dataset-revision 6e043b9e89865df3aec19fd5679286b683bfd70e \
  --output artifacts/traces/lmcache-agentic.jsonl
```

The converter validates strict cumulative growth within each session and
writes content-free HMAC prefix paths. It retains measured `pre_gap` values and
adds a deterministic proxy for the preceding decode duration. Because the
source has no absolute cross-session arrival times, sessions are assigned to
deterministic closed-loop concurrency lanes. Tokenization and canonical prompt
serialization approximate each provider's private template. Treat the result
as collected-agent replay rather than production serving telemetry.

### Mooncake Conversion

Convert the native public Mooncake trace format while preserving its 512-token
cumulative prefix hashes and request-arrival timestamps:

```bash
.venv/bin/prefix-cache-tools datasets mooncake \
  --input .cache/mooncake/toolagent_trace.jsonl \
  --expected-sha256 48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71 \
  --output artifacts/traces/mooncake-toolagent.jsonl
```

The output path must be new. `OUTPUT.manifest.json` records checksums, geometry,
counts, and unavailable metadata. Session and tenant identifiers use one unknown
placeholder, and priority is zero. The converter validates cumulative hash
relationships and retains the native granularity; it cannot recover session
holdouts or finer-grained sharing. Use `--replay-trace` with
`--block-size-tokens 512`, and size capacity in those blocks. The full pinned
download and replay recipe is in the
[production replay guide](../../../docs/reproducibility.md#agentic-production-replay-mooncake).

For production sources without session identities, use `datasets temporal-trace-panel`
with repeated `--window SPLIT START_MS END_MS` arguments. This preserves every
request within each disjoint time window and keeps identity placeholders unchanged.
It checks chronological split ordering and writes hash-pinned traces plus a
manifest and evolution config. Temporal separation does not imply independent
sessions; each window starts cold. See the [production evolution recipe](
../../../docs/reproducibility.md#production-trace-evolution-with-chronological-holdouts)
for the native-block configuration, Docker isolation, budgets, and final holdout.
For a focused comparison, repeat `--trace-baseline` on `prefix-cache-evolve`,
for example `--trace-baseline lru --trace-baseline vllm_apc`. The default runs
all deployable baselines. Size `evaluator.timeout` and the evaluator memory
limit for the trace; these settings remain recorded in its evaluation context.

### Trace Panels

For Qwen-Bailian and AgentX imports, pinned downloads, and reserving AgentX as
an independent hidden validation source, see the
[serving dataset guide](../../../docs/serving_datasets.md). The commands are
`datasets qwen`, `datasets agentx`, and `datasets attach-holdout`.
`trace-panel --capacity-tokens` sets trace-specific capacities in token units.

Create a new bundle with train, validation, and hidden traces plus an evolution
configuration:

```bash
.venv/bin/prefix-cache-tools datasets trace-panel \
  --trace artifacts/traces/wildchat.jsonl \
  --family wildchat \
  --output-dir artifacts/traces/wildchat-panel
.venv/bin/prefix-cache-evolve \
  --config artifacts/traces/wildchat-panel/evolution.yaml --baseline-report
```

The default 60%/20%/20% partition keeps tenants and their complete sessions in
one split. `--group-by session` groups by session instead. Validation is visible
during search; hidden is reserved for final evaluation. Synthetic probes are
retained; `--keep-synthetic` also retains synthetic selection and hidden families.
File hashes, request counts, block geometry, and actual partitions are recorded.
Trace streams are evaluated once per capacity, independently of synthetic seeds.

Size cache capacity and evaluator limits in the generated YAML before a larger
run. `--quick` leaves traces complete. See
[Trace Panels For Evolution](../../../docs/reproducibility.md#trace-panels-for-evolution)
for preparation, model-powered search, and saved-run replay.

## Standalone Report Scripts

Two report-specific scripts remain outside the consolidated CLI:

```bash
# Regenerate the retained-search trajectory TikZ figure.
.venv/bin/python scripts/plot_prefix_kv_eval_trajectory.py

# Sweep the incumbent and all registered baselines across cache geometries.
.venv/bin/python scripts/sweep_prefix_kv_baselines.py
```

Default outputs:

- `docs/figures/incumbent_eval_trajectory.tex`
- `docs/results/baseline_geometry_sweep.json`

The trajectory script requires the retained Levi snapshots named in its source.
The geometry sweep spans intentionally different evaluation contexts by block
size and records one score identity per geometry.

## Workload generalisation

Use only development metadata with the native trace block size. Profile the
first 128 requests with the following command.

```sh
uv run prefix-cache-tools experiments generalisation \
  --trace artifacts/traces/wildchat_2k.jsonl --block-size 16 \
  --profile-only --draws 6 --output artifacts/generalisation-profile.json
```

The profiler uses simulator prefix hashes, including tenant identity. Reuse
means a prefix has appeared before, even if it was evicted or rejected.
Depth counts blocks, deep reuse starts at block nine, and distance one
means adjacent requests. The distinct block ratio counts unique prefixes
over the whole sample divided by cache slots. Mean children includes a
virtual root. Output length relative to capacity estimates decode demand.
Second-half novelty measures the fraction of distinct second-half prefixes
absent from the first half. Undefined statistics appear as null.

Coverage compares each feature separately with its observed minimum and
maximum across synthetic streams. A value inside the range provides no
guarantee that the joint distribution matches. The catalog uses one common
seed and request count across all registered families. Only the three
transfer families enter the original training set.

### Cross-capacity and temporal replay

```sh
for seed in 11 23
do
  uv run prefix-cache-tools experiments generalisation \
    --trace artifacts/traces/wildchat_2k.jsonl --block-size 16 \
    --requests 128 --windows 2 --train-capacity 512 \
    --capacity 256 --capacity 512 --capacity 1024 \
    --workload-seed 1037 --draws 6 --budget 8 --seed "$seed" --replay-seed 2003 \
    --output "artifacts/generalisation-final-$seed.json"
done
```

Each run selects coefficients on synthetic data using robust savings against
LRU. The original search uses three families. Fixed and randomized searches
add the same number of conversational streams to those families. Each stream
has equal weight. Fixed draws vary the traffic seed under one parameter set.
Randomized draws also vary active sessions, tenants, turn limits, initial
lengths, growth, continuation, branching and arrival gaps. See
`evaluators/workloads/conversations.py` for the parameters. The extensions
evaluate more requests per candidate than the original search.

The first trace window is reserved for profiling. Each later window takes
the next contiguous group of records and drops requests from sessions seen
in any previous group. Unknown sessions, empty retained windows and incomplete
input fail the replay. Every policy and capacity starts cold. The optional
`--replay-seed` also evaluates the frozen policies on new draws of the three
original families at the training capacity.

For each winner, the adaptive variant waives depth costs within the deepest
recently repeated prefix or on a returning tenant/session pair. The history
uses the last 16 requests and observes hits and misses. The additional
`original_consecutive` variant permits that adjustment only when most adjacent
requests in the session window share a known tenant/session pair. All other
coefficients remain frozen. No future reuse information enters these signals.

## Transfer and stress tests

```sh
uv run prefix-cache-tools experiments transfer \
  --trace wildchat artifacts/traces/wildchat_2k.jsonl 16 \
  --requests 128 --output artifacts/transfer-128.json
```

Omit `--trace` for a synthetic run. Repeat it with a distinct name, metadata
JSONL path and native block size for each independent development trace.
The command checks duplicate files and known session overlap in the sampled
requests. Unknown sessions and shared upstream data still require a provenance
check. Identical sampled prompt streams are rejected even when the files
differ. The synthetic panels use agentic tool workflows, rolling template
versions and reasoning bursts. The stochastic serving mix is excluded
because it repeats prompts from the agentic generator.
Every domain participates in training in other folds, so keep sealed
test data out of this command.

Each fold excludes one domain, fixes the cache budget at 512 tokens and
averages training scores across the remaining domains. The default search
evaluates eight coefficient sets per fold for each of seeds 11 and 23.
The first candidate uses the compact defaults. When the budget allows,
the second sets both depth penalties to zero. Both count toward the budget.
Use `--budget` and repeatable `--seed` to change those defaults. Search alternates
between behavior cells grouped by admission and churn and a Pareto frontier
for token hit rate, worst-quarter hit rate, churn and tenant fairness. Measured
regret guides mutations. The highest training score freezes the winner before
comparison with LRU, TinyLFU-LRU and the production incumbent. These diagnostic
scores omit source complexity charges.

### Comparing simpler objectives

Run the same leave-one-domain-out search for each objective. Each run uses
the same starting parameters, workload panels, eight evaluations per fold
and search seeds 11 and 23. Later candidates can differ as selection changes.

```sh
for objective in current token-hit savings robust-savings
do
  uv run prefix-cache-tools experiments transfer --fitness "$objective" \
    --trace wildchat artifacts/traces/wildchat_2k.jsonl 16 \
    --requests 128 --output "artifacts/simple-$objective-128.json"
done
```

| Objective | Training fitness |
| --- | --- |
| `current` | Mean composite score (default) |
| `token-hit` | Mean token hit rate |
| `savings` | Mean reduction in missed prompt tokens relative to LRU |
| `robust-savings` | Equal blend of mean savings and lower-tail savings |

Each domain gets equal weight. Savings are `(LRU misses - candidate misses) /
max(1, LRU misses)` using total missed tokens across the domain's trials. The
one-token floor gives a tie zero credit when LRU has no misses. Negative
savings indicate extra recomputation. This proxy ignores actual model costs.
Robust savings uses `--tail-fraction` (default 0.2), with no extra penalty.
The other tail and regression weights apply only to `cvar`.

Compare held-out `scores.selected` on common metrics across reports. The
training fitness values use different units. All objectives retain the same
regret-guided mutation and Pareto criteria.

### Lower-tail fitness and regression penalties

Use `--fitness cvar` to rank candidates by token-hit improvement over the best
of LRU, TinyLFU-LRU and the production incumbent in each training domain.
The default `--fitness current` retains mean composite scoring. Both modes
use the same held-out metrics. In CVaR mode, each domain contributes one
equally weighted delta (candidate hit rate minus baseline hit rate).

```text
fitness = (1 - tail_weight) * mean(delta)
        + tail_weight * lower_cvar(delta, tail_fraction)
        - regression_weight * mean(max(0, -delta))
```

Defaults are `--tail-fraction 0.2 --tail-weight 0.4 --regression-weight 1`.
The lower tail averages the worst 20% of domains, counting fractional mass
at the boundary. With five or fewer training domains this is the minimum.
The penalty charges every shortfall below the reference and uses zero for
domains that match or beat it. It measures cross-domain downside, not a
peak-to-trough decline over time. Set `--regression-weight 0` to isolate CVaR.
The report records each candidate's `selection` breakdown separately from
its composite score. Selection fitness determines behavior-cell elites,
Pareto tie breaks and the final winner. Pareto objectives stay unchanged.

Each training candidate records eight `eviction_estimates` in its history.
At each eviction the observer reranks the same legal victims after multiplying
one weight (age, frequency, descendants or priority) by 0.5 or 1.5. It subtracts
the alternative victim's future token value from the actual victim's value,
including losses when a change spoils a good decision. The search normalizes
the sum by prompt tokens in each domain and averages the resulting rates.
Only the observer receives future values.

Outside random exploration, a positive estimate can trigger a change to the
weight with the greatest estimated gain. When eviction regret exceeds combined
admission and rejection regret, the search takes this change. Otherwise it
tries the change with probability equal to eviction's share of total regret.
These estimates hold later cache states fixed. Use the child's fully replayed
metrics to check whether the change helped across the entire workload.

The report retains parameters, parentage, domain metrics and panel identities.
For each winner, `--stress-cases` controls how many mixtures of recurring
branches and scans to try. Inspect `fresh_replay` for the LRU hit-rate advantage
on a new draw of the worst mixture. Positive values favor LRU.

## Local MLX-LM serving check

On Apple Silicon with Metal, run the optional benchmark in isolation. The
version pin matters because the adapter uses MLX-LM cache internals.

```sh
uv run --isolated --frozen --with mlx-lm==0.32.2 python scripts/benchmark_mlx.py \
  --winner artifacts/transfer-128.json wildchat 11 --output artifacts/mlx-transfer.json
```

Omit `--winner` to compare only native caching and the incumbent. The default
fixture uses a seeded, randomly initialized two-layer Llama. Pass `--model`
with a local MLX model directory for trained weights. The script sends synthetic
numeric prompts sequentially through the MLX-LM response generator and checks
exact generated token agreement. Each cache entry represents a whole sequence.
The measurements cover prompt reuse, time to first token, latency, throughput,
memory and policy overhead. This smoke test cannot establish performance under
concurrent load or equivalence to the simulator's block-level decisions.

## Result Discipline

- Treat future-aware oracle and constrained-next-use policies as reporting-only.
- Keep probe and hidden panels outside normal search selection.
- Treat `--quick`, reduced request counts, narrowed workloads, and reduced seed
  sets as diagnostics unless the experiment explicitly declares that scope.
- Do not promote from a scalar score alone. Inspect complexity, tripwires,
  aggregate probe, hidden performance, and the exact candidate source.
- Record supported conclusions in `docs/technical_report.tex` and chronology,
  failed runs, and detailed lessons in `docs/research_log.tex`.
