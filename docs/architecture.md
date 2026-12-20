# Architecture and refactoring audit

The reusable pattern is a simulator, an evolver, and a verifier. The simulator
models what happens, the evolver proposes programs, and the verifier decides
whether a program is valid and how its behavior scores. Workload preparation,
isolation, and evidence storage support those three responsibilities.

## The loop and its trust boundary

```mermaid
flowchart LR
    E[Evolver] -->|candidate source| V[Verifier: validity and evaluation]
    V -->|policy and fixed workload| S[Simulator]
    S -->|observations and trial metrics| V
    V -->|visible score and permitted feedback| E
    E -->|selected source| A[Final verification]
    H[Reserved holdouts] --> A
    A -->|versioned evidence and promotion decision| R[Run artifacts]
```

Search and final verification can share evaluation machinery while using
different data access and feedback rules. A hidden score must not become another
search objective. During search, the candidate cannot change the workload,
simulator semantics, scoring rules, or verifier identity. Changes to those
components define a new experiment and require their own versioning and review.

Here, “verifier” means several existing components together: static candidate
validation, isolated execution, trial evaluation, scoring, score identity, and
promotion checks. `evaluators/verifier.py` alone owns only score identity and
comparability. Simulation results establish behavior under the modeled
conditions; promotion gates do not prove performance in a real serving stack.

## Audit findings and changes

| Finding | Refactoring decision |
| --- | --- |
| A 2,122-line evaluator module owned simulation, evaluation, and policy construction. | Give each responsibility an owning module; retain the original module as a compatibility facade. |
| Core panel preparation imported trace replay from the application package. | Move metadata replay into `evaluators/trace_replay.py`; retain the old import path as a facade. |
| Package initialization eagerly loaded application primitives for every core import. | Resolve historical top-level primitive exports lazily; keep their implementations and public names unchanged. |
| The runner combined CLI composition with run archival and post-search reports. | Extract `RunArtifactWriter`, with explicit panel, baseline evaluation, and incumbent dependencies. Keep the existing public save function as a composition wrapper. |
| Rediscovery analysis imported a private runner helper. | Compose `CandidatePanelBuilder` directly in the analysis tool. |
| Artifact tests relied on runner globals and lived in the evaluator test module. | Move them to `test_run_artifacts.py` and supply service dependencies directly. Keep integration coverage for CLI wiring and trace quarantine. |

## Ownership and dependencies

| Owner | Responsibility |
| --- | --- |
| `evaluators/contracts.py` | Candidate-visible policy capabilities and observation types. |
| `evaluators/simulator.py`, `cache.py` | The simulator orders policy callbacks and capacity decisions. The prefix tree maintains residency, ancestry, and pins. |
| `evaluators/decode.py` | Schedule decode growth and release through completion using allocation callbacks supplied by the simulator. |
| `evaluators/admission.py`, `trial_metrics.py` | Track admission utility and regret, accumulate observations, and finalize trial metrics. |
| `evaluators/panels.py`, `workloads/`, `trace_replay.py` | Prepare panels and trace geometry. The workload registry dispatches seeded requests to family-specific generators. |
| `evaluators/identity.py`, `fingerprints.py` | Build panel metadata and compute stream, panel, and evaluation context hashes for evaluation and manifests. |
| `evaluators/evaluation.py`, `scoring.py` | Trial orchestration, aggregation, and scoring. Evaluation consumes a small `Simulation` protocol. |
| `evaluators/policy_factory.py` | Factory signature adaptation and composition of fixed admission with candidate eviction. |
| `problems/prefix_kv_cache/candidate_validation.py`, `candidate_panels.py`, `sandbox.py` | Cache candidate source checks, isolated evaluation, and explicit panel selection. |
| `workflow/` | Evolution workflow and Levi adaptation, with replaceable runner and reporter capabilities. |
| `problems/prefix_kv_cache/run_artifacts.py` | Input snapshots, archived alternatives, comparison reports, and specialist adjudication evidence. |
| `problems/prefix_kv_cache/experiments/` | Run baseline, holdout, replay, manifest, sensitivity, and robustness reports with resolved configurations. |
| `problems/prefix_kv_cache/surrogate_gates.py`, `promotion.py`, `experiment_reports.py` | Evaluate divergence and promotion criteria, then render evidence. |
| `tools/paired_statistics.py`, `regret_effects.py`, `rediscovery_inputs.py` | Compute paired statistics and causal effects, and resolve archived inputs. Report modules render the resulting data. |
| `problems/prefix_kv_cache/runner.py` | Command handling and construction of the services above. |

Core evaluation can be imported without the application, command tools, or
evolution engine. Application code depends on core contracts and measurements.
The CLI composes services; services do not import the CLI to find dependencies.
Compatibility facades preserve historical policy imports, while new internal
callers import from the owning modules.

## Applying SOLID

- **Single responsibility:** simulator mechanics, evaluation, and artifact
  persistence have separate owners and reasons to change.
- **Open/closed:** alternative simulation implementations and evaluation
  callbacks can be supplied through existing constructors. Supporting them does
  not require editing the consumer's orchestration logic.
- **Liskov substitution:** substitutes must honor the same input semantics,
  invalid-candidate behavior, and result contract. A matching method signature
  alone is insufficient; factory adaptation still preserves exceptions raised
  inside a candidate instead of interpreting them as signature mismatches.
- **Interface segregation:** evaluation needs `Simulation.run`, not simulator
  internals. Existing policy, baseline capability, runner, and reporter
  protocols remain small; there is no universal base class.
- **Dependency inversion:** expensive evaluation operations are explicit
  dependencies of panel and artifact services. Reporting no longer retrieves
  them indirectly from runner globals.

The simulator owns event order. At each arrival it advances pending decodes,
releases expired pins, and processes the prompt. After the final arrival it
drains pending decodes before settling resident admissions and finalizing
metrics. This keeps decode-only steps out of request-weighted statistics.

When adding a synthetic family, use the supplied random generator and register
the builder in `evaluators/workloads/registry.py`. Manifest generator metadata
records the registry source hash and a package hash covering the Python files
in the workload directory. Stream fingerprints identify the generated data.

## What can be generalized

The existing `EvolutionWorkflow`, runner/reporter protocols, source-aware Levi
adapter, and isolated candidate execution offer reusable pieces. A future
problem adapter would supply its candidate contract, workload preparation,
execution environment, objective, feedback policy, baselines, and final gates.
Cache block types, hit-rate formulas, replay formats, and specialist composition
remain part of this problem.

The current `Simulation` protocol is deliberately cache-specific. A scheduler
simulator would produce scheduler observations, not `TrialMetrics` with cache
hit rates. A broader framework should keep those types at the domain boundary
and share an evaluation envelope containing validity, objective values,
permitted feedback, provenance, and artifact references. Real execution or
replay could fulfill the same experiment role as simulation.

The next useful generalization test is one small second domain, such as a queue
scheduler, using the same propose/evaluate/archive workflow. Require it to run
without importing cache contracts. Extract the shared API from that evidence;
do not assume that the current configuration or scalar fitness interface
already supports every domain. This refactor establishes boundaries but does
not add a second domain, generic plugin registry, or new search backend.

## Preservation and verification

The differential tests replay small generated workloads against
`tests/reference_cache.py`. The model scans complete token paths to identify
leaves and schedules each decode block at its first generated token. It covers
LRU and no-cache policies under both capacity modes.

Run the simulator benchmarks from the repository root.

```bash
uv run python scripts/benchmark_simulator.py --output /tmp/before.json
uv run python scripts/benchmark_simulator.py --reference /tmp/before.json
```

Capture the first report before a change and run the comparison on the same
machine after the change. Pull requests compare the base and proposed revisions
on one runner. The initial gate allows a 35% increase in median replay time or
peak Python allocations per case to accommodate runner variability. It rejects
comparisons across different request streams.

The benchmark prepares requests before timing, warms each case once, and
times seven fresh LRU simulations. A separate traced run measures Python
allocations. Add `--trace PATH --block-size 16` for a metadata trace with
16-token blocks. Set `--requests` to limit the replay and `--profile PATH`
to save a separate shared-capacity profile for the trace or synthetic serving
mix. Inspect the profile with `python -m pstats PATH`.

This refactor preserves policy sources, incumbent bundles, scoring formulas,
verifier versions, replay semantics, and artifact schemas. Policy code is
experimental input, so changing its formatting would change complexity and
provenance even when behavior appears identical.

Validation includes full functional and property tests, coverage gates, type
checking, linting, and formatting. A separate before/after comparison checks
complete results and workload manifests for LRU, TinyLFU-LRU, and the production
incumbent on both synthetic and mixed trace panels. The pinned discovery
manifest and immutable policy hashes provide additional reproducibility checks.

Completed checks for this refactor (2026-09-10):

- 581 tests passed on Python 3.11; total coverage was 86.82%, and the candidate
  isolation/validation coverage gate passed at 85%.
- `ruff format .`, `ruff check .`, and `mypy` passed (103 source files typed).
- All six before/after evaluations matched exactly, including trial metrics,
  scores, and workload manifests. The discovery manifest matched its reference.
- All 35 tracked policy, seed, and incumbent bundle files matched `HEAD`
  byte-for-byte; all four registered incumbents validated.
- Source and wheel builds, isolated wheel resource and CLI checks, and candidate
  evaluation in the local sandbox image passed. The container smoke test used
  no network, a read-only filesystem, and the unchanged production policy.
