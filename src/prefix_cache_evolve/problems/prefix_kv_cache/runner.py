"""Run prefix KV-cache baseline reports or Levi evolution."""

from __future__ import annotations

import json
import os
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from prefix_cache_evolve.evaluators.baseline_suite import BASELINE_SUITE_EVALUATOR
from prefix_cache_evolve.evaluators.baseline_suite import select_baselines as _selected_baselines
from prefix_cache_evolve.evaluators.baselines import BASELINES, REPORTING_BASELINES
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.results import EvaluationResult
from prefix_cache_evolve.problems.prefix_kv_cache.cli_options import (
    parse_positive_int_csv,
    parse_unique_positive_int_csv,
)
from prefix_cache_evolve.problems.prefix_kv_cache.experiment_reports import (
    evaluation_result_summary as _evaluation_result_summary,
)
from prefix_cache_evolve.workflow.config import (
    ConfigLoader,
    ConfigProvider,
    LeviRunConfig,
    MinimalConfigProvider,
    YamlConfigProvider,
)
from prefix_cache_evolve.workflow.power import prevent_idle_sleep
from prefix_cache_evolve.workflow.program import ProgramSource
from prefix_cache_evolve.workflow.reporting import EvolutionReporter

from . import reporting as baseline_reporting
from .candidate_panels import (
    SELECTION_PANEL,
    CandidatePanelBuilder,
    CandidatePolicyValidationError,
)
from .candidate_panels import (
    evaluate_candidate_program as _evaluate_candidate_program,
)
from .configuration import (
    DEFAULT_CONFIG_PATH,
    load_evaluator_config,
    prefix_kv_config_environment,
)
from .experiments import baselines as baseline_experiments
from .experiments import holdout, replay, sensitivity
from .experiments.baselines import (
    _baseline_comparison_output_path as _baseline_comparison_output_path,
)
from .experiments.inputs import _resolve_candidate_program
from .experiments.replay import calibrate_trace_report as calibrate_trace_report
from .experiments.sensitivity import (
    _score_weight_sensitivity_rows as _score_weight_sensitivity_rows,
)
from .incumbents.registry import current_incumbent
from .reproducibility import (
    build_workload_manifest,
)
from .run_artifacts import RunArtifactWriter
from .run_artifacts import _artifact_manifest_splits as _artifact_manifest_splits
from .run_artifacts import _persist_behavior_size_frontier as _persist_behavior_size_frontier
from .sandbox import docker_evaluation_scope

if TYPE_CHECKING:
    from prefix_cache_evolve.workflow.execution import LeviRunner, LeviRunResult
    from prefix_cache_evolve.workflow.workflow import EvolutionWorkflow

_DEFAULT_SEED_PATH = current_incumbent("production").source_path
_EVICTION_SPECIALIST_SEED_PATH = Path(__file__).parent / "seeds" / "eviction_specialist.py"
DEFAULT_SEED_SOURCE = ProgramSource(_DEFAULT_SEED_PATH.read_text(encoding="utf-8"))
_EVALUATOR_PATH = Path(__file__).parent / "evaluator.py"
_DEFAULT_CONFIG_FILE = str(DEFAULT_CONFIG_PATH)
_CONFIG_LOADER = ConfigLoader()
_DEFAULT_CAPACITY_SWEEP_BLOCKS = (24, 48)
_DEFAULT_BLOCK_SIZE_SWEEP_TOKENS = (8, 16, 32)
_QUICK_REPORT_WARNING = baseline_reporting.QUICK_REPORT_WARNING
_capacity_blocks_for_token_tiers = sensitivity._capacity_blocks_for_token_tiers
_evaluate_replay_candidate_program = replay._evaluate_replay_candidate_program
_baseline_group = baseline_reporting.baseline_group
write_baseline_comparison_report = baseline_reporting.write_baseline_comparison_report


def _build_runner() -> LeviRunner:
    import levi

    from prefix_cache_evolve.workflow.execution import LeviRunner

    return LeviRunner(
        levi.evolve_code,
        _EVALUATOR_PATH,
        problem_description=(
            "Search for simple prefix KV-cache admission and eviction scoring "
            "heuristics that generalize across shifted LLM-serving workloads. "
            "PrefixBlockInfo is a frozen per-callback value object; use "
            "block.prefix_hash or block.block_id as the stable key, never "
            "id(block) or guessed fallback attributes. Documented block fields "
            "are block_id, prefix_hash, parent_hash, depth, start_token, "
            "end_token, token_count, tenant_id, created_at, last_accessed_at, "
            "hit_count, descendant_count, active_ref_count, "
            "estimated_recompute_cost, prev_last_accessed_at, last_access_gap, "
            "access_gap_mean, access_gap_var, subtree_hit_rate, "
            "subtree_active_ref_count, estimated_future_reuse, and "
            "estimated_next_reuse_distance. Future-reuse fields are None for "
            "deployable candidates. The only lifecycle callbacks that fire are "
            "on_request_start, on_cache_hit, and on_cache_miss. Do not add "
            "on_request_end, on_block_admitted, on_block_evicted, or state that "
            "depends on unsupported callbacks. session_id is request-only "
            "metadata; PrefixBlockInfo has tenant_id but no session_id. "
            "RequestInfo request_id is opaque, request_type is normalized to "
            "'request', and prompt_tokens is empty. The candidate factory receives "
            "a fixed policy seed independent of workload generation. RequestInfo "
            "also exposes online recent_admission_pressure and recent_miss_rate. "
            "MultiTimescaleDecay, decay_vector, and "
            "threshold_excess are optional canonical primitives for bounded "
            "multi-timescale state and compact threshold gates. "
            "MultiTimescaleDecay.observe_vector applies distinct updates to "
            "different decay channels. Preserve or simplify canonical primitive "
            "state before replacing it with bespoke per-key decay dictionaries; "
            "canonical calls receive the bounded form-aware complexity subsidy. "
            "Explore recurrence-aware and regime-conditional control flow without "
            "hard-coding workload-family names or using scrubbed request fields. The "
            "verifier rewards request-tail and worst-quarter service, and "
            "penalizes token-weighted wasted admissions and avoidable evictions. "
            "A small concave admission-utility reward measures saved tokens per "
            "admitted cache slot, so full and partial blocks are not treated "
            "identically. "
            "Priority is useful QoS metadata but does not imply future reuse."
        ),
        function_signature=(
            "def build_candidate(capacity_blocks: int, block_size_tokens: int, "
            "seed: int | None = None):"
        ),
    )


def _build_workflow(
    provider: ConfigProvider,
    *,
    program_source: ProgramSource = DEFAULT_SEED_SOURCE,
) -> EvolutionWorkflow[LeviRunResult]:
    from prefix_cache_evolve.workflow.workflow import EvolutionWorkflow

    return EvolutionWorkflow(
        program_source=program_source,
        config_provider=provider,
        runner=_build_runner(),
        reporter=EvolutionReporter(),
    )


def _load_seed_program_source(path: Path) -> ProgramSource:
    """Load an evolution seed from a candidate file or saved run directory."""
    candidate_path = _resolve_candidate_program(path)
    return ProgramSource(candidate_path.read_text(encoding="utf-8"))


def _resolve_search_seed(config_file: str, override: Path | None = None) -> Path:
    """Resolve CLI, YAML-relative, then policy-surface default seed precedence."""
    if override is not None:
        return override
    workflow = _CONFIG_LOADER.load(Path(config_file))
    configured = workflow.raw.get("search", {}).get("seed_program")
    if configured == "builtin:minimal_lru":
        return Path(__file__).parent / "seeds" / "minimal_lru.py"
    if configured:
        return (Path(config_file).parent / configured).resolve()
    evaluator = load_evaluator_config(Path(config_file))
    return (
        _EVICTION_SPECIALIST_SEED_PATH
        if evaluator.candidate_policy_surface == "eviction_only"
        else _DEFAULT_SEED_PATH
    )


def _resolve_iterations(config: LeviRunConfig, override: int | None) -> int:
    """Keep the runner's historical default for presets without an evaluation budget."""
    if override is not None:
        return override
    return config.max_iterations if "max_iterations" in config.raw else 25


@prevent_idle_sleep()
def demo_run_evolution(
    iterations: int | None = None,
    config_file: str = _DEFAULT_CONFIG_FILE,
    *,
    quick: bool = False,
    seed_program: Path | None = None,
    artifact_output: Path | None = Path("artifacts/prefix_kv_cache_runs"),
    model: str | None = None,
    primary_model: str | None = None,
    secondary_model: str | None = None,
    search_seed: int | None = None,
    api_base: str | None = None,
    api_key_env: str | None = None,
    baseline_names: tuple[str, ...] = (),
) -> LeviRunResult:
    """Run one Levi evolution session and optionally persist its artifacts."""
    evaluator_config = load_evaluator_config(Path(config_file))
    if not evaluator_config.workload_configs(("train", "validation")) and not any(
        trace.split in {"train", "validation"} for trace in evaluator_config.trace_workloads
    ):
        raise ValueError(
            "evolution requires a nonempty train or validation panel; prepare traces first"
        )
    _selected_baselines(REPORTING_BASELINES, baseline_names)
    if quick:
        evaluator_config = evaluator_config.with_updates(
            request_count=36, seeds=(3,), family_request_multipliers={}
        )
    if evaluator_config.trace_workloads:
        # Reject missing or changed search inputs before contacting a model.
        build_workload_manifest(
            evaluator_config, splits=_artifact_manifest_splits(evaluator_config)
        )
    base_workflow_config = _CONFIG_LOADER.load(Path(config_file))
    iterations = _resolve_iterations(base_workflow_config, iterations)
    effective_seed_program = _resolve_search_seed(config_file, seed_program)
    if (
        quick
        and not evaluator_config.sandbox_image
        and base_workflow_config.raw.get("search", {}).get("mode") != "discovery"
    ):
        quick_model = (
            model
            or primary_model
            or secondary_model
            or base_workflow_config.mutation_model
            or base_workflow_config.paradigm_model
        )
        provider: ConfigProvider = MinimalConfigProvider(
            model=quick_model,
            search_seed=(
                search_seed if search_seed is not None else base_workflow_config.search_seed
            ),
            api_base=api_base or base_workflow_config.api_base,
            api_key_env=api_key_env or base_workflow_config.api_key_env,
        )
    else:
        provider = YamlConfigProvider(
            Path(config_file),
            _CONFIG_LOADER,
            model=model,
            primary_model=primary_model,
            secondary_model=secondary_model,
            search_seed=search_seed,
            api_base=api_base,
            api_key_env=api_key_env,
        )
    program_source = _load_seed_program_source(effective_seed_program)
    workflow = _build_workflow(provider, program_source=program_source)
    with (
        prefix_kv_config_environment(Path(config_file), quick=quick),
        docker_evaluation_scope(evaluator_config.sandbox_image),
    ):
        result = workflow.execute(iterations)
    if artifact_output is not None:
        artifact_dir = save_run_artifacts(
            result,
            artifact_output,
            iterations=iterations,
            config_label=provider.describe(),
            seed_label=str(effective_seed_program),
            seed_source=program_source.text(),
            report_config=evaluator_config,
            report_config_file=config_file,
            config_snapshot=Path(config_file) if not quick else None,
            baseline_names=baseline_names,
        )
        print(f"saved_run_artifacts={artifact_dir}")
        for name in (
            "baseline_comparison.md",
            "winner_verification_error.json",
            "baseline_comparison_error.json",
        ):
            report = artifact_dir / name
            if report.is_file():
                print(f"{report.stem}={report}")
    return result


def compare_baselines(
    *,
    quick: bool = False,
    capacity_blocks: int | None = None,
    capacity_sweep_blocks: tuple[int, ...] = (),
    block_size_tokens: int | None = None,
    candidate_program: Path | None = None,
    config_file: str = _DEFAULT_CONFIG_FILE,
    baseline_names: tuple[str, ...] = (),
) -> None:
    """Evaluate and print the candidate and registered baselines."""
    config = _config_from_args(
        quick=quick,
        capacity_blocks=capacity_blocks,
        capacity_sweep_blocks=capacity_sweep_blocks,
        block_size_tokens=block_size_tokens,
        config_file=config_file,
    )
    baseline_experiments.compare_baselines(
        config=config,
        quick=quick,
        capacity_sweep_blocks=capacity_sweep_blocks,
        candidate_program=candidate_program,
        config_file=config_file,
        baseline_names=baseline_names,
        panels=_candidate_panel_builder(),
        evaluate_baselines=_evaluate_baselines,
    )


def write_baseline_plots(
    output_dir: Path,
    *,
    quick: bool = False,
    capacity_blocks: int | None = None,
    capacity_sweep_blocks: tuple[int, ...] = (),
    block_size_tokens: int | None = None,
    config_file: str = _DEFAULT_CONFIG_FILE,
) -> tuple[Path, ...]:
    """Write lightweight SVG plots for baseline comparison and debugging."""
    config = _config_from_args(
        quick=quick,
        capacity_blocks=capacity_blocks,
        capacity_sweep_blocks=capacity_sweep_blocks,
        block_size_tokens=block_size_tokens,
        config_file=config_file,
    )
    return baseline_experiments.write_baseline_plots(
        config=config, output_dir=output_dir, evaluate_baselines=_evaluate_baselines
    )


def save_run_artifacts(
    result: object,
    output_root: Path,
    *,
    iterations: int,
    config_label: str,
    seed_label: str | None = None,
    seed_source: str | None = None,
    report_config: EvaluatorConfig | None = None,
    report_config_file: str = _DEFAULT_CONFIG_FILE,
    config_snapshot: Path | None = None,
    timestamp: datetime | None = None,
    baseline_names: tuple[str, ...] = (),
) -> Path:
    """Persist one run using the runner's configured evaluation services."""
    return _artifact_writer().save(
        result,
        output_root,
        iterations=iterations,
        config_label=config_label,
        seed_label=seed_label,
        seed_source=seed_source,
        report_config=report_config or _artifact_report_config(),
        report_config_file=report_config_file,
        config_snapshot=config_snapshot,
        timestamp=timestamp,
        baseline_names=baseline_names,
    )


def _artifact_writer() -> RunArtifactWriter:
    """Compose artifact persistence with policy and baseline evaluation."""
    return RunArtifactWriter(
        panels=_candidate_panel_builder(),
        evaluate_baselines=partial(_evaluate_baselines, include_reporting=True),
        incumbent_path=_DEFAULT_SEED_PATH,
    )


def hidden_report(
    *,
    quick: bool = False,
    capacity_blocks: int | None = None,
    capacity_sweep_blocks: tuple[int, ...] = (),
    block_size_tokens: int | None = None,
    candidate_program: Path | None = None,
    config_file: str = _DEFAULT_CONFIG_FILE,
    baseline_names: tuple[str, ...] = (),
) -> None:
    """Evaluate a candidate and baselines on the hidden split."""
    config = _config_from_args(
        quick=quick,
        capacity_blocks=capacity_blocks,
        capacity_sweep_blocks=capacity_sweep_blocks,
        block_size_tokens=block_size_tokens,
        config_file=config_file,
    )
    holdout.hidden_report(
        config=config,
        candidate_program=candidate_program,
        baseline_names=baseline_names,
        panels=_candidate_panel_builder(),
        evaluate_baselines=_evaluate_baselines,
    )


def probe_report(
    *,
    output_path: Path,
    quick: bool = False,
    capacity_blocks: int | None = None,
    capacity_sweep_blocks: tuple[int, ...] = (),
    block_size_tokens: int | None = None,
    candidate_program: Path | None = None,
    config_file: str = _DEFAULT_CONFIG_FILE,
    baseline_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Evaluate and report the quarantined structure-generalization probe."""
    config = _config_from_args(
        quick=quick,
        capacity_blocks=capacity_blocks,
        capacity_sweep_blocks=capacity_sweep_blocks,
        block_size_tokens=block_size_tokens,
        config_file=config_file,
    )
    return holdout.probe_report(
        config=config,
        output_path=output_path,
        candidate_program=candidate_program,
        baseline_names=baseline_names,
        panels=_candidate_panel_builder(),
        evaluate_baselines=_evaluate_baselines,
    )


def replay_trace_report(
    trace_path: Path,
    *,
    output_path: Path,
    candidate_program: Path | None,
    arrival_bucket_ms: int,
    request_limit: int | None,
    config_file: str,
    capacity_blocks: int | None = None,
    capacity_sweep_blocks: tuple[int, ...] = (),
    block_size_tokens: int | None = None,
    baseline_names: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Replay an anonymized metadata trace through deployable policies."""
    selected_names = tuple(dict.fromkeys(baseline_names or tuple(BASELINES)))
    unknown = sorted(set(selected_names) - BASELINES.keys())
    if unknown:
        raise ValueError("unknown deployable trace baselines: " + ", ".join(unknown))
    config = _config_from_args(
        quick=False,
        capacity_blocks=capacity_blocks,
        capacity_sweep_blocks=capacity_sweep_blocks,
        block_size_tokens=block_size_tokens,
        config_file=config_file,
    )
    return replay.replay_trace_report(
        config=config,
        trace_path=trace_path,
        output_path=output_path,
        candidate_program=candidate_program,
        arrival_bucket_ms=arrival_bucket_ms,
        request_limit=request_limit,
        selected_names=selected_names,
        suite=BASELINE_SUITE_EVALUATOR,
    )


def write_workload_manifest_report(
    output_path: Path,
    *,
    reference_path: Path | None = None,
    quick: bool = False,
    capacity_blocks: int | None = None,
    capacity_sweep_blocks: tuple[int, ...] = (),
    block_size_tokens: int | None = None,
    config_file: str = _DEFAULT_CONFIG_FILE,
) -> dict[str, object]:
    """Write workload fingerprints, matching a reference's split set when supplied."""
    config = _config_from_args(
        quick=quick,
        capacity_blocks=capacity_blocks,
        capacity_sweep_blocks=capacity_sweep_blocks,
        block_size_tokens=block_size_tokens,
        config_file=config_file,
    )
    try:
        return replay.write_workload_manifest_report(
            config=config, output_path=output_path, reference_path=reference_path
        )
    except replay.ManifestReferenceError as exc:
        raise click.ClickException(str(exc)) from exc


def write_score_weight_sensitivity_report(
    output_path: Path,
    *,
    candidate_program: Path,
    config_file: str,
    capacity_blocks: int | None = None,
    capacity_sweep_blocks: tuple[int, ...] = (),
    block_size_tokens: int | None = None,
) -> Path:
    """Evaluate rank sensitivity to the verifier's principal penalty weights."""
    config = _config_from_args(
        quick=False,
        capacity_blocks=capacity_blocks,
        capacity_sweep_blocks=capacity_sweep_blocks,
        block_size_tokens=block_size_tokens,
        config_file=config_file,
    )
    return sensitivity.write_score_weight_sensitivity_report(
        config=config,
        output_path=output_path,
        candidate_program=candidate_program,
        panels=_candidate_panel_builder(),
        evaluate_baselines=_evaluate_baselines,
    )


def write_block_size_robustness_report(
    output_path: Path,
    *,
    candidate_program: Path | None = None,
    quick: bool = False,
    config_file: str = _DEFAULT_CONFIG_FILE,
    block_sizes: tuple[int, ...] = _DEFAULT_BLOCK_SIZE_SWEEP_TOKENS,
) -> Path:
    """Compare the incumbent and credibility baselines at fixed token capacities."""
    if not block_sizes:
        raise ValueError("at least one block size is required")
    base = _config_from_args(
        quick=quick,
        capacity_blocks=None,
        block_size_tokens=None,
        config_file=config_file,
    )
    return sensitivity.write_block_size_robustness_report(
        base=base,
        output_path=output_path,
        candidate_program=candidate_program,
        quick=quick,
        block_sizes=block_sizes,
        panels=_candidate_panel_builder(),
        suite=BASELINE_SUITE_EVALUATOR,
    )


@click.command()
@click.option(
    "--iterations",
    type=click.IntRange(min=1),
    help="Override the preset's max_iterations. Defaults to 25 when the preset omits it.",
)
@click.option(
    "--quick",
    is_flag=True,
    help="Use a smoke-only single-seed slice; do not use it for ranking decisions.",
)
@click.option(
    "--workload-preset",
    type=click.Choice(("default", "small")),
    default="default",
    show_default=True,
)
@click.option("--capacity-blocks", type=click.IntRange(min=1))
@click.option(
    "--capacity-sweep-blocks",
    default="",
    help="Comma-separated capacities to evaluate, for example 48,96.",
)
@click.option("--block-size-tokens", type=click.IntRange(min=1))
@click.option("--baseline-report", is_flag=True)
@click.option(
    "--report-baseline",
    "report_baselines",
    type=click.Choice(tuple(REPORTING_BASELINES)),
    multiple=True,
    help="Select baselines for comparison, hidden/probe reports, or saved artifacts; repeatable.",
)
@click.option(
    "--candidate-program",
    type=click.Path(path_type=Path, exists=True, readable=True),
    help="Candidate .py file or run directory to compare in --baseline-report.",
)
@click.option("--hidden-report", is_flag=True)
@click.option(
    "--probe-report",
    is_flag=True,
    help="Evaluate the quarantined recurrence/structure-generalization probe.",
)
@click.option(
    "--probe-output",
    type=click.Path(path_type=Path),
    default=Path("artifacts/prefix_kv_cache_structure_probe.json"),
    show_default=True,
    help="JSON output for --probe-report.",
)
@click.option(
    "--plot-report",
    is_flag=True,
    help="Write SVG baseline plots without launching Levi.",
)
@click.option(
    "--plot-output",
    type=click.Path(path_type=Path),
    default=Path("artifacts/prefix_kv_cache_plots"),
    show_default=True,
    help="Directory for --plot-report SVG files.",
)
@click.option(
    "--artifact-output",
    type=click.Path(path_type=Path),
    default=Path("artifacts/prefix_kv_cache_runs"),
    show_default=True,
    help="Directory for saved evolution run artifacts.",
)
@click.option(
    "--seed-program",
    type=click.Path(path_type=Path, exists=True, readable=True),
    help=(
        "Candidate .py file or saved run directory to use as the evolution seed; "
        "defaults to the current production incumbent."
    ),
)
@click.option(
    "--no-save-artifacts",
    is_flag=True,
    help="Do not save best_program.py and run metadata after evolution.",
)
@click.option(
    "--config",
    type=click.Path(path_type=str, exists=True, dir_okay=False, readable=True),
    default=_DEFAULT_CONFIG_FILE,
    show_default=True,
    help="Path to the Levi YAML config file.",
)
@click.option(
    "--model",
    help=(
        "Use one LiteLLM model for all search calls, for example "
        "anthropic/<model>, gemini/<model>, ollama/<model>, or openai/<model>."
    ),
)
@click.option(
    "--primary-model",
    help="Override the mutation model with a provider-qualified LiteLLM model.",
)
@click.option(
    "--secondary-model",
    help="Override the paradigm-shift model with a provider-qualified LiteLLM model.",
)
@click.option(
    "--search-seed",
    type=click.IntRange(min=0),
    help="Override search.seed for Levi selection and supported model requests.",
)
@click.option(
    "--api-base",
    help="Override the model API base URL, useful for self-hosted OpenAI-compatible APIs.",
)
@click.option(
    "--api-key-env",
    help="Name of the environment variable containing the model API key.",
)
@click.option(
    "--show-config",
    is_flag=True,
    help="Print resolved evaluator, model, and seed settings without calling a model.",
)
@click.option(
    "--calibrate-trace",
    type=click.Path(path_type=Path, exists=True, dir_okay=False, readable=True),
    help="Summarize an anonymized metadata-only JSONL trace.",
)
@click.option(
    "--replay-trace",
    type=click.Path(path_type=Path, exists=True, dir_okay=False, readable=True),
    help="Replay an anonymized metadata-only JSONL trace.",
)
@click.option(
    "--trace-output",
    type=click.Path(path_type=Path),
    default=Path("artifacts/prefix_kv_cache_trace_report.json"),
    show_default=True,
    help="Output JSON for --calibrate-trace or --replay-trace.",
)
@click.option(
    "--trace-arrival-bucket-ms",
    type=click.IntRange(min=1),
    default=100,
    show_default=True,
    help="Convert trace timestamps to simulator arrival steps using this bucket.",
)
@click.option(
    "--trace-request-limit",
    type=click.IntRange(min=1),
    help="Optional prefix request count for trace calibration or replay.",
)
@click.option(
    "--trace-baseline",
    "trace_baselines",
    type=click.Choice(tuple(BASELINES)),
    multiple=True,
    help="Deployable baseline for --replay-trace; repeat to select several. Default: all.",
)
@click.option(
    "--workload-manifest",
    is_flag=True,
    help="Write deterministic workload fingerprints; trace panels default to search splits.",
)
@click.option(
    "--workload-manifest-output",
    type=click.Path(path_type=Path),
    default=Path("artifacts/prefix_kv_cache_workload_manifest.json"),
    show_default=True,
    help="JSON output for --workload-manifest.",
)
@click.option(
    "--workload-manifest-reference",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help=(
        "Verify the reference's split set, score identity, settings, and streams while "
        "ignoring environment metadata."
    ),
)
@click.option(
    "--sensitivity-report",
    is_flag=True,
    help="Rescore fixed full-panel trials under one-at-a-time weight changes.",
)
@click.option(
    "--sensitivity-output",
    type=click.Path(path_type=Path),
    default=Path("artifacts/prefix_kv_cache_weight_sensitivity.md"),
    show_default=True,
    help="Markdown output for --sensitivity-report.",
)
@click.option(
    "--block-size-report",
    is_flag=True,
    help="Compare block sizes over identical traffic and fixed token-capacity tiers.",
)
@click.option(
    "--block-size-sweep",
    default="8,16,32",
    show_default=True,
    help="Comma-separated cache block sizes for --block-size-report.",
)
@click.option(
    "--block-size-output",
    type=click.Path(path_type=Path),
    default=Path("artifacts/prefix_kv_cache_block_size_robustness.md"),
    show_default=True,
    help="Markdown output for --block-size-report.",
)
def main(**kwargs: Any) -> None:
    """Run reports, trace tools, or the Levi evolution workflow."""
    from .runner_commands import RunnerOptions, dispatch

    try:
        dispatch(RunnerOptions.from_mapping(kwargs))
    except CandidatePolicyValidationError as exc:
        raise click.ClickException(str(exc)) from exc


def _show_resolved_config(
    *,
    iterations: int | None,
    config_file: str,
    quick: bool,
    model: str | None,
    primary_model: str | None,
    secondary_model: str | None,
    search_seed: int | None,
    api_base: str | None,
    api_key_env: str | None,
    seed_program: Path | None = None,
) -> None:
    """Print the effective workflow and evaluator configuration."""
    evaluator = load_evaluator_config(Path(config_file))
    if quick:
        evaluator = evaluator.with_updates(
            request_count=36, seeds=(3,), family_request_multipliers={}
        )
    base_workflow = _CONFIG_LOADER.load(Path(config_file))
    iterations = _resolve_iterations(base_workflow, iterations)
    if (
        quick
        and not evaluator.sandbox_image
        and base_workflow.raw.get("search", {}).get("mode") != "discovery"
    ):
        provider: ConfigProvider = MinimalConfigProvider(
            model=(
                model
                or primary_model
                or secondary_model
                or base_workflow.mutation_model
                or base_workflow.paradigm_model
            ),
            search_seed=search_seed if search_seed is not None else base_workflow.search_seed,
            api_base=api_base or base_workflow.api_base,
            api_key_env=api_key_env or base_workflow.api_key_env,
        )
    else:
        provider = YamlConfigProvider(
            Path(config_file),
            _CONFIG_LOADER,
            model=model,
            primary_model=primary_model,
            secondary_model=secondary_model,
            search_seed=search_seed,
            api_base=api_base,
            api_key_env=api_key_env,
        )
    workflow = provider.load(iterations)
    payload = {
        "config": str(Path(config_file)),
        "quick": quick,
        "iterations": iterations,
        "budgets": {
            "evaluations": workflow.max_iterations,
            "dollars": workflow.budget_dollars,
            "seconds": workflow.budget_seconds,
        },
        "models": {
            "model": workflow.model,
            "mutation_model": workflow.mutation_model,
            "paradigm_model": workflow.paradigm_model,
        },
        "search_seed": workflow.search_seed,
        "seed_program": str(_resolve_search_seed(config_file, seed_program)),
        "api_base": workflow.api_base,
        "api_key_env": workflow.api_key_env,
        "api_key_env_set": bool(workflow.api_key_env and os.environ.get(workflow.api_key_env)),
        "search_reproducibility": {
            "python_random_seeded": True,
            "numpy_random_seeded": True,
            "model_request_seeds": True,
            "bit_exact_remote_search_guaranteed": False,
        },
        "pipeline": workflow.pipeline,
        "search_mode": workflow.raw.get("search", {}).get("mode", "refinement"),
        "stopping": workflow.raw.get("search", {}).get("stopping"),
        "punctuated_equilibrium": workflow.punctuated_equilibrium,
        "initialization": workflow.init,
        "evaluator": {
            "search_score_mode": evaluator.search_score_mode,
            "max_candidate_complexity": evaluator.max_candidate_complexity,
            "promotion_max_candidate_complexity": evaluator.promotion_max_candidate_complexity,
            "workload_seeds": list(evaluator.seeds),
            "policy_seed": evaluator.policy_seed,
            "request_count": evaluator.request_count,
            "block_size_tokens": evaluator.block_size_tokens,
            "capacity_blocks": list(evaluator.effective_capacity_blocks()),
            "workload_token_granularity": evaluator.workload_token_granularity,
            "trace_workloads": [
                trace.model_dump(mode="json") for trace in evaluator.trace_workloads
            ],
        },
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


def _config_from_args(
    *,
    quick: bool,
    capacity_blocks: int | None,
    capacity_sweep_blocks: tuple[int, ...] = (),
    block_size_tokens: int | None,
    config_file: str = _DEFAULT_CONFIG_FILE,
) -> EvaluatorConfig:
    base = load_evaluator_config(Path(config_file))
    effective_capacity_sweep = capacity_sweep_blocks
    if not effective_capacity_sweep and capacity_blocks is None:
        effective_capacity_sweep = base.capacity_sweep_blocks or _DEFAULT_CAPACITY_SWEEP_BLOCKS
    config = base.with_updates(
        request_count=36 if quick else base.request_count,
        seeds=(3,) if quick else base.seeds,
        family_request_multipliers={} if quick else base.family_request_multipliers,
        capacity_blocks=capacity_blocks or base.capacity_blocks,
        capacity_sweep_blocks=effective_capacity_sweep,
        block_size_tokens=block_size_tokens or base.block_size_tokens,
    )
    return config


def _parse_capacity_sweep(value: str) -> tuple[int, ...]:
    return parse_positive_int_csv(value, option_name="--capacity-sweep-blocks")


def _parse_block_size_sweep(value: str) -> tuple[int, ...]:
    block_sizes = parse_unique_positive_int_csv(value, option_name="--block-size-sweep")
    if not block_sizes:
        raise ValueError("--block-size-sweep values must be positive")
    return block_sizes


def _evaluate_baselines(
    config: EvaluatorConfig,
    *,
    include_reporting: bool = False,
    splits: tuple[str, ...] = SELECTION_PANEL.splits,
    baseline_names: tuple[str, ...] = (),
) -> dict[str, EvaluationResult]:
    baselines = REPORTING_BASELINES if include_reporting else BASELINES
    selected = _selected_baselines(baselines, baseline_names)
    return BASELINE_SUITE_EVALUATOR.evaluate(config, selected, splits=splits)


def _candidate_panel_builder() -> CandidatePanelBuilder:
    """Build panel orchestration from runner-level evaluation dependencies."""
    return CandidatePanelBuilder(
        evaluate_program=_evaluate_candidate_program,
        summarize_result=_evaluation_result_summary,
    )


def _artifact_report_config() -> EvaluatorConfig:
    return load_evaluator_config()


def _baseline_report_headline(
    ranked: list[tuple[str, EvaluationResult]],
) -> str:
    """Compatibility wrapper for the extracted report renderer."""
    return baseline_reporting.baseline_report_headline(ranked)


if __name__ == "__main__":
    main()
