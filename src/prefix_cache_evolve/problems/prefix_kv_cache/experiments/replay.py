"""Calibrate traces, replay policies, and verify workload manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from prefix_cache_evolve.artifacts import write_json as _write_json
from prefix_cache_evolve.evaluators.baseline_suite import (
    BaselineSuiteEvaluator,
)
from prefix_cache_evolve.evaluators.baselines import BASELINES
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.trace_replay import (
    calibrate_anonymized_trace,
    load_anonymized_trace,
)
from prefix_cache_evolve.evaluators.verifier import (
    require_single_score_identity,
)
from prefix_cache_evolve.problems.prefix_kv_cache.candidate_panels import (
    evaluate_replay_candidate_program as _evaluate_replay_candidate_program,
)
from prefix_cache_evolve.problems.prefix_kv_cache.experiment_reports import (
    evaluation_result_summary as _evaluation_result_summary,
)
from prefix_cache_evolve.problems.prefix_kv_cache.reproducibility import (
    LEGACY_MANIFEST_SCHEMA,
    build_workload_manifest,
    file_sha256,
    request_stream_sha256,
    stable_workload_manifest_payload,
)
from prefix_cache_evolve.problems.prefix_kv_cache.run_artifacts import (
    _artifact_manifest_splits,
)

from .inputs import _resolve_candidate_program


class ManifestReferenceError(ValueError):
    """A workload reference is malformed or disagrees with the configured panel."""


def calibrate_trace_report(
    trace_path: Path,
    *,
    output_path: Path,
    arrival_bucket_ms: int,
    request_limit: int | None,
) -> dict[str, Any]:
    """Write production-trace calibration targets without loading prompt content."""
    calibration = {
        **calibrate_anonymized_trace(
            trace_path,
            arrival_bucket_ms=arrival_bucket_ms,
            request_limit=request_limit,
        ),
        "trace_path": str(trace_path),
        "trace_sha256": file_sha256(trace_path),
        "request_limit": request_limit,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_path, calibration)
    print(f"trace_calibration={output_path}")
    print(json.dumps(calibration, indent=2, sort_keys=True))
    return calibration


def replay_trace_report(
    *,
    config: EvaluatorConfig,
    trace_path: Path,
    output_path: Path,
    candidate_program: Path | None,
    arrival_bucket_ms: int,
    request_limit: int | None,
    selected_names: tuple[str, ...],
    suite: BaselineSuiteEvaluator,
) -> dict[str, Any]:
    """Replay an anonymized metadata trace through deployable policies."""
    if candidate_program is not None and config.sandbox_image:
        raise ValueError(
            "sandboxed source evaluation requires a configured panel; "
            "prepare trace_workloads and use --baseline-report"
        )
    requests = load_anonymized_trace(
        trace_path,
        block_size_tokens=config.block_size_tokens,
        arrival_bucket_ms=arrival_bucket_ms,
        request_limit=request_limit,
    )
    results = {}
    for name in selected_names:
        print(f"replaying_policy={name} requests={len(requests)}", flush=True)
        results.update(suite.evaluate_requests(config, {name: BASELINES[name]}, requests))
    if candidate_program is not None:
        candidate_path = _resolve_candidate_program(candidate_program)
        print(f"replaying_policy=candidate requests={len(requests)}", flush=True)
        results = {
            "candidate": _evaluate_replay_candidate_program(
                config,
                candidate_path,
                requests,
            ),
            **results,
        }
    identity = require_single_score_identity(
        results.values(),
        context="trace replay report",
    )
    payload = {
        "schema": "prefix-kv-cache-trace-replay-v1",
        "verifier_version": identity.verifier_version,
        "evaluation_context_sha256": identity.evaluation_context_sha256,
        "panel_sha256": identity.panel_sha256,
        "trace_path": str(trace_path),
        "trace_sha256": file_sha256(trace_path),
        "request_stream_sha256": request_stream_sha256(requests),
        "request_count": len(requests),
        "request_limit": request_limit,
        "arrival_bucket_ms": arrival_bucket_ms,
        "block_size_tokens": config.block_size_tokens,
        "capacity_blocks": list(config.effective_capacity_blocks()),
        "results": {name: _evaluation_result_summary(result) for name, result in results.items()},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output_path, payload)
    print(f"trace_replay={output_path}")
    for name, result in sorted(
        results.items(), key=lambda item: item[1].combined_score, reverse=True
    ):
        metrics = result.split_metrics["validation"]
        print(
            f"{name}: combined_score={result.combined_score:.3f}, "
            f"token_hit_rate={float(metrics['token_hit_rate']):.3f}, "
            f"churn_per_1k={float(metrics['cache_churn_per_1k']):.1f}"
        )
    return payload


def write_workload_manifest_report(
    *, config: EvaluatorConfig, output_path: Path, reference_path: Path | None
) -> dict[str, object]:
    """Write workload fingerprints, matching a reference's split set when supplied."""
    splits = _artifact_manifest_splits(config)
    stable_reference = None
    if reference_path is not None:
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        if not isinstance(reference, dict):
            raise ManifestReferenceError("workload manifest reference must be a JSON object")
        stable_reference = stable_workload_manifest_payload(reference)
        reference_splits = stable_reference["evaluation"].get("splits")
        if (
            not isinstance(reference_splits, list)
            or any(
                split not in ("train", "validation", "probe", "hidden")
                for split in reference_splits
            )
            or len(set(reference_splits)) != len(reference_splits)
        ):
            raise ManifestReferenceError(
                "workload manifest reference must declare distinct known splits"
            )
        splits = tuple(reference_splits)
    payload = build_workload_manifest(
        config,
        splits=splits,
        legacy_v1=stable_reference is not None
        and stable_reference["schema"] == LEGACY_MANIFEST_SCHEMA,
    )
    if stable_reference is not None:
        if stable_workload_manifest_payload(payload) != stable_reference:
            raise ManifestReferenceError(
                f"workload manifest differs from stable reference fields in {reference_path}"
            )
    _write_json(output_path, payload)
    print(f"workload_manifest={output_path}")
    print(f"panel_sha256={payload['panel_sha256']}")
    if reference_path is not None:
        print(f"workload_manifest_reference=verified:{reference_path}")
    return payload
