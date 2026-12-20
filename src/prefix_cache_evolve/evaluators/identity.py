"""Canonical evaluation metadata and identities for panels and manifests."""

from __future__ import annotations

from dataclasses import dataclass

from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.fingerprints import (
    evaluation_context_sha256,
    panel_sha256,
    request_stream_fingerprint_record,
)
from prefix_cache_evolve.evaluators.panels import PreparedWorkload, trace_geometry_overrides
from prefix_cache_evolve.evaluators.workloads import WorkloadRequest


@dataclass(frozen=True)
class WorkloadPanel:
    """Canonical inputs and digest for an ordered workload panel."""

    metadata: dict[str, object]
    streams: list[dict[str, object]]
    panel_sha256: str


def panel_metadata(
    config: EvaluatorConfig,
    capacity_blocks: tuple[int, ...],
    *,
    splits: tuple[str, ...],
    request_count: int,
    base_seeds: tuple[int, ...],
    family_request_multipliers: dict[str, int],
    stream_count: int,
) -> dict[str, object]:
    """Return the canonical panel configuration used by workload manifests."""
    metadata = {
        "splits": list(splits),
        "capacity_blocks": list(capacity_blocks),
        "capacity_tokens": [capacity * config.block_size_tokens for capacity in capacity_blocks],
        "physical_block_size_tokens": config.block_size_tokens,
        "workload_token_granularity": (config.effective_workload_token_granularity()),
        "request_count": request_count,
        "base_seeds": list(base_seeds),
        "family_request_multipliers": family_request_multipliers,
        "stream_count": stream_count,
    }
    geometry_overrides = trace_geometry_overrides(config, splits=splits)
    if geometry_overrides:
        metadata["trace_geometry_overrides"] = geometry_overrides
    return metadata


def workload_panel(
    config: EvaluatorConfig,
    splits: tuple[str, ...],
    prepared: tuple[PreparedWorkload, ...],
    *,
    legacy_v1: bool = False,
) -> WorkloadPanel:
    """Describe and fingerprint the same ordered streams used for simulation."""
    streams = [stream.fingerprint(legacy_v1=legacy_v1) for stream in prepared]
    metadata = panel_metadata(
        config,
        config.effective_capacity_blocks(),
        splits=splits,
        request_count=config.request_count,
        base_seeds=config.seeds,
        family_request_multipliers=dict(sorted(config.family_request_multipliers.items())),
        stream_count=len(streams),
    )
    return WorkloadPanel(metadata, streams, panel_sha256(evaluation=metadata, streams=streams))


def context_hash(config: EvaluatorConfig, panel_sha: str) -> str:
    """Bind a panel to its verifier and normalized configuration."""
    return evaluation_context_sha256(
        verifier_version=config.verifier_version,
        evaluator_config=config.model_dump(mode="json"),
        panel_sha=panel_sha,
    )


def request_panel_sha(
    config: EvaluatorConfig,
    requests: tuple[WorkloadRequest, ...],
    *,
    split: str,
    workload: str,
    seed: int,
) -> str:
    """Fingerprint an explicit request sequence with its replay geometry."""
    stream = request_stream_fingerprint_record(
        requests,
        split=split,
        family=workload,
        base_seed=seed,
        seed_offset=0,
        actual_seed=seed,
    )
    return panel_sha256(
        evaluation=panel_metadata(
            config,
            config.effective_capacity_blocks(),
            splits=(split,),
            request_count=len(requests),
            base_seeds=(seed,),
            family_request_multipliers={},
            stream_count=1,
        ),
        streams=(stream,),
    )
