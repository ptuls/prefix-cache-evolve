"""Reproducibility manifests for synthetic and trace-derived request streams."""

from __future__ import annotations

import inspect
import platform
from pathlib import Path
from typing import Any, Mapping

from prefix_cache_evolve.artifacts import file_sha256 as file_sha256
from prefix_cache_evolve.evaluators.configuration import EvaluatorConfig
from prefix_cache_evolve.evaluators.fingerprints import (
    canonical_sha256,
)
from prefix_cache_evolve.evaluators.fingerprints import (
    request_stream_sha256 as request_stream_sha256,
)
from prefix_cache_evolve.evaluators.identity import context_hash, workload_panel
from prefix_cache_evolve.evaluators.panels import (
    prepare_workloads,
)
from prefix_cache_evolve.evaluators.verifier import require_single_score_identity
from prefix_cache_evolve.evaluators.workloads import build_workload

LEGACY_MANIFEST_SCHEMA = "prefix-kv-cache-workload-manifest-v1"


def build_workload_manifest(
    config: EvaluatorConfig,
    *,
    legacy_v1: bool = False,
    splits: tuple[str, ...] = ("train", "validation", "probe", "hidden"),
) -> dict[str, object]:
    """Fingerprint synthetic and pinned trace streams in an evaluation panel."""
    panel = workload_panel(
        config, splits, prepare_workloads(config, splits=splits), legacy_v1=legacy_v1
    )
    panel_sha = panel.panel_sha256
    context_sha = context_hash(config, panel_sha)
    manifest_core: dict[str, object] = {
        "schema": LEGACY_MANIFEST_SCHEMA if legacy_v1 else "prefix-kv-cache-workload-manifest-v2",
        "verifier_version": config.verifier_version,
        "evaluation_context_sha256": context_sha,
        "panel_sha256": panel_sha,
        "determinism_scope": (
            "Deterministic for the same source, Python environment, evaluator config, "
            "and deterministic candidate policy."
        ),
        "generator": _generator_metadata(),
        "evaluation": {
            **panel.metadata,
            "verifier_version": config.verifier_version,
            "evaluation_context_sha256": context_sha,
            "panel_sha256": panel_sha,
        },
        "streams": panel.streams,
    }
    return manifest_core


def stable_workload_manifest_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Return the environment-independent fields used for reproducibility checks."""
    evaluation = manifest.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise ValueError("workload manifest is missing evaluation metadata")
    identity = require_single_score_identity(
        (manifest, evaluation),
        context="workload manifest",
    )
    return {
        "schema": manifest.get("schema"),
        "verifier_version": identity.verifier_version,
        "evaluation_context_sha256": identity.evaluation_context_sha256,
        "panel_sha256": identity.panel_sha256,
        "evaluation": evaluation,
        "streams": manifest.get("streams"),
    }


def _generator_metadata() -> dict[str, str]:
    source_path_value = inspect.getsourcefile(build_workload)
    source_path = Path(source_path_value) if source_path_value else None
    metadata = {
        "module": build_workload.__module__,
        "python_implementation": platform.python_implementation(),
        "python_version": platform.python_version(),
    }
    if source_path is not None and source_path.is_file():
        metadata["source_file"] = source_path.name
        metadata["source_sha256"] = file_sha256(source_path)
        sources = {path.name: file_sha256(path) for path in sorted(source_path.parent.glob("*.py"))}
        metadata["package_sha256"] = canonical_sha256(sources)
    return metadata
