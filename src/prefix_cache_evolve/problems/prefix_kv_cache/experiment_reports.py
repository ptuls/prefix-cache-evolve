"""Render probe, promotion, and mutation evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prefix_cache_evolve.artifacts import write_json as write_json
from prefix_cache_evolve.evaluators.results import EvaluationResult
from prefix_cache_evolve.evaluators.verifier import (
    require_single_score_identity,
    require_single_verifier_version,
)


def evaluation_result_summary(result: EvaluationResult) -> dict[str, Any]:
    """Return the serializable summary fields used by reports and artifacts."""
    return {
        "verifier_version": result.verifier_version,
        "evaluation_context_sha256": result.evaluation_context_sha256,
        "panel_sha256": result.panel_sha256,
        "combined_score": result.combined_score,
        "success": result.success,
        "invalid_fraction": result.invalid_fraction,
        "split_metrics": result.split_metrics,
        "workload_metrics": result.workload_metrics,
        "capacity_metrics": result.capacity_metrics,
        "candidate_metadata": result.candidate_metadata,
        "score_breakdown": result.score_breakdown,
    }


def write_agentic_surrogate_probe_gate_report(
    path: Path,
    gate: dict[str, Any],
) -> None:
    """Write a compact human-readable multi-metric agentic surrogate gate report."""
    lines = [
        "# Agentic Surrogate-to-Probe Gate",
        "",
        f"**Status: {str(gate['status']).upper()}**",
        "",
        (
            "This fail-closed gate compares aggregate, tail, admission, utilization, "
            "eviction, and churn behavior on the non-quarantined agentic surrogate "
            "with the held-out agentic probe. The probe remains excluded from selection."
        ),
        "",
        "| Metric | Comparison | Surrogate | Probe | Gate value | Limit | Status |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for metric, check in gate["checks"].items():
        lines.append(
            f"| `{metric}` | `{check['comparison']}` | "
            f"{format_promotion_value(check['surrogate_value'])} | "
            f"{format_promotion_value(check['probe_value'])} | "
            f"{format_promotion_value(check['comparison_value'])} | "
            f"{float(check['threshold']):.6f} | {check['status']} |"
        )
    lines.extend(
        [
            "",
            (
                "Failed metrics: "
                + (
                    ", ".join(f"`{metric}`" for metric in gate["failed_metrics"])
                    if gate["failed_metrics"]
                    else "none"
                )
            ),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_surrogate_probe_tripwire_report(
    path: Path,
    suite: dict[str, Any],
) -> None:
    """Write a compact report for all surrogate-to-probe tripwire channels."""
    lines = [
        "# Surrogate-to-Probe Gate Suite",
        "",
        f"**Status: {str(suite['status']).upper()}**",
        "",
        (
            "Each channel compares a non-quarantined workload with a related held-out "
            "probe. Probe metrics remain excluded from selection and mutation feedback."
        ),
        "",
        "| Channel | Comparison | Failed checks | Max threshold ratio | Status |",
        "|---|---|---|---:|---|",
    ]
    for name, channel in suite["channels"].items():
        if "checks" in channel:
            comparison = "multi-metric"
            failed = ", ".join(channel["failed_metrics"]) or "-"
            ratio = channel["max_threshold_ratio"]
        else:
            comparison = str(channel["metric"])
            failed = str(channel["flag_reason"] or "-")
            ratio = (
                float(channel["absolute_gap"]) / float(channel["threshold"])
                if channel["absolute_gap"] is not None and float(channel["threshold"]) > 0.0
                else None
            )
        lines.append(
            f"| `{name}` | `{comparison}` | {failed} | "
            f"{format_promotion_value(ratio)} | {channel['status']} |"
        )
    lines.extend(
        [
            "",
            (
                "Flagged channels: "
                + (
                    ", ".join(f"`{name}`" for name in suite["flagged_channels"])
                    if suite["flagged_channels"]
                    else "none"
                )
            ),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_specialist_promotion_adjudication_report(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """Write a compact specialist promotion report."""
    verifier_version = str(payload["verifier_version"])
    lines = [
        "# Specialist Promotion Adjudication",
        "",
        f"Verifier: `{verifier_version}`",
        "",
        f"**Status: {str(payload['status']).upper()}**",
        "",
        str(payload["interpretation"]),
        "",
    ]
    checks = payload.get("checks")
    if isinstance(checks, dict):
        lines.extend(
            [
                "| Check | Passed | Candidate | Incumbent or limit |",
                "|---|---:|---:|---:|",
            ]
        )
        for name, check in checks.items():
            lines.append(
                f"| `{name}` | {check['passed']} | "
                f"{format_promotion_value(check.get('candidate'))} | "
                f"{format_promotion_value(check.get('incumbent_or_limit'))} |"
            )
    elif payload.get("error_message"):
        lines.append(f"Adjudication error: `{payload['error_type']}: {payload['error_message']}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def format_promotion_value(value: object) -> str:
    """Format one promotion result value for Markdown."""
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def write_generated_mutation_report(
    path: Path,
    decomposition: dict[str, Any],
) -> None:
    """Write a compact incumbent-versus-generated decomposition table."""
    rows = [
        ("Seed", decomposition["seed"]),
        ("Best generated mutation", decomposition["best_generated_mutation"]),
    ]
    panels: tuple[str, ...] = ("selection", "probe")
    if all("hidden" in candidate for _, candidate in rows):
        panels += ("hidden",)
    records = tuple(candidate[panel] for _, candidate in rows for panel in panels)
    verifier_version = require_single_verifier_version(
        records,
        context="generated mutation report",
    )
    identities = {
        panel: require_single_score_identity(
            (candidate[panel] for _, candidate in rows),
            context=f"generated mutation {panel} comparison",
        )
        for panel in panels
    }
    lines = [
        "# Best Generated Mutation Decomposition",
        "",
        f"Verifier: `{verifier_version}`",
        "",
        "Evaluation contexts: "
        + ", ".join(
            f"`{panel}={identity.evaluation_context_sha256}`"
            for panel, identity in identities.items()
        ),
        "",
        "Panels: "
        + ", ".join(f"`{panel}={identity.panel_sha256}`" for panel, identity in identities.items()),
        "",
        "The recurrence-heavy probe is reporting-only and does not affect selection.",
        (
            "The hidden panel was explicitly opened for final adjudication."
            if "hidden" in panels
            else "The hidden panel remains quarantined until explicit final adjudication."
        ),
        "",
        "| Candidate | Selection | Raw before cx | Mean | Min contrib. | "
        "Churn cost | Underfill cost | Cx | Cx subsidy | Probe | Agent hit | "
        "Cyclic hit |" + (" Hidden |" if "hidden" in panels else ""),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        + ("---:|" if "hidden" in panels else ""),
    ]
    for label, candidate in rows:
        selection = candidate["selection"]
        selection_breakdown = selection["score_breakdown"]
        probe = candidate["probe"]
        probe_workloads = probe["workload_metrics"]
        raw_before_complexity = selection["combined_score"] + selection_breakdown.get(
            "complexity_cost", 0.0
        )
        lines.append(
            f"| {label} | {selection['combined_score']:.3f} | "
            f"{raw_before_complexity:.3f} | "
            f"{selection_breakdown.get('mean_workload_score', 0.0):.3f} | "
            f"{selection_breakdown.get('min_workload_contribution', 0.0):.3f} | "
            f"{selection_breakdown.get('churn_cost', 0.0):.3f} | "
            f"{selection_breakdown.get('underfill_cost', 0.0):.3f} | "
            f"{candidate['effective_complexity']} | "
            f"{candidate['primitive_subsidy_nodes']} | "
            f"{probe['combined_score']:.3f} | "
            f"{probe_workloads['probe/agent_trace_branching']['token_hit_rate']:.4f} | "
            f"{probe_workloads['probe/cyclic_working_set_pressure']['token_hit_rate']:.4f} |"
            + (f" {candidate['hidden']['combined_score']:.3f} |" if "hidden" in panels else "")
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
