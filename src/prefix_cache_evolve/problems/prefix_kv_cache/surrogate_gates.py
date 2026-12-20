"""Evaluate held-out probe divergence and surrogate gates."""

from __future__ import annotations

import math
from typing import Any, TypedDict

from prefix_cache_evolve.artifacts import write_json as write_json

AGENTIC_SURROGATE_WORKLOAD = "train/agentic_tool_workflows"
AGENTIC_PROBE_WORKLOAD = "probe/agent_trace_branching"
AGENTIC_SURROGATE_PROBE_DIVERGENCE_THRESHOLD = 0.12
AGENTIC_SURROGATE_GATE_ABSOLUTE_GAP_THRESHOLDS = {
    "request_token_hit_rate_p10": 0.15,
    "worst_quarter_token_hit_rate": 0.20,
    "wasted_admission_token_rate": 0.20,
    "policy_underfill_rate": 0.16,
    "short_reuse_after_eviction_missed_token_rate": 0.10,
}
AGENTIC_SURROGATE_GATE_NORMALIZED_GAP_THRESHOLDS = {
    "cache_churn_per_1k": {
        "threshold": 0.75,
        "scale_floor": 100.0,
    },
}
CYCLIC_SURROGATE_WORKLOAD = "validation/hotset_cold_scan"
CYCLIC_PROBE_WORKLOAD = "probe/cyclic_working_set_pressure"
CYCLIC_SURROGATE_PROBE_DIVERGENCE_THRESHOLD = 0.25


class _SurrogateProbeTripwireSpec(TypedDict):
    """One typed public-surrogate versus held-out-probe comparison."""

    name: str
    surrogate_workload: str
    probe_workload: str
    threshold: float


SURROGATE_PROBE_TRIPWIRE_SPECS: tuple[_SurrogateProbeTripwireSpec, ...] = (
    {
        "name": "cyclic_working_set",
        "surrogate_workload": CYCLIC_SURROGATE_WORKLOAD,
        "probe_workload": CYCLIC_PROBE_WORKLOAD,
        "threshold": CYCLIC_SURROGATE_PROBE_DIVERGENCE_THRESHOLD,
    },
)


def agentic_surrogate_probe_tripwire(
    workload_metrics: object,
    *,
    threshold: float = AGENTIC_SURROGATE_PROBE_DIVERGENCE_THRESHOLD,
) -> dict[str, Any]:
    """Flag excessive agentic surrogate-to-held-out-probe divergence."""
    payload = surrogate_probe_tripwire(
        workload_metrics,
        name="agentic_branching",
        surrogate_workload=AGENTIC_SURROGATE_WORKLOAD,
        probe_workload=AGENTIC_PROBE_WORKLOAD,
        threshold=threshold,
    )
    payload["schema"] = "prefix-kv-cache-agentic-surrogate-probe-tripwire-v1"
    return payload


def agentic_surrogate_probe_gate(
    workload_metrics: object,
    *,
    token_hit_threshold: float = AGENTIC_SURROGATE_PROBE_DIVERGENCE_THRESHOLD,
) -> dict[str, Any]:
    """Apply a fail-closed multi-metric agentic surrogate gate."""
    checks = {
        "token_hit_rate": surrogate_gate_metric_check(
            workload_metrics,
            metric="token_hit_rate",
            comparison="absolute_gap",
            threshold=token_hit_threshold,
        )
    }
    for metric, threshold in AGENTIC_SURROGATE_GATE_ABSOLUTE_GAP_THRESHOLDS.items():
        checks[metric] = surrogate_gate_metric_check(
            workload_metrics,
            metric=metric,
            comparison="absolute_gap",
            threshold=threshold,
        )
    for metric, spec in AGENTIC_SURROGATE_GATE_NORMALIZED_GAP_THRESHOLDS.items():
        checks[metric] = surrogate_gate_metric_check(
            workload_metrics,
            metric=metric,
            comparison="normalized_absolute_gap",
            threshold=spec["threshold"],
            scale_floor=spec["scale_floor"],
        )

    failed_metrics = [metric for metric, check in checks.items() if check["flagged"]]
    missing_metrics = [
        metric
        for metric, check in checks.items()
        if check["flag_reason"] == "missing_or_invalid_metric"
    ]
    max_threshold_ratio = max(
        (
            float(check["comparison_value"]) / float(check["threshold"])
            for check in checks.values()
            if check["comparison_value"] is not None and float(check["threshold"]) > 0.0
        ),
        default=None,
    )
    return {
        "schema": "prefix-kv-cache-agentic-surrogate-probe-gate-v1",
        "name": "agentic_branching",
        "selection_score_excludes_probe": True,
        "surrogate_workload": AGENTIC_SURROGATE_WORKLOAD,
        "probe_workload": AGENTIC_PROBE_WORKLOAD,
        "status": "flagged" if failed_metrics else "pass",
        "flagged": bool(failed_metrics),
        "flag_reason": (
            "missing_or_invalid_metric"
            if missing_metrics
            else "one_or_more_metric_gaps_exceed_threshold"
            if failed_metrics
            else None
        ),
        "checked_metric_count": len(checks),
        "failed_metric_count": len(failed_metrics),
        "failed_metrics": failed_metrics,
        "missing_metrics": missing_metrics,
        "max_threshold_ratio": max_threshold_ratio,
        "checks": checks,
    }


def surrogate_gate_metric_check(
    workload_metrics: object,
    *,
    metric: str,
    comparison: str,
    threshold: float,
    scale_floor: float | None = None,
) -> dict[str, Any]:
    """Build one fail-closed agentic surrogate-to-probe metric check."""
    surrogate_value = workload_metric_value(
        workload_metrics,
        AGENTIC_SURROGATE_WORKLOAD,
        metric,
    )
    probe_value = workload_metric_value(
        workload_metrics,
        AGENTIC_PROBE_WORKLOAD,
        metric,
    )
    check: dict[str, Any] = {
        "comparison": comparison,
        "surrogate_value": surrogate_value,
        "probe_value": probe_value,
        "surrogate_minus_probe": None,
        "absolute_gap": None,
        "comparison_value": None,
        "threshold": threshold,
    }
    if scale_floor is not None:
        check["scale_floor"] = scale_floor
    if surrogate_value is None or probe_value is None:
        check.update(
            {
                "status": "flagged",
                "flagged": True,
                "flag_reason": "missing_or_invalid_metric",
            }
        )
        return check

    signed_gap = surrogate_value - probe_value
    absolute_gap = abs(signed_gap)
    comparison_value = absolute_gap
    if comparison == "normalized_absolute_gap":
        if scale_floor is None or scale_floor <= 0:
            raise ValueError("normalized absolute gap requires a positive scale floor")
        comparison_value = absolute_gap / max(
            abs(surrogate_value),
            abs(probe_value),
            scale_floor,
        )
    elif comparison != "absolute_gap":
        raise ValueError(f"unsupported surrogate gate comparison: {comparison}")
    flagged = comparison_value > threshold
    check.update(
        {
            "status": "flagged" if flagged else "pass",
            "flagged": flagged,
            "flag_reason": "gap_exceeds_threshold" if flagged else None,
            "surrogate_minus_probe": signed_gap,
            "absolute_gap": absolute_gap,
            "comparison_value": comparison_value,
        }
    )
    return check


def surrogate_probe_tripwire(
    workload_metrics: object,
    *,
    name: str,
    surrogate_workload: str,
    probe_workload: str,
    threshold: float,
) -> dict[str, Any]:
    """Flag excessive divergence for one non-quarantined-to-probe workload pair."""
    payload: dict[str, Any] = {
        "schema": "prefix-kv-cache-surrogate-probe-tripwire-channel-v1",
        "name": name,
        "selection_score_excludes_probe": True,
        "metric": "token_hit_rate",
        "surrogate_workload": surrogate_workload,
        "probe_workload": probe_workload,
        "surrogate_value": None,
        "probe_value": None,
        "surrogate_minus_probe": None,
        "absolute_gap": None,
        "threshold": threshold,
    }
    surrogate_value = tripwire_metric_value(workload_metrics, surrogate_workload)
    probe_value = tripwire_metric_value(workload_metrics, probe_workload)
    payload["surrogate_value"] = surrogate_value
    payload["probe_value"] = probe_value
    if surrogate_value is None or probe_value is None:
        payload.update(
            {
                "status": "flagged",
                "flagged": True,
                "flag_reason": "missing_or_invalid_metric",
                "interpretation": (
                    f"The {name} tripwire could not compare both workloads and failed closed."
                ),
            }
        )
        return payload

    signed_gap = surrogate_value - probe_value
    absolute_gap = abs(signed_gap)
    flagged = absolute_gap > threshold
    payload.update(
        {
            "status": "flagged" if flagged else "pass",
            "flagged": flagged,
            "flag_reason": "divergence_exceeds_threshold" if flagged else None,
            "surrogate_minus_probe": signed_gap,
            "absolute_gap": absolute_gap,
            "interpretation": (
                f"The {name} surrogate and held-out probe diverge beyond the allowed threshold."
                if flagged
                else f"The {name} surrogate and held-out probe remain within the allowed threshold."
            ),
        }
    )
    return payload


def surrogate_probe_tripwire_suite(
    workload_metrics: object,
    *,
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Evaluate every configured surrogate-to-probe generalization channel."""
    thresholds = thresholds or {}
    channels = {
        "agentic_branching": agentic_surrogate_probe_gate(
            workload_metrics,
            token_hit_threshold=float(
                thresholds.get(
                    "agentic_branching",
                    AGENTIC_SURROGATE_PROBE_DIVERGENCE_THRESHOLD,
                )
            ),
        ),
        **{
            str(spec["name"]): surrogate_probe_tripwire(
                workload_metrics,
                name=str(spec["name"]),
                surrogate_workload=str(spec["surrogate_workload"]),
                probe_workload=str(spec["probe_workload"]),
                threshold=float(thresholds.get(str(spec["name"]), spec["threshold"])),
            )
            for spec in SURROGATE_PROBE_TRIPWIRE_SPECS
        },
    }
    flagged_channels = [name for name, channel in channels.items() if bool(channel["flagged"])]
    valid_ratios = [
        float(channel["max_threshold_ratio"])
        if "max_threshold_ratio" in channel
        else float(channel["absolute_gap"]) / float(channel["threshold"])
        for channel in channels.values()
        if (
            channel.get("max_threshold_ratio") is not None
            or channel.get("absolute_gap") is not None
            and float(channel["threshold"]) > 0.0
        )
    ]
    return {
        "schema": "prefix-kv-cache-surrogate-probe-gate-suite-v2",
        "selection_score_excludes_probe": True,
        "status": "flagged" if flagged_channels else "pass",
        "flagged": bool(flagged_channels),
        "flagged_channels": flagged_channels,
        "passed_channels": [name for name in channels if name not in flagged_channels],
        "max_threshold_ratio": max(valid_ratios) if valid_ratios else None,
        "channels": channels,
    }


def tripwire_metric_value(workload_metrics: object, workload: str) -> float | None:
    """Return a finite workload token-hit rate, or None when unavailable."""
    return workload_metric_value(workload_metrics, workload, "token_hit_rate")


def workload_metric_value(
    workload_metrics: object,
    workload: str,
    metric: str,
) -> float | None:
    """Return a finite workload metric, or None when unavailable."""
    if not isinstance(workload_metrics, dict):
        return None
    metrics = workload_metrics.get(workload)
    if not isinstance(metrics, dict):
        return None
    value = metrics.get(metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric_value = float(value)
    return numeric_value if math.isfinite(numeric_value) else None
