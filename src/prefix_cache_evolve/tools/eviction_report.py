"""Render eviction variant comparisons."""

from __future__ import annotations

from pathlib import Path

from prefix_cache_evolve.evaluators.verifier import (
    require_single_score_identity,
    require_single_verifier_version,
)
from prefix_cache_evolve.tools.artifact_types import ArtifactRecord


def _write_markdown(path: Path, payload: ArtifactRecord) -> None:
    counterfactual = payload["counterfactual"]["overall"]
    by_split = payload["counterfactual"]["by_split"]
    variants = payload["variants"]
    verifier_version = require_single_verifier_version(
        (
            variant[panel]
            for variant in variants.values()
            for panel in ("selection", "probe", "hidden")
        ),
        context="eviction analysis report",
    )
    identities = {
        panel: require_single_score_identity(
            (variant[panel] for variant in variants.values()),
            context=f"eviction analysis {panel} comparison",
        )
        for panel in ("selection", "probe", "hidden")
    }
    if verifier_version != payload.get("verifier_version"):
        raise ValueError("eviction report version does not match its score rows")
    full = counterfactual["full_specialist"]
    incumbent = variants["incumbent"]
    descendant = variants["descendant_reweight"]
    guarded_descendant = variants["guarded_support_descendant"]
    net_corrected = full["corrected_avoidable_decisions"] - full["introduced_avoidable_decisions"]
    net_short_corrected = (
        full["corrected_short_reuse_decisions"] - full["introduced_short_reuse_decisions"]
    )
    descendant_hidden_delta = descendant["hidden"]["raw_score"] - incumbent["hidden"]["raw_score"]
    guarded_gain_fraction = (
        guarded_descendant["selection_raw_delta"]
        / variants["full_specialist"]["selection_raw_delta"]
    )
    lines = [
        "# Eviction Decision and Distillation Analysis",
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
        "This analysis compares eviction rankers on the incumbent's exact cache states, then",
        "runs each ranker end to end with admission and lifecycle callbacks frozen.",
        "",
        "## Same-State Decision Summary",
        "",
        f"- Eviction decisions observed: `{full['decisions']}`.",
        f"- Decisions with multiple legal victims: `{full['multiple_legal_victim_rate']:.1%}` "
        f"(mean `{full['mean_legal_victims']:.2f}`, max `{full['max_legal_victims']}`).",
        f"- Full specialist changed the incumbent victim on "
        f"`{full['changed_decision_rate']:.1%}` of decisions.",
        f"- On changed decisions, it selected a later-reused victim "
        f"`{full['better_next_reuse_rate_on_changed']:.1%}` of the time and an "
        f"earlier-reused victim `{full['worse_next_reuse_rate_on_changed']:.1%}` of the time.",
        f"- It corrected `{full['corrected_avoidable_decisions']}` avoidable choices and "
        f"introduced `{full['introduced_avoidable_decisions']}`, a net reduction of "
        f"`{net_corrected}`. Short-reuse corrections were net `{net_short_corrected}`.",
        "",
        "| Alternative | Changed | Better on changed | Worse on changed | "
        "Avoidable rate delta | Short-reuse rate delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in variants:
        if name == "incumbent":
            continue
        row = counterfactual[name]
        lines.append(
            f"| `{name}` | {row['changed_decision_rate']:.1%} | "
            f"{row['better_next_reuse_rate_on_changed']:.1%} | "
            f"{row['worse_next_reuse_rate_on_changed']:.1%} | "
            f"{row['avoidable_decision_rate_delta']:+.3%} | "
            f"{row['short_reuse_decision_rate_delta']:+.3%} |"
        )
    lines.extend(
        [
            "",
            "### Full Specialist by Split",
            "",
            "| Split | Decisions | Multiple legal | Mean legal | Changed | "
            "Avoidable rate delta | Short-reuse rate delta |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for split in ("train", "validation", "probe", "hidden"):
        split_variants = by_split[split]
        row = split_variants["full_specialist"]
        lines.append(
            f"| `{split}` | {row['decisions']} | {row['multiple_legal_victim_rate']:.1%} | "
            f"{row['mean_legal_victims']:.2f} | {row['changed_decision_rate']:.1%} | "
            f"{row['avoidable_decision_rate_delta']:+.3%} | "
            f"{row['short_reuse_decision_rate_delta']:+.3%} |"
        )
    lines.extend(
        [
            "",
            "## End-to-End Adjudication",
            "",
            "| Variant | Selection raw | Delta | Validation hit | Avoidable | Short reuse | "
            "Churn/1k | Probe raw | Hidden raw | Function cx | Composed cx |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in variants:
        row = variants[name]
        selection = row["selection"]
        lines.append(
            f"| `{name}` | {selection['raw_score']:.3f} | "
            f"{row['selection_raw_delta']:+.3f} | {selection['token_hit_rate']:.4f} | "
            f"{selection['avoidable_eviction_rate']:.4f} | "
            f"{selection['short_reuse_after_eviction_missed_token_rate']:.4f} | "
            f"{selection['cache_churn_per_1k']:.1f} | {row['probe']['raw_score']:.3f} | "
            f"{row['hidden']['raw_score']:.3f} | {row['function_complexity']} | "
            f"{row['composed_complexity']} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The specialist is making consequential choices, not merely breaking ties. Same-state",
            "regret improves overall, especially on validation, but it is not uniformly better:",
            "short-reuse regret increases on train and probe. End-to-end replay remains the",
            "promotion criterion because changed victims alter later cache states.",
            "",
            f"The guarded-support-plus-descendant variant captures `{guarded_gain_fraction:.1%}`",
            "of the full specialist's selection gain, identifying descendant-aware guarded age as",
            "the main useful design. It still composes to `775` nodes. The one- and",
            "two-interaction additions are too weak and also exceed the `650`-node cap.",
            "",
            "A single coefficient distillation is useful: increasing descendant protection from",
            f"`0.2` to `0.6` gains `{descendant['selection_raw_delta']:+.3f}` raw selection at",
            f"unchanged composed complexity `{descendant['composed_complexity']}`. It is not a",
            "promotion candidate under the fail-closed rule because hidden score changes",
            f"by `{descendant_hidden_delta:+.3f}`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
