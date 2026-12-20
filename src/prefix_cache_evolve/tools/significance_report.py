"""Render paired policy comparisons."""

from __future__ import annotations

from prefix_cache_evolve.tools.artifact_types import (
    ClusteredSignificanceResult,
    SignificanceReport,
)


def _format_clustered(block: ClusteredSignificanceResult) -> list[str]:
    """Return report lines for one clustered significance block."""
    bootstrap = block["bootstrap_confidence_interval"]
    permutation = block["permutation_test"]
    sign_test = block["sign_test"]
    confidence_percent = float(bootstrap["confidence"]) * 100.0
    return [
        f"  [{block['clustering']}] clusters: {block['cluster_count']} "
        f"(wins {block['cluster_wins']}, losses {block['cluster_losses']}, "
        f"ties {block['cluster_ties']})",
        f"    mean difference:   {float(block['mean_difference']):+.4f}",
        f"    {confidence_percent:.0f}% bootstrap CI: "
        f"[{float(bootstrap['lower']):+.4f}, {float(bootstrap['upper']):+.4f}]",
        f"    permutation p:     {float(permutation['p_value']):.5f}",
        f"    sign-test p:       {float(sign_test['p_value']):.5f} "
        f"(+{sign_test['positive']} / -{sign_test['negative']} / ={sign_test['ties']})",
    ]


def format_report(payload: SignificanceReport) -> str:
    """Return a human-readable summary of the significance payload."""
    context = payload["combined_score_context"]
    clustered = payload["clustered"]
    degeneracy = payload["seed_degeneracy"]
    naive = payload["per_group_naive"]
    naive_permutation = naive["permutation_test"]
    lines = [
        "Score-gap significance analysis",
        f"  candidate:            {payload['candidate']}",
        f"  baseline:             {payload['baseline']}",
        f"  verifier:             {payload['verifier_version']}",
        f"  panel:                {payload['panel_sha256']}",
        f"  splits:               {', '.join(payload['splits'])}",
        f"  paired units:         {payload['paired_unit_count']} "
        f"(wins {payload['candidate_wins']}, losses {payload['candidate_losses']}, "
        f"ties {payload['ties']})",
        f"  combined score:       candidate {float(context['candidate_combined_score']):.3f} "
        f"vs baseline {float(context['baseline_combined_score']):.3f} "
        f"(delta {float(context['combined_score_difference']):+.3f})",
        f"  mean per-unit score:  candidate {float(payload['mean_candidate_score']):.3f} "
        f"vs baseline {float(payload['mean_baseline_score']):.3f}",
        f"  seed-invariant cells: {degeneracy['seed_invariant_cell_count']}"
        f"/{degeneracy['cell_count']} "
        "(seeds ignored -> per-group stats overstate significance)",
        "Cluster-robust significance (primary = workload_family):",
        *_format_clustered(clustered["by_workload_family"]),
        *_format_clustered(clustered["by_workload_family_capacity"]),
        f"  per-group naive p:    {float(naive_permutation['p_value']):.5f} "
        "(overstated; transparency only)",
        f"  primary verdict:      {payload['verdict']} "
        f"(clustering: {payload['primary_clustering']})",
    ]
    return "\n".join(lines)
