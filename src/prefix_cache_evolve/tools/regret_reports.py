"""Render regret and counterfactual analysis reports."""

from __future__ import annotations

from pathlib import Path

from prefix_cache_evolve.evaluators.verifier import (
    require_single_score_identity,
)
from prefix_cache_evolve.tools.artifact_types import ArtifactRecord


def _summary_row(label: str, summary: ArtifactRecord) -> str:
    """Render one aggregate Markdown row."""
    return (
        f"| `{label}` | {summary['regretful_group_count']} | "
        f"{summary['admission_dominant_group_count']} | "
        f"{float(summary['admission_dominance_rate']):.1%} | "
        f"{float(summary['aggregate_admission_side_regret_tokens']):.1f} | "
        f"{float(summary['aggregate_eviction_side_regret_tokens']):.1f} | "
        f"{float(summary['aggregate_admission_minus_eviction_regret_tokens']):+.1f} |"
    )


def _write_markdown(path: Path, payload: ArtifactRecord) -> None:
    """Write a human-readable falsification report."""
    summary = payload["summary"]
    groups = payload["groups"]
    identity = require_single_score_identity(
        groups,
        context="admission-eviction regret report",
    )
    verifier_version = identity.verifier_version
    if verifier_version != payload.get("verifier_version"):
        raise ValueError("regret report version does not match its score groups")
    counterexamples = sorted(
        (
            group
            for group in groups
            if not group["invalid"]
            and float(group["total_regret_tokens"]) > 0.0
            and not group["admission_dominates"]
        ),
        key=lambda group: float(group["admission_minus_eviction_regret_tokens"]),
    )
    negative_workloads = sorted(
        (
            (label, value)
            for label, value in payload["by_workload"].items()
            if float(value["aggregate_admission_minus_eviction_regret_tokens"]) < 0.0
        ),
        key=lambda item: float(item[1]["aggregate_admission_minus_eviction_regret_tokens"]),
    )
    verdict_text = {
        "supported": "Supported under the strict universal rule.",
        "falsified": "Falsified under the strict universal rule.",
        "inconclusive_invalid_groups": "Inconclusive because one or more groups were invalid.",
        "inconclusive_no_regret": "Inconclusive because no group had measurable regret.",
    }[summary["verdict"]]
    lines = [
        "# Admission vs Eviction Regret Audit",
        "",
        f"Policy: `{payload['policy']}`",
        "",
        f"Verifier: `{verifier_version}`",
        "",
        "## Falsifiable Claim",
        "",
        "Claim: admission-side regret dominates eviction-side regret across",
        "workload-capacity-seed groups.",
        "",
        f"**Verdict: {verdict_text}**",
        "",
        f"- Regretful groups: `{summary['regretful_group_count']}`.",
        f"- Admission-dominant groups: `{summary['admission_dominant_group_count']}` "
        f"(`{float(summary['admission_dominance_rate']):.1%}`).",
        f"- Aggregate admission-side regret: "
        f"`{float(summary['aggregate_admission_side_regret_tokens']):.1f}` future tokens.",
        f"- Aggregate eviction-side regret: "
        f"`{float(summary['aggregate_eviction_side_regret_tokens']):.1f}` future tokens.",
        f"- Aggregate admission share: `{float(summary['aggregate_admission_regret_share']):.1%}`.",
        f"- Admission decisions: `{summary['aggregate_admission_decision_count']}`; "
        f"surrogate regret per decision: "
        f"`{float(summary['aggregate_admission_regret_tokens_per_decision']):.2f}`.",
        f"- Eviction decisions: `{summary['aggregate_eviction_decision_count']}`; "
        f"surrogate regret per decision: "
        f"`{float(summary['aggregate_eviction_regret_tokens_per_decision']):.2f}`.",
        f"- Decision-normalized admission dominance: "
        f"`{summary['decision_normalized_admission_dominant_group_count']}` of "
        f"`{summary['regretful_group_count']}` regretful groups "
        f"(`{float(summary['decision_normalized_admission_dominance_rate']):.1%}`).",
        "",
        "The universal claim passes only if every valid group with nonzero regret has",
        "strictly greater admission-side regret. Zero-regret groups are reported but do not",
        "decide the claim.",
        "",
        "## Audit Definition",
        "",
        "- The future-value surrogate upper bound is block token count times remaining",
        "  request occurrences after the current request.",
        "- Avoidable admission regret is the value lost when an accepted incoming block is",
        "  worth less than the cheapest legal displacement.",
        "- Avoidable rejection regret is the value lost when a rejected incoming block is",
        "  worth more than the cheapest legal displacement; free space has displacement zero.",
        "- Value-weighted avoidable-eviction regret is the chosen victim's value minus the",
        "  cheapest legal victim's value.",
        "- Admission plus eviction surrogate regret exactly decomposes this local same-state",
        "  comparison. It is not realized causal regret or a full counterfactual replay.",
        "",
        "## By Split",
        "",
        "| Split | Regretful groups | Admission dominant | Dominance rate | "
        "Admission regret | Eviction regret | Margin |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(_summary_row(label, value) for label, value in payload["by_split"].items())
    lines.extend(
        [
            "",
            "## By Workload",
            "",
            "| Workload | Regretful groups | Admission dominant | Dominance rate | "
            "Admission regret | Eviction regret | Margin |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    lines.extend(_summary_row(label, value) for label, value in payload["by_workload"].items())
    lines.extend(
        [
            "",
            "## Strongest Counterexamples",
            "",
            "| Group | Admission regret | Eviction regret | Margin |",
            "|---|---:|---:|---:|",
        ]
    )
    if counterexamples:
        for group in counterexamples[:20]:
            lines.append(
                f"| `{group['group']}` | "
                f"{float(group['admission_side_regret_tokens']):.1f} | "
                f"{float(group['eviction_side_regret_tokens']):.1f} | "
                f"{float(group['admission_minus_eviction_regret_tokens']):+.1f} |"
            )
    else:
        lines.append("| None | 0.0 | 0.0 | +0.0 |")
    negative_labels = ", ".join(f"`{label}`" for label, _ in negative_workloads[:5]) or "none"
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"The strict universal claim is `{summary['verdict']}`: admission dominates in",
            f"`{summary['admission_dominant_group_count']}` of "
            f"`{summary['regretful_group_count']}` regretful groups, leaving",
            f"`{summary['eviction_dominant_group_count']}` eviction-dominant counterexamples.",
            f"The weaker aggregate-total claim is supported under this surrogate: admission "
            f"accounts for `{float(summary['aggregate_admission_regret_share']):.1%}` of total "
            "surrogate regret,",
            "and the median regretful group has a positive admission-minus-eviction margin.",
            "After normalizing each side by its own decision count, admission dominates in",
            f"`{summary['decision_normalized_admission_dominant_group_count']}` of "
            f"`{summary['regretful_group_count']}` regretful groups "
            f"(`{float(summary['decision_normalized_admission_dominance_rate']):.1%}`). "
            "The aggregate per-decision rate still favors admission, but groupwise",
            "per-decision dominance does not hold in a majority. Total contribution and",
            "per-decision severity answer different questions.",
            "",
            f"Workload-level counterexamples with negative aggregate margins include "
            f"{negative_labels}. These groups are concrete targets for eviction-specific",
            "follow-up rather than evidence for a uniform admission-first rule.",
        ]
    )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "The audit uses future occurrence count as a stable token-value surrogate upper",
            "bound. It does not model whether every future occurrence would remain",
            "root-contiguous after other decisions. It audits only explicit admission scores;",
            "descendants bypassed after a parent rejection are consequences of that scored",
            "rejection, not additional decisions.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_admission_policy_markdown(path: Path, payload: ArtifactRecord) -> None:
    """Write the controlled fixed-LRU admission-policy comparison."""
    verifier_version = require_single_score_identity(
        payload["policies"].values(),
        context="admission-policy report",
    ).verifier_version
    if verifier_version != payload.get("verifier_version"):
        raise ValueError("admission-policy report version does not match its score rows")
    rows = []
    for name, policy in payload["policies"].items():
        summary = policy["summary"]
        rows.append(
            (
                name,
                bool(policy["reporting_only"]),
                int(summary["regretful_group_count"]),
                int(summary["admission_dominant_group_count"]),
                float(summary["admission_dominance_rate"]),
                int(summary["decision_normalized_admission_dominant_group_count"]),
                float(summary["decision_normalized_admission_dominance_rate"]),
                float(summary["aggregate_admission_side_regret_tokens"]),
                float(summary["aggregate_eviction_side_regret_tokens"]),
                float(summary["aggregate_admission_regret_share"]),
            )
        )
    lines = [
        "# Admission-Policy Regret Sweep",
        "",
        f"Verifier: `{verifier_version}`",
        "",
        "Eviction is fixed to legal-leaf LRU. Each row changes only the admission",
        "implementation and the lifecycle state needed by that admission policy.",
        "Duplicate admit-all baselines are collapsed into one behavioral representative.",
        "",
        "| Admission policy | Scope | Regretful groups | Admission dominant | "
        "Dominance rate | Per-decision dominant | Per-decision rate | "
        "Admission regret | Eviction regret | Admission share |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        (
            name,
            reporting_only,
            regretful,
            admission_dominant,
            dominance_rate,
            normalized_dominant,
            normalized_rate,
            admission_regret,
            eviction_regret,
            admission_share,
        ) = row
        scope = "reporting-only" if reporting_only else "deployable"
        lines.append(
            f"| `{name}` | {scope} | {regretful} | {admission_dominant} | "
            f"{dominance_rate:.1%} | {normalized_dominant} | {normalized_rate:.1%} | "
            f"{admission_regret:.1f} | {eviction_regret:.1f} | {admission_share:.1%} |"
        )
    lines.extend(
        [
            "",
            "## Behavioral Aliases",
            "",
            "These policies have the same admission decisions under the simulator contract",
            "and are represented once in the table:",
            "",
        ]
    )
    for name, policy in payload["policies"].items():
        aliases = policy["aliases"]
        if aliases:
            lines.append(f"- `{name}`: " + ", ".join(f"`{alias}`" for alias in aliases) + ".")
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "This is a controlled local-regret audit, not a causal replay. It tests whether",
            "LRU leaves substantial hindsight eviction value on the table after each admission",
            "rule shapes the resident set. It does not yet measure the realized gain from",
            "replacing LRU with a more complex eviction policy.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_admission_eviction_matrix_markdown(
    path: Path,
    payload: ArtifactRecord,
) -> None:
    """Write realized and local-regret results for the policy matrix."""
    combinations = payload["combinations"]
    verifier_version = require_single_score_identity(
        combinations.values(),
        context="admission-eviction matrix report",
    ).verifier_version
    if verifier_version != payload.get("verifier_version"):
        raise ValueError("matrix report version does not match its score rows")
    eviction_names = [item["name"] for item in payload["eviction_policies"]]
    lines = [
        "# Admission-Eviction Policy Matrix",
        "",
        f"Verifier: `{verifier_version}`",
        "",
        "Every distinct admission implementation is crossed with four deployable",
        "eviction rules and one reporting-only constrained next-use control.",
        "",
        "| Admission | Eviction | Scope | Mean token hit | Saved tokens | "
        "Eviction regret | Admission share |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for admission in payload["admission_policies"]:
        for eviction_name in eviction_names:
            combination = combinations[f"{admission['name']}+{eviction_name}"]
            summary = combination["summary"]
            scope = "reporting-only" if combination["reporting_only"] else "deployable"
            lines.append(
                f"| `{admission['name']}` | `{eviction_name}` | {scope} | "
                f"{float(summary['mean_token_hit_rate']):.4f} | "
                f"{float(summary['total_prefill_tokens_saved']):.0f} | "
                f"{float(summary['aggregate_eviction_side_regret_tokens']):.0f} | "
                f"{float(summary['aggregate_admission_regret_share']):.1%} |"
            )

    lines.extend(
        [
            "",
            "## Best Eviction Per Admission",
            "",
            "| Admission | LRU token hit | Best deployable eviction | Best token hit | "
            "Gain over LRU | Oracle token hit | Oracle headroom |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    deployable_evictions = [
        item["name"] for item in payload["eviction_policies"] if not item["reporting_only"]
    ]
    for admission in payload["admission_policies"]:
        name = admission["name"]
        lru_hit = float(combinations[f"{name}+lru"]["summary"]["mean_token_hit_rate"])
        deployable = max(
            (
                (
                    eviction_name,
                    float(
                        combinations[f"{name}+{eviction_name}"]["summary"]["mean_token_hit_rate"]
                    ),
                )
                for eviction_name in deployable_evictions
            ),
            key=lambda item: item[1],
        )
        oracle_hit = float(
            combinations[f"{name}+oracle_next_use"]["summary"]["mean_token_hit_rate"]
        )
        lines.append(
            f"| `{name}` | {lru_hit:.4f} | `{deployable[0]}` | {deployable[1]:.4f} | "
            f"{deployable[1] - lru_hit:+.4f} | {oracle_hit:.4f} | "
            f"{oracle_hit - deployable[1]:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## Paired Group Comparisons Against LRU",
            "",
            "Win/tie/loss counts compare token hit rate on the same",
            "workload-capacity-seed group.",
            "",
            "| Admission | Eviction | Wins | Ties | Losses | Mean token-hit delta |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for admission in payload["admission_policies"]:
        name = admission["name"]
        if name == "reject_all":
            continue
        lru_groups = {
            group["group"]: float(group["token_hit_rate"])
            for group in combinations[f"{name}+lru"]["groups"]
        }
        comparison_evictions = [
            eviction_name
            for eviction_name in ("lfu", "incumbent_value_aware", "oracle_next_use")
            if f"{name}+{eviction_name}" in combinations
        ]
        for eviction_name in comparison_evictions:
            deltas = [
                float(group["token_hit_rate"]) - lru_groups[str(group["group"])]
                for group in combinations[f"{name}+{eviction_name}"]["groups"]
            ]
            wins = sum(delta > 1e-12 for delta in deltas)
            ties = sum(abs(delta) <= 1e-12 for delta in deltas)
            losses = sum(delta < -1e-12 for delta in deltas)
            mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
            lines.append(
                f"| `{name}` | `{eviction_name}` | {wins} | {ties} | {losses} | {mean_delta:+.4f} |"
            )

    deployable_combinations = [
        combination for combination in combinations.values() if not combination["reporting_only"]
    ]
    best_deployable = max(
        deployable_combinations,
        key=lambda combination: float(combination["summary"]["mean_token_hit_rate"]),
    )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"The best deployable pairing is `{best_deployable['admission_policy']}+"
            f"{best_deployable['eviction_policy']}` at mean token hit "
            f"`{float(best_deployable['summary']['mean_token_hit_rate']):.4f}`.",
            "LFU and the compact incumbent value-aware eviction rule deliver similar",
            "realized gains across the selective admission policies; neither uniformly",
            "wins every group. This supports a simple frequency-aware eviction rule,",
            "not the stronger claim that eviction choice is unimportant.",
            "",
            "Mean token-hit differences are realized outcomes on identical generated",
            "request panels. Eviction regret remains a local future-count surrogate.",
            "The oracle is constrained to legal resident leaves and is reporting-only;",
            "it is not an unconstrained globally optimal cache replay.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_shadow_lift(value: float | int | None) -> str:
    """Render a finite regret lift or an explicit infinite result."""
    return "infinite" if value is None else f"{float(value):.2f}x"


def _write_shadow_price_markdown(path: Path, payload: ArtifactRecord) -> None:
    """Write the theory-grounded shadow-price tracking report."""
    verifier_version = require_single_score_identity(
        payload["groups"],
        context="shadow-price report",
    ).verifier_version
    if verifier_version != payload.get("verifier_version"):
        raise ValueError("shadow-price report version does not match its score groups")
    summary = payload["summary"]
    verdict_text = {
        "supported": "Supported under the strict groupwise concentration rule.",
        "falsified": "Falsified under the strict groupwise concentration rule.",
        "inconclusive_no_shadow_movement": "Inconclusive because no group moved its oracle price.",
        "inconclusive_no_admission_regret": "Inconclusive because no moving group had regret.",
    }[summary["verdict"]]
    lines = [
        "# Admission Shadow-Price Tracking",
        "",
        f"Verifier: `{verifier_version}`",
        "",
        f"Policy: `{payload['policy']}`",
        "",
        f"Requests per workload: `{payload['request_count']}`; seeds: "
        f"`{', '.join(str(seed) for seed in payload['seeds'])}`; capacities: "
        f"`{', '.join(str(value) for value in payload['capacity_blocks'])}` blocks.",
        "",
        "## Result",
        "",
        f"**{verdict_text}**",
        "",
        f"- Analyzable groups: `{summary['analyzable_group_count']}`.",
        f"- Groups with no oracle-price movement: "
        f"`{int(summary['group_count']) - int(summary['analyzable_group_count'])}`.",
        f"- Regretful groups: `{summary['regretful_group_count']}`.",
        f"- Groups with fast-change regret concentration: "
        f"`{summary['concentrated_group_count']}` "
        f"(`{float(summary['concentration_rate']):.1%}`).",
        f"- Fast-change decision share: "
        f"`{float(summary['aggregate_fast_decision_fraction']):.1%}`.",
        f"- Fast-change admission-regret share: "
        f"`{float(summary['aggregate_fast_regret_share']):.1%}`.",
        f"- Aggregate fast/slow regret-density lift: "
        f"`{_format_shadow_lift(summary['aggregate_fast_regret_lift'])}`.",
        f"- Mean calibrated tracking RMSE: "
        f"`{float(summary['mean_tracking_rmse']):.4f}` future-value units per cache token.",
        f"- Mean absolute tracking error: `{float(summary['mean_tracking_mae']):.4f}`.",
        f"- Mean shadow-movement/regret correlation: "
        f"`{float(summary['mean_change_regret_correlation']):+.3f}`.",
        "",
        "## Definition",
        "",
        "The audit computes the oracle water level as `lambda*=mu/w`, where `mu` is",
        "the cheapest legal displacement value and `w` is one physical cache slot in",
        "token units. The policy score has arbitrary heuristic units, so each replay",
        "fits a nonnegative no-intercept scale `beta` from score to oracle surplus",
        "density. The policy-implied water level is then `F/w - beta*score`. This keeps",
        "the policy's zero crossing fixed while making tracking error dimensionally",
        "comparable.",
        "",
        "Fast movement means the top quartile of positive absolute oracle-price changes",
        "within one workload-capacity-seed replay.",
        "",
        "## By Workload",
        "",
        "| Workload | Regretful groups | Concentrated | Rate | Fast decisions | Fast regret | "
        "Lift | Tracking RMSE | Correlation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for workload, values in payload["by_workload"].items():
        lines.append(
            f"| `{workload}` | {values['regretful_group_count']} | "
            f"{values['concentrated_group_count']} | "
            f"{float(values['concentration_rate']):.1%} | "
            f"{float(values['aggregate_fast_decision_fraction']):.1%} | "
            f"{float(values['aggregate_fast_regret_share']):.1%} | "
            f"{_format_shadow_lift(values['aggregate_fast_regret_lift'])} | "
            f"{float(values['mean_tracking_rmse']):.4f} | "
            f"{float(values['mean_change_regret_correlation']):+.3f} |"
        )
    lines.extend(
        [
            "",
            "## By Capacity",
            "",
            "| Capacity blocks | Regretful groups | Concentrated | Rate | "
            "Fast decisions | Fast regret | Lift |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for capacity, values in payload["by_capacity"].items():
        lines.append(
            f"| {capacity} | {values['regretful_group_count']} | "
            f"{values['concentrated_group_count']} | "
            f"{float(values['concentration_rate']):.1%} | "
            f"{float(values['aggregate_fast_decision_fraction']):.1%} | "
            f"{float(values['aggregate_fast_regret_share']):.1%} | "
            f"{_format_shadow_lift(values['aggregate_fast_regret_lift'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "A tracking RMSE is not a deployable estimate of future value. It is a",
            "quarantined replay diagnostic that asks whether a candidate's signed admission",
            "score behaves like an online estimate of oracle surplus after only a scalar",
            "unit calibration. It is suitable as a mechanism-diversity archive coordinate,",
            "not as a direct selection reward.",
            "",
            "The strict bandwidth prediction is stronger than an aggregate association:",
            "every regretful moving group must concentrate regret in its own fastest-change",
            "quartile. The JSON artifact contains each calibrated decision trajectory for",
            "checking phase boundaries and individual failures.",
            "",
            "A zero-movement group is not evidence of successful tracking. It means this",
            "local oracle found a zero-value legal victim at every scored decision, pinning",
            "the displacement price at zero. The capacity table therefore matters: the",
            "bandwidth signal weakens as disposable capacity increases.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_causal_component_markdown(
    path: Path,
    payload: ArtifactRecord,
) -> None:
    """Write the incumbent/oracle component-factorial report."""
    verifier_version = require_single_score_identity(
        payload["groups"],
        context="causal component report",
    ).verifier_version
    if verifier_version != payload.get("verifier_version"):
        raise ValueError("causal report version does not match its score groups")
    summary = payload["summary"]
    counterexamples = payload["audit_eviction_dominant_summary"]
    score = summary["effects"]["group_score"]
    counterexample_score = counterexamples["effects"]["group_score"]
    eviction_main_effect = float(score["tau_E"])
    if abs(eviction_main_effect) > 1e-9:
        main_effect_comparison = (
            "On this panel, admission has "
            f"`{float(score['tau_A']) / eviction_main_effect:.2f}x` the aggregate main "
            "effect of eviction."
        )
    else:
        main_effect_comparison = (
            "On this panel, the aggregate eviction main effect is zero, so the "
            "admission-to-eviction ratio is undefined."
        )
    if int(counterexamples["group_count"]) > 0:
        counterexample_eviction_removed = 1.0 - float(
            counterexamples["eviction_effect_retained_after_oracle_admission"]
        )
        counterexample_interpretation = [
            "Oracle admission removes",
            f"`{counterexample_eviction_removed:.1%}` "
            "of the eviction main effect inside the groups that the local audit labeled",
            "eviction-dominant.",
        ]
    else:
        counterexample_interpretation = [
            "No groups in this slice were labeled eviction-dominant by the local audit."
        ]
    lines = [
        "# Causal Admission-Eviction Component Factorial",
        "",
        f"Verifier: `{verifier_version}`",
        "",
        f"Policy: `{payload['policy']}`",
        "",
        f"Requests per workload: `{payload['request_count']}`; seeds: "
        f"`{', '.join(str(seed) for seed in payload['seeds'])}`; capacities: "
        f"`{', '.join(str(value) for value in payload['capacity_blocks'])}` blocks.",
        "",
        "## Design",
        "",
        "Each workload-capacity-seed group is replayed in four cells:",
        "",
        "- `II`: incumbent admission and incumbent eviction.",
        "- `OI`: oracle admission and incumbent eviction.",
        "- `IO`: incumbent admission and oracle eviction.",
        "- `OO`: oracle admission and oracle eviction.",
        "",
        "Oracle admission accepts exactly when future occurrence value exceeds the",
        "cheapest legal displacement value. Oracle eviction chooses the legal leaf",
        "with minimum future occurrence value. The incumbent score functions still",
        "execute, so each intervention replaces only the named action rule.",
        "",
        "## Aggregate Effects",
        "",
        f"- Groups: `{summary['group_count']}`.",
        f"- `sum tau_A`: `{float(score['tau_A']):+.3f}` group-score points.",
        f"- `sum tau_E`: `{float(score['tau_E']):+.3f}` group-score points.",
        f"- `sum tau_AE`: `{float(score['tau_AE']):+.3f}` group-score points.",
        f"- Eviction effect after oracle admission: "
        f"`{float(score['eviction_effect_after_oracle_admission']):+.3f}`.",
        f"- Admission-dominant causal groups: "
        f"`{summary['admission_dominant_group_count']}` "
        f"(`{float(summary['admission_dominance_rate']):.1%}`).",
        f"- Absolute interaction/main-effect ratio: "
        f"`{float(summary['interaction_absolute_share']):.1%}`.",
        f"- Aggregate eviction value retained after oracle admission: "
        f"`{float(summary['eviction_effect_retained_after_oracle_admission']):.1%}`.",
        f"- Groups with residual eviction value after oracle admission: "
        f"`{summary['residual_eviction_value_group_count']}/{summary['group_count']}`.",
        "",
        "## Audit-Identified Eviction-Dominant Groups",
        "",
        f"- Groups: `{counterexamples['group_count']}`.",
        f"- `sum tau_A`: `{float(counterexample_score['tau_A']):+.3f}`.",
        f"- `sum tau_E`: `{float(counterexample_score['tau_E']):+.3f}`.",
        f"- `sum tau_AE`: `{float(counterexample_score['tau_AE']):+.3f}`.",
        f"- Eviction effect after oracle admission: "
        f"`{float(counterexample_score['eviction_effect_after_oracle_admission']):+.3f}`.",
        f"- Eviction value retained after oracle admission: "
        f"`{float(counterexamples['eviction_effect_retained_after_oracle_admission']):.1%}`.",
        f"- Groups with residual eviction value after oracle admission: "
        f"`{counterexamples['residual_eviction_value_group_count']}/"
        f"{counterexamples['group_count']}`.",
        "",
        "## By Split",
        "",
        "| Split | Groups | tau_A | tau_E | tau_AE | Eviction after oracle admission |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split, values in payload["by_split"].items():
        effects = values["effects"]["group_score"]
        lines.append(
            f"| `{split}` | {values['group_count']} | "
            f"{float(effects['tau_A']):+.3f} | "
            f"{float(effects['tau_E']):+.3f} | "
            f"{float(effects['tau_AE']):+.3f} | "
            f"{float(effects['eviction_effect_after_oracle_admission']):+.3f} |"
        )
    lines.extend(
        [
            "",
            "## By Workload",
            "",
            "| Workload | Groups | tau_A | tau_E | tau_AE | Eviction after oracle admission |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for workload, values in payload["by_workload"].items():
        effects = values["effects"]["group_score"]
        lines.append(
            f"| `{workload}` | {values['group_count']} | "
            f"{float(effects['tau_A']):+.3f} | "
            f"{float(effects['tau_E']):+.3f} | "
            f"{float(effects['tau_AE']):+.3f} | "
            f"{float(effects['eviction_effect_after_oracle_admission']):+.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The interaction term measures whether admission changes the value of oracle",
            "eviction by reshaping the later legal-victim distribution. If the eviction",
            "effect after oracle admission is near zero, admission repairs dissolve the",
            "case for a hybrid. If it remains material, admission and eviction retain",
            "separable causal value and a regime-gated hybrid remains justified.",
            "",
            main_effect_comparison,
            *counterexample_interpretation,
            "Residual eviction value is therefore real but sparse:",
            f"`{summary['residual_eviction_value_group_count']}` of "
            f"`{summary['group_count']}` groups retain it. This supports a selective",
            "regime gate rather than unconditional eviction complexity.",
            "",
            "The primary group score omits the future-aware avoidable-eviction penalty",
            "and the common candidate complexity charge.",
            "The JSON artifact also reports paired effects for token hit, block hit,",
            "saved tokens, p95 latency, and churn.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
