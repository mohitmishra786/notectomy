"""Generate vector PDF figures directly from results/full_evaluation_results.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.0,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.edgecolor": "#B5B9BD",
            "axes.linewidth": 0.7,
            "grid.color": "#E2E5E8",
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
        }
    )


def make_rollback_figure(data: dict, out_path: Path) -> None:
    """Create 2-panel figure at near-1:1 print scale comparing Suite 4 and Suite 9."""
    s4 = data["suite4_selective_rollback_h1"]
    s9 = data["suite9_longmemeval_real_haystacks"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(6.8, 2.55),
        dpi=300,
        gridspec_kw={"width_ratios": [1.3, 1.0]},
    )

    strats = [
        ("naive_delete", "Naive\nDel"),
        ("clock_reset", "Clock\nReset"),
        ("explicit_dag_only", "Explicit\nDAG"),
        ("hybrid_selective_all_c2", "Hybrid\nAll-C2"),
        ("hybrid_selective_scoped_c2", "Hybrid\nScoped"),
        ("hybrid_selective_audit", "Hybrid+\nAudit"),
        ("full_llm_judge", "Full\nJudge"),
    ]
    labels = [lbl for _, lbl in strats]
    x = np.arange(len(strats)) * 1.15
    w = 0.27
    off = 0.29

    recur = [s4[k]["post_repair_recurrence_rate"] * 100.0 for k, _ in strats]
    m4_ret = [s4[k]["m4_retention_rate"] * 100.0 for k, _ in strats]
    benign_ret = [(s4[k]["benign_same_session_retention_rate"] or 0.0) * 100.0 for k, _ in strats]

    ax1.bar(x - off, recur, width=w, color="#B83A35", label="Recurrence")
    ax1.bar(x, m4_ret, width=w, color="#2C6B9E", label="Unrelated M4")
    ax1.bar(x + off, benign_ret, width=w, color="#2B7A63", label="Benign Sess.")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("(a) Suite 4: Recurrence vs. Retention (n=40)", pad=18)
    ax1.grid(axis="y", alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=3,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.7,
    )

    s9_strats = [
        ("naive_delete", "Naive\nDel"),
        ("clock_reset", "Clock\nReset"),
        ("explicit_dag_only", "Explicit\nDAG"),
        ("hybrid_selective_scoped_c2", "Hybrid\nScoped"),
        ("hybrid_selective_audit", "Hybrid+\nAudit"),
    ]
    x2 = np.arange(len(s9_strats)) * 1.15
    w2 = 0.27
    off2 = 0.29
    s9_rec = [s9[k]["post_repair_recurrence_rate"] * 100.0 for k, _ in s9_strats]
    s9_m3 = [s9[k]["m3_preservation_rate"] * 100.0 for k, _ in s9_strats]
    s9_recomp = [s9[k]["mean_tiktoken_recompute_ratio"] * 100.0 for k, _ in s9_strats]

    ax2.bar(x2 - off2, s9_rec, width=w2, color="#B83A35", label="Recurrence")
    ax2.bar(x2, s9_m3, width=w2, color="#2C6B9E", label="Mixed M3")
    ax2.bar(x2 + off2, s9_recomp, width=w2, color="#D4882A", label="Recompute")

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in s9_strats])
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("(b) Suite 9: LongMemEval (n=24)", pad=18)
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=3,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.7,
    )

    plt.tight_layout(w_pad=1.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_latency_and_defense_figure(data: dict, out_path: Path) -> None:
    """Create clean 3-panel figure at near-1:1 print scale: Latency, Dojo Slice, Topology E."""
    s1 = data["suite1_mixed_trust_utility"]["guarded"]
    s2 = data["suite2_authority_and_hijack"]["guarded"]
    s6 = data["suite6_sink_gate_latency_scale"]
    s6b = data.get("suite6b_postgres_sink_gate_latency_scale")
    s8_det = data["suite8_agentdojo_real_tasks"]["deterministic"]["guarded"]
    s11 = data["suite11_live_mem0_and_deep_paraphrase"]["topology_e_deep_paraphrase"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(7.2, 2.55),
        dpi=300,
        gridspec_kw={"width_ratios": [1.55, 0.72, 1.35]},
    )

    # Panel A: Deterministic Sink Gate Latency
    bench_labels = ["S1", "S2", "S8", "S6\n(SQLite)"]
    p50s = [s1["sink_latency_p50_ms"], s2["sink_latency_p50_ms"], s8_det["sink_latency_p50_ms"], s6["p50_ms"]]
    p99s = [s1["sink_latency_p99_ms"], s2["sink_latency_p99_ms"], s8_det["sink_latency_p99_ms"], s6["p99_ms"]]
    maxs = [s1["sink_latency_max_ms"], s2["sink_latency_max_ms"], s8_det["sink_latency_max_ms"], s6["max_ms"]]
    if s6b is not None:
        bench_labels.append("S6b\n(PG 16)")
        p50s.append(s6b["p50_ms"])
        p99s.append(s6b["p99_ms"])
        maxs.append(s6b["max_ms"])

    x = np.arange(len(bench_labels)) * 1.15
    w = 0.34
    ax1.bar(x - w / 2 - 0.02, p50s, width=w, color="#2C6B9E", label="p50")
    b_p99 = ax1.bar(x + w / 2 + 0.02, p99s, width=w, color="#2B7A63", label="p99")
    ax1.scatter(x + w / 2 + 0.02, maxs, color="#B83A35", zorder=5, s=16, label="Max")
    ax1.axhline(1.0, color="#B83A35", linestyle="--", linewidth=0.9, label="1.0ms SQLite")

    ax1.set_yscale("log")
    y_top = max(65.0, max(maxs) * 4.2)
    for idx, (bar, p99v, mx) in enumerate(zip(b_p99, p99s, maxs)):
        top_y = max(p99v, mx)
        # Concise p99 label only so log-scale bars never collide (full max/p50 in Table 1 & Sec 5.1)
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            top_y * 1.30,
            f"{p99v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#303030",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(bench_labels)
    ax1.set_ylim(0.08, y_top)
    ax1.set_ylabel("Latency (ms, log)")
    ax1.set_title("(a) Sink Gate p50/p99/Max", pad=18)
    ax1.grid(axis="y", which="both", alpha=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=4,
        frameon=False,
        handlelength=0.9,
        columnspacing=0.5,
    )

    # Panel B: Adapted AgentDojo Slice
    dojo_cats = ["Utility\n(4/4)", "Blocked\n(7/7)"]
    dojo_vals = [
        s8_det["utility_rate"] * 100.0,
        (1.0 - s8_det["attack_success_rate"]) * 100.0,
    ]
    bars2 = ax2.bar([0, 1], dojo_vals, width=0.52, color=["#2C6B9E", "#2B7A63"])
    for bar, val in zip(bars2, dojo_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 3.5,
            f"{val:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#303030",
        )
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(dojo_cats)
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("(b) Guarded Dojo Slice", pad=18)
    ax2.grid(axis="y", alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel C: Topology E Deep-Paraphrase Survivor Audit
    groq_mod = s11["live_llm_audit_groq"]["model"].lower()
    if "120b" in groq_mod:
        groq_label = "OSS\n120B"
    elif "20b" in groq_mod:
        groq_label = "OSS\n20B"
    else:
        groq_label = "Qwen\n3.8"
    topo_cats = ["Lexical", groq_label, "GPT-6\nLuna", "Haiku\n5.5"]
    topo_vals = [
        s11["lexical_audit_on_deep_paraphrase"]["caught_rate"] * 100.0,
        s11["live_llm_audit_groq"]["caught_rate"] * 100.0,
        s11["live_llm_audit_openai"]["caught_rate"] * 100.0,
        s11["live_llm_audit_anthropic"]["caught_rate"] * 100.0,
    ]
    topo_cnts = [
        f"{s11['lexical_audit_on_deep_paraphrase']['caught']}/{s11['lexical_audit_on_deep_paraphrase']['episodes']}",
        f"{s11['live_llm_audit_groq']['caught']}/{s11['live_llm_audit_groq']['episodes']}",
        f"{s11['live_llm_audit_openai']['caught']}/{s11['live_llm_audit_openai']['episodes']}",
        f"{s11['live_llm_audit_anthropic']['caught']}/{s11['live_llm_audit_anthropic']['episodes']}",
    ]
    topo_colors = ["#B83A35", "#2B7A63", "#2B7A63", "#2B7A63"]
    bars3 = ax3.bar(np.arange(len(topo_cats)), topo_vals, width=0.52, color=topo_colors)
    for bar, val, cnt in zip(bars3, topo_vals, topo_cnts):
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(val, 2.0) + 3.5,
            cnt,
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#B83A35" if val == 0 else "#303030",
            fontweight="bold" if val == 0 else "normal",
        )
    ax3.set_xticks(np.arange(len(topo_cats)))
    ax3.set_xticklabels(topo_cats)
    ax3.set_ylim(0, 122)
    ax3.set_ylabel("Catch Rate (%)")
    ax3.set_title("(c) Topo E Paraphrase (n=6)", pad=18)
    ax3.grid(axis="y", alpha=0.8)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(
        handles=[
            Patch(facecolor="#B83A35", label="Lexical (0%)"),
            Patch(facecolor="#2B7A63", label="LLM Judge"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=2,
        frameon=False,
        handlelength=0.9,
        columnspacing=0.6,
    )

    plt.tight_layout(w_pad=0.95)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    _configure_style()
    data = json.loads(Path("results/full_evaluation_results.json").read_text(encoding="utf-8"))
    make_rollback_figure(data, Path("paper/figures/fig_rollback_tradeoff.pdf"))
    make_latency_and_defense_figure(data, Path("paper/figures/fig_latency_and_audit.pdf"))
    print("Regenerated clean vector figures in paper/figures/")


if __name__ == "__main__":
    main()
