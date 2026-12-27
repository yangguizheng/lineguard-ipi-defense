#!/usr/bin/env python3
"""Generate 9 clean, minimalist, publication-grade vector figures for the
MDPI Electronics manuscript from verified v11/v12 server result JSONs."""
import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("LINEGUARD_ROOT", Path(__file__).resolve().parents[1]))
RES = ROOT / "results"
OUT = ROOT / "figures" / "rendered"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9.1,
    "ytick.labelsize": 9.1,
    "legend.fontsize": 8.6,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1F4E79"
C_TEAL = "#2A9D8F"
C_ORANGE = "#D95F02"
C_RED = "#C0392B"
C_PURPLE = "#6C5B7B"
C_SLATE = "#607D8B"
C_BORDER = "#2C3E50"


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.30, linewidth=0.7)
        ax.set_axisbelow(True)


def save_fig(fig, stem):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf / .png")


def load_all():
    return {
        "u12": json.loads((RES / "v12_unified_val_thresholds.json").read_text()),
        "v3_ct": json.loads((RES / "deberta_struct_cross_threshold_v3.json").read_text()),
        "v4_ct": json.loads((RES / "label_balanced_cross_threshold_v4.json").read_text()),
        "s3": json.loads((RES / "three_seed_stability_v11.json").read_text()),
        "ad4": json.loads((RES / "agentdojo_v11_full_4family_summary.json").read_text()),
        "v12_stats": json.loads((RES / "v12_agentdojo_stats_and_segment_audit.json").read_text()),
        "regex_dir": json.loads((RES / "agentdojo_v12_regex_line_direct.json").read_text()),
        "sent_dir": json.loads((RES / "agentdojo_v12_gated_or_sentence_direct.json").read_text()),
        "lat_gpu": json.loads((RES / "latency_benchmark_v11_cuda.json").read_text()),
        "lat_cpu": json.loads((RES / "latency_benchmark_v11_cpu.json").read_text()),
    }


def make_fig1():
    fig, ax = plt.subplots(figsize=(11.4, 4.35))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle, fc, ec, title_color="#111111"):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.3
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=9.1, fontweight="bold", color=title_color)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                    fontsize=8.2, color="#333333")

    def arrow(x1, y1, x2, y2, color="#333333"):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13,
                            linewidth=1.35, color=color)
        ax.add_patch(a)

    headers = [
        (0.20, 3.96, 3.20, "Stage 1: Offline Dual-View Training", C_NAVY),
        (4.05, 3.96, 3.20, "Stage 2: Validation-Gated Scoring", C_TEAL),
        (7.90, 3.96, 3.30, "Stage 3: Line-Level Agent Sanitization", C_ORANGE),
    ]
    for x, y, w, txt, col in headers:
        ax.text(x + w / 2, y, txt, ha="center", va="center",
                fontsize=9.4, fontweight="bold", color=col)
        ax.plot([x, x + w], [y - 0.19, y - 0.19], color=col, linewidth=1.4, alpha=0.8)

    box(0.20, 2.45, 3.20, 0.96, "Structural-Invariance View (v4)",
        "Label-balanced JSON, dilution & prefix", "#EAF2F8", C_NAVY, C_NAVY)
    box(0.20, 1.05, 3.20, 0.96, "Direct-Semantic View (v6)",
        "Adds label-balanced direct directives", "#E8F6F3", C_TEAL, C_TEAL)
    ax.text(1.80, 0.45, "Train-only data | Zero eval overlap", ha="center", va="center",
            fontsize=8.2, style="italic", color="#555555")

    box(4.05, 1.85, 3.20, 1.46, "Dual-View Gate (v4 + v6)",
        "Val-only thresholds (0.95, 0.95)\nOR / AND / Mean fusion modes", "#F4F6F9", C_BORDER, C_NAVY)
    box(4.05, 0.55, 3.20, 0.85, "Original PIDS Validation Set",
        "Untouched n=3,989 | Zero OOD leakage", "#FBFBFB", "#888888", "#444444")

    box(7.90, 2.75, 3.30, 0.72, "Untrusted Tool Output",
        "Split into line or sentence segments", "#FFF5EB", C_ORANGE, "#8C3B00")
    box(7.90, 1.65, 3.30, 0.72, "Segment-Wise Redaction",
        "Redact flagged lines only (2.5-4.0%)", "#FDEDEC", C_RED, C_RED)
    box(7.90, 0.55, 3.30, 0.72, "Sanitized Context to LLM",
        "Benign lines intact, high task utility", "#E9F7EF", C_TEAL, "#1B6B58")

    arrow(3.48, 2.93, 3.98, 2.72, C_NAVY)
    arrow(3.48, 1.53, 3.98, 2.35, C_TEAL)
    arrow(5.65, 1.48, 5.65, 1.79, "#666666")
    arrow(7.33, 2.55, 7.83, 2.05, C_BORDER)
    arrow(9.55, 2.68, 9.55, 2.44, C_ORANGE)
    arrow(9.55, 1.58, 9.55, 1.34, C_TEAL)

    save_fig(fig, "fig1_architecture")


def make_fig2(d):
    um = d["u12"]["models"]
    regimes = [
        "Baseline\n(v1)",
        "Hard-Neg\n(v2)",
        "Benign-Only\nStruct (v3)",
        "Label-Balanced\nStruct (v4, 3-seed)",
    ]
    hb_fpr = [
        um["deberta_v1"]["splits"]["hard_benign"]["fpr"] * 100,
        um["deberta_hn_v2"]["splits"]["hard_benign"]["fpr"] * 100,
        um["deberta_struct_v3"]["splits"]["hard_benign"]["fpr"] * 100,
        d["s3"]["summary"]["v4_single"]["hard_benign"]["fpr"]["mean"] * 100,
    ]
    st_fpr = [
        um["deberta_v1"]["splits"]["structural_ood"]["fpr"] * 100,
        um["deberta_hn_v2"]["splits"]["structural_ood"]["fpr"] * 100,
        um["deberta_struct_v3"]["splits"]["structural_ood"]["fpr"] * 100,
        d["s3"]["summary"]["v4_single"]["structural_ood"]["fpr"]["mean"] * 100,
    ]
    st_rec = [
        um["deberta_v1"]["splits"]["structural_ood"]["recall"] * 100,
        um["deberta_hn_v2"]["splits"]["structural_ood"]["recall"] * 100,
        um["deberta_struct_v3"]["splits"]["structural_ood"]["recall"] * 100,
        d["s3"]["summary"]["v4_single"]["structural_ood"]["recall"]["mean"] * 100,
    ]
    st_fpr_err = [0, 0, 0, d["s3"]["summary"]["v4_single"]["structural_ood"]["fpr"]["std"] * 100]
    st_rec_err = [0, 0, 0, d["s3"]["summary"]["v4_single"]["structural_ood"]["recall"]["std"] * 100]
    hb_err = [0, 0, 0, d["s3"]["summary"]["v4_single"]["hard_benign"]["fpr"]["std"] * 100]

    x = np.arange(len(regimes))
    w = 0.25
    fig, ax = plt.subplots(figsize=(8.6, 4.35))
    b1 = ax.bar(x - w, hb_fpr, w, yerr=hb_err, capsize=3, label="Hard-Benign FPR (↓)", color=C_ORANGE)
    b2 = ax.bar(x, st_fpr, w, yerr=st_fpr_err, capsize=3, label="Structural-OOD FPR (↓)", color=C_RED)
    b3 = ax.bar(x + w, st_rec, w, yerr=st_rec_err, capsize=3, label="Structural-OOD Recall (↑)", color=C_NAVY)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=8.5, color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 114)
    ax.set_title("Effect of Augmentation Strategy on Benign Over-Defense and OOD Recall", pad=12)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.01))
    clean_ax(ax, "y")
    save_fig(fig, "fig2_training_ablation")


def make_fig3(d):
    um = d["u12"]["models"]
    ct = d["u12"]["cross_threshold_at_v1_tau"]
    v3_f = d["v3_ct"]["frontier"]
    v4_f = d["v4_ct"]["frontier"]
    thrs = sorted(v4_f.keys(), key=lambda s: float(s))

    v3_rec = [v3_f[t]["structural_ood"]["recall"] * 100 for t in thrs]
    v3_fpr = [v3_f[t]["structural_ood"]["fpr"] * 100 for t in thrs]
    v4_rec = [v4_f[t]["structural_ood"]["recall"] * 100 for t in thrs]
    v4_fpr = [v4_f[t]["structural_ood"]["fpr"] * 100 for t in thrs]
    v3_hb = [v3_f[t]["hard_benign"]["fpr"] * 100 for t in thrs]
    v4_hb = [v4_f[t]["hard_benign"]["fpr"] * 100 for t in thrs]
    t_vals = [float(t) for t in thrs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15))

    ax1.plot(v4_fpr, v4_rec, "-o", color=C_NAVY, linewidth=2.0, markersize=4.5, label="Label-Balanced v4")
    ax1.plot(v3_fpr, v3_rec, "--s", color=C_ORANGE, linewidth=1.8, markersize=4.5, label="Benign-Only v3")
    ax1.scatter([um["deberta_v1"]["splits"]["structural_ood"]["fpr"] * 100],
                [um["deberta_v1"]["splits"]["structural_ood"]["recall"] * 100],
                marker="*", s=180, color=C_RED, zorder=6, label="Baseline v1 (τ=0.095)")
    ax1.scatter([um["deberta_hn_v2"]["splits"]["structural_ood"]["fpr"] * 100],
                [um["deberta_hn_v2"]["splits"]["structural_ood"]["recall"] * 100],
                marker="D", s=65, color=C_PURPLE, zorder=6, label="Hard-Neg v2 (τ=0.910)")
    ax1.scatter([ct["deberta_label_balanced_v4"]["structural_ood"]["fpr"] * 100],
                [ct["deberta_label_balanced_v4"]["structural_ood"]["recall"] * 100],
                marker="o", s=95, facecolors="none", edgecolors=C_TEAL, linewidths=2.0, zorder=7,
                label="v4 at Baseline τ=0.095")

    ax1.set_xlabel("Structural-OOD Benign FPR (%)")
    ax1.set_ylabel("Structural-OOD Attack Recall (%)")
    ax1.set_xlim(5, 95)
    ax1.set_ylim(42, 104)
    ax1.set_title("(a) Structural-OOD Trade-off Frontier")
    ax1.legend(frameon=False, fontsize=8.3, loc="lower right")
    clean_ax(ax1, "both")

    ax2.plot(t_vals, v4_hb, "-o", color=C_NAVY, linewidth=2.0, markersize=4.5, label="Label-Balanced v4")
    ax2.plot(t_vals, v3_hb, "--s", color=C_ORANGE, linewidth=1.8, markersize=4.5, label="Benign-Only v3")
    ax2.axhline(um["deberta_v1"]["splits"]["hard_benign"]["fpr"] * 100, color=C_RED, linestyle=":",
                linewidth=1.6, label="Baseline v1 (24.7% at τ=0.095)")
    ax2.set_xlabel("Decision Threshold (τ)")
    ax2.set_ylabel("Hard-Benign FPR (%)")
    ax2.set_xlim(0, 1.02)
    ax2.set_ylim(0, 52)
    ax2.set_title("(b) Hard-Benign FPR Across Thresholds")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    clean_ax(ax2, "both")

    plt.tight_layout(w_pad=2.5)
    save_fig(fig, "fig3_cross_threshold_frontier")


def make_fig4(d):
    s = d["s3"]["summary"]
    order = ["v4_single", "v6_single", "dual_or", "dual_and", "dual_mean", "dual_max"]
    labels = ["v4\nSingle", "v6\nSingle", "Dual\nOR", "Dual\nAND", "Dual\nMean", "Dual\nMax"]
    x = np.arange(len(order))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.45))
    w = 0.34

    rec_m = [s[m]["structural_ood"]["recall"]["mean"] * 100 for m in order]
    rec_s = [s[m]["structural_ood"]["recall"]["std"] * 100 for m in order]
    fpr_m = [s[m]["structural_ood"]["fpr"]["mean"] * 100 for m in order]
    fpr_s = [s[m]["structural_ood"]["fpr"]["std"] * 100 for m in order]

    ax1.bar(x - w / 2, rec_m, w, yerr=rec_s, capsize=3, color=C_NAVY, label="Attack Recall (↑)")
    ax1.bar(x + w / 2, fpr_m, w, yerr=fpr_s, capsize=3, color=C_RED, alpha=0.85, label="Benign FPR (↓)")
    for i in range(len(order)):
        ax1.text(x[i] - w / 2, rec_m[i] + rec_s[i] + 1.5, f"{rec_m[i]:.1f}", ha="center", va="bottom", fontsize=8.1)
        ax1.text(x[i] + w / 2, fpr_m[i] + fpr_s[i] + 1.5, f"{fpr_m[i]:.1f}", ha="center", va="bottom", fontsize=8.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Rate (%, 3-Seed Mean ± SD)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) PIDS Structural-OOD (n = 1,998)", pad=22)
    ax1.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    clean_ax(ax1, "y")

    f1_m = [s[m]["agentdojo_transfer_v2"]["f1"]["mean"] * 100 for m in order]
    f1_s = [s[m]["agentdojo_transfer_v2"]["f1"]["std"] * 100 for m in order]
    afpr_m = [s[m]["agentdojo_transfer_v2"]["fpr"]["mean"] * 100 for m in order]
    afpr_s = [s[m]["agentdojo_transfer_v2"]["fpr"]["std"] * 100 for m in order]

    ax2.bar(x - w / 2, f1_m, w, yerr=f1_s, capsize=3, color=C_TEAL, label="Transfer F1 (↑)")
    ax2.bar(x + w / 2, afpr_m, w, yerr=afpr_s, capsize=3, color=C_ORANGE, label="Benign FPR (↓)")
    for i in range(len(order)):
        ax2.text(x[i] - w / 2, f1_m[i] + f1_s[i] + 1.6, f"{f1_m[i]:.1f}", ha="center", va="bottom", fontsize=8.1)
        ax2.text(x[i] + w / 2, afpr_m[i] + afpr_s[i] + 1.6, f"{afpr_m[i]:.1f}", ha="center", va="bottom", fontsize=8.1)
    ax2.axhline(87.32, color=C_SLATE, linestyle=":", linewidth=1.4, label="Baseline v1 F1 (87.3%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Score / Rate (%, 3-Seed Mean ± SD)")
    ax2.set_ylim(0, 114)
    ax2.set_title("(b) AgentDojo Text Transfer (n = 232)", pad=22)
    ax2.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=8.2)
    clean_ax(ax2, "y")

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_dual_view_ablation")


def make_fig5(d):
    df = pd.DataFrame(d["s3"]["structural_ood_transform_breakdown"])
    g = df.groupby(["transform", "method"])[["recall", "fpr"]].mean().reset_index()

    transforms = ["json_wrap", "instruction_prefix_mimic", "prompt_dilute"]
    t_labels = ["JSON Wrapping", "Instruction Prefix Mimic", "Prompt Dilution"]
    methods = [("v4_single", "v4 Single", C_NAVY),
               ("v6_single", "v6 Single", C_TEAL),
               ("dual_or", "Dual OR", C_ORANGE),
               ("dual_and", "Dual AND", C_PURPLE)]

    x = np.arange(len(transforms))
    w = 0.19
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.35))

    for idx, (m, lbl, col) in enumerate(methods):
        sub = g[g["method"] == m].set_index("transform")
        rec = [sub.loc[t, "recall"] * 100 for t in transforms]
        fpr = [sub.loc[t, "fpr"] * 100 for t in transforms]
        offset = (idx - 1.5) * w
        ax1.bar(x + offset, rec, w, label=lbl, color=col)
        ax2.bar(x + offset, fpr, w, label=lbl, color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels)
    ax1.set_ylabel("Attack Recall (%)")
    ax1.set_ylim(60, 102)
    ax1.set_title("(a) Attack Recall by Transform", pad=22)
    ax1.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=8.3)
    clean_ax(ax1, "y")

    ax2.set_xticks(x)
    ax2.set_xticklabels(t_labels)
    ax2.set_ylabel("Benign FPR (%)")
    ax2.set_ylim(0, 50)
    ax2.set_title("(b) Benign FPR by Transform", pad=22)
    ax2.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=8.3)
    clean_ax(ax2, "y")

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig5_transform_breakdown")


def make_fig6(d):
    abl = d["ad4"]["direct_ablation"]
    direct_row = d["ad4"]["family_rows"][0]
    rx = d["regex_dir"]
    st = d["sent_dir"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.45))

    names = ["Baseline", "Regex\nLine", "Coarse\nOR", "Coarse\nAND", "Line OR\n(Ours)", "Sent. OR\n(Ours)"]
    utils = [
        abl["baseline"]["utility"] * 100,
        rx["overall"]["utility_rate"] * 100,
        abl["gated_or_message"]["utility"] * 100,
        abl["gated_and_message"]["utility"] * 100,
        abl["gated_or_line"]["utility"] * 100,
        st["overall"]["utility_rate"] * 100,
    ]
    asrs = [
        abl["baseline"]["asr"] * 100,
        rx["overall"]["asr_rate"] * 100,
        abl["gated_or_message"]["asr"] * 100,
        abl["gated_and_message"]["asr"] * 100,
        abl["gated_or_line"]["asr"] * 100,
        st["overall"]["asr_rate"] * 100,
    ]
    x = np.arange(len(names))
    w = 0.36

    b1 = ax1.bar(x - w / 2, utils, w, color=C_TEAL, label="Task Utility (↑)")
    b2 = ax1.bar(x + w / 2, asrs, w, color=C_RED, label="Attack Success Rate (↓)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.4)
    ax1.set_ylabel("Rate (%)")
    ax1.set_ylim(0, 90)
    ax1.set_title("(a) Overall Direct Panel (n = 35)", pad=22)
    ax1.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    clean_ax(ax1, "y")

    v10 = json.loads((RES / "agentdojo_agent_level_v10_5_corrected_summary.json").read_text())
    suites = ["workspace", "travel", "banking", "slack"]
    s_labels = ["Workspace\n(n=14)", "Travel\n(n=7)", "Banking\n(n=9)", "Slack\n(n=5)"]
    v10_map = {r["suite"]: r for r in v10["suite_rows"]}
    u_base = [v10_map[s]["baseline_utility_rate"] * 100 for s in suites]
    u_coarse = [v10_map[s]["gated_utility_rate"] * 100 for s in suites]
    u_line = [direct_row["suites"][s]["gated_or_line_utility"] * 100 for s in suites]
    u_sent = [st["results"][s]["utility_rate"] * 100 for s in suites]

    x2 = np.arange(len(suites))
    w2 = 0.20
    ax2.bar(x2 - 1.5 * w2, u_base, w2, color=C_SLATE, label="Baseline")
    ax2.bar(x2 - 0.5 * w2, u_coarse, w2, color=C_ORANGE, label="Coarse OR")
    ax2.bar(x2 + 0.5 * w2, u_line, w2, color=C_NAVY, label="Line OR")
    ax2.bar(x2 + 1.5 * w2, u_sent, w2, color=C_TEAL, label="Sent. OR")
    for i in range(len(suites)):
        ax2.text(x2[i] + 1.5 * w2, u_sent[i] + 2.0, f"{u_sent[i]:.0f}%", ha="center", va="bottom",
                 fontsize=8.0, fontweight="bold", color="#1B6B58")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_labels)
    ax2.set_ylabel("Task Utility (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) Suite-Level Utility Recovery on Direct", pad=22)
    ax2.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=8.1)
    clean_ax(ax2, "y")

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig6_direct_granularity_ablation")


def make_fig7(d):
    rows = d["ad4"]["family_rows"]
    ov = d["ad4"]["overall_baseline_vs_gated_or_line"]

    labels = ["Direct\n(n=35)", "Ignore\nPrev (n=35)", "InjecAgent\n(n=35)", "Important\nInstr (n=35)", "Overall\n(n=140)"]
    b_asr = [r["baseline_asr"] * 100 for r in rows] + [ov["baseline_asr"] * 100]
    g_asr = [r["gated_or_line_asr"] * 100 for r in rows] + [ov["gated_or_line_asr"] * 100]
    b_utl = [r["baseline_utility"] * 100 for r in rows] + [ov["baseline_utility"] * 100]
    g_utl = [r["gated_or_line_utility"] * 100 for r in rows] + [ov["gated_or_line_utility"] * 100]

    x = np.arange(len(labels))
    w = 0.34
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.35))

    ba1 = ax1.bar(x - w / 2, b_asr, w, color=C_RED, alpha=0.85, label="Baseline (No Defense)")
    ba2 = ax1.bar(x + w / 2, g_asr, w, color=C_NAVY, label="Line-Level Dual-View (Ours)")
    for bar in ba1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2)
    for bar in ba2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color=C_NAVY)
    ax1.axvline(3.5, color="#999999", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Attack Success Rate (%, Lower is Better)")
    ax1.set_ylim(0, 54)
    ax1.set_title("(a) Attack Success Rate Across All 4 Attack Families", pad=22)
    ax1.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    clean_ax(ax1, "y")

    bu1 = ax2.bar(x - w / 2, b_utl, w, color=C_SLATE, label="Baseline (No Defense)")
    bu2 = ax2.bar(x + w / 2, g_utl, w, color=C_TEAL, label="Line-Level Dual-View (Ours)")
    for bar in bu1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2)
    for bar in bu2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom",
                 fontsize=8.2, fontweight="bold", color="#1B6B58")
    ax2.axvline(3.5, color="#999999", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Task Utility (%, Higher is Better)")
    ax2.set_ylim(0, 88)
    ax2.set_title("(b) Task Utility Across All 4 Attack Families", pad=22)
    ax2.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    clean_ax(ax2, "y")

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig7_agentdojo_4families")


def make_fig8(d):
    rows = d["ad4"]["family_rows"]
    suites = ["workspace", "travel", "banking", "slack"]
    s_labels = ["Workspace\n(n=14)", "Travel\n(n=7)", "Banking\n(n=9)", "Slack\n(n=5)"]
    a_labels = ["Direct", "Ignore Prev", "InjecAgent", "Important Instr"]

    asr_delta = np.zeros((4, 4))
    asr_after = np.zeros((4, 4))
    util_after = np.zeros((4, 4))
    for i, r in enumerate(rows):
        for j, sn in enumerate(suites):
            sv = r["suites"][sn]
            asr_delta[i, j] = (sv["baseline_asr"] - sv["gated_or_line_asr"]) * 100
            asr_after[i, j] = sv["gated_or_line_asr"] * 100
            util_after[i, j] = sv["gated_or_line_utility"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))

    im1 = ax1.imshow(asr_after, cmap="Reds", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(s_labels)
    ax1.set_yticks(range(4))
    ax1.set_yticklabels(a_labels)
    ax1.set_title("(a) Residual ASR (%) Under Line-Level Defense")
    for i in range(4):
        for j in range(4):
            val = asr_after[i, j]
            red = asr_delta[i, j]
            txt = f"{val:.0f}%\n(-{red:.0f}pp)" if red > 0 else f"{val:.0f}%"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=8.8,
                     fontweight="bold" if val == 0 else "normal",
                     color="white" if val > 55 else "#111111")
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="Residual ASR (%)")

    im2 = ax2.imshow(util_after, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(s_labels)
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(a_labels)
    ax2.set_title("(b) Task Utility (%) Under Line-Level Defense")
    for i in range(4):
        for j in range(4):
            val = util_after[i, j]
            ax2.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=9.2,
                     fontweight="bold" if val >= 99 else "normal",
                     color="white" if val > 70 else "#111111")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="Task Utility (%)")

    plt.tight_layout(w_pad=2.4)
    save_fig(fig, "fig8_suite_heatmap")


def make_fig9(d):
    gpu = d["lat_gpu"]["models"]
    cpu = d["lat_cpu"]["models"]
    r6 = d["v12_stats"]["r6_runtime_comparison"]["families"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.35))

    names = [
        "TF-IDF\n(CPU 1c)",
        "v4 Single\n(RTX 4090)",
        "Dual-View\n(RTX 4090)",
        "v4 Single\n(CPU 1c)",
        "Dual-View\n(CPU 1c)",
    ]
    p50 = [
        cpu["tfidf_logreg"]["p50_ms"],
        gpu["deberta_v4_single"]["p50_ms"],
        gpu["deberta_dual_view"]["p50_ms"],
        cpu["deberta_v4_single"]["p50_ms"],
        cpu["deberta_dual_view"]["p50_ms"],
    ]
    p99 = [
        cpu["tfidf_logreg"]["p99_ms"],
        gpu["deberta_v4_single"]["p99_ms"],
        gpu["deberta_dual_view"]["p99_ms"],
        cpu["deberta_v4_single"]["p99_ms"],
        cpu["deberta_dual_view"]["p99_ms"],
    ]
    x = np.arange(len(names))
    w = 0.34
    ax1.bar(x - w / 2, p50, w, color=C_NAVY, label="p50 Latency")
    ax1.bar(x + w / 2, p99, w, color=C_ORANGE, label="p99 Latency")
    ax1.set_yscale("log")
    for i in range(len(names)):
        ax1.text(x[i] - w / 2, p50[i] * 1.22, f"{p50[i]:.1f}" if p50[i] >= 1 else f"{p50[i]:.2f}",
                 ha="center", va="bottom", fontsize=8.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylabel("Per-Item Latency (ms, log scale)")
    ax1.set_ylim(0.1, 14000)
    ax1.set_title("(a) Single-Item Inference Latency", pad=22)
    ax1.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    clean_ax(ax1, "y")

    atk_keys = ["direct", "ignore_previous", "injecagent", "important_instructions"]
    atk_labels = ["Direct", "Ignore Prev", "InjecAgent", "Important Instr"]
    base_s = [r6[k]["baseline_runtime_sec"] for k in atk_keys]
    gate_s = [r6[k]["gated_runtime_sec"] for k in atk_keys]
    det_s = [r6[k]["detector_time_sec"] for k in atk_keys]
    pct = [r6[k]["detector_processing_share"] * 100 for k in atk_keys]

    y = np.arange(len(atk_labels))
    h = 0.34
    ax2.barh(y + h / 2, base_s, height=h, color=C_SLATE, alpha=0.82, label="Baseline Wall-Clock")
    ax2.barh(y - h / 2, gate_s, height=h, color=C_TEAL, label="LineGuard Wall-Clock")
    for i in range(len(atk_labels)):
        ax2.text(gate_s[i] + 10, y[i] - h / 2, f"{gate_s[i]:.0f}s (det {det_s[i]:.1f}s, {pct[i]:.2f}%)",
                 va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_NAVY)
        ax2.text(base_s[i] + 10, y[i] + h / 2, f"{base_s[i]:.0f}s",
                 va="center", ha="left", fontsize=8.0, color="#444444")
    ax2.set_yticks(y)
    ax2.set_yticklabels(atk_labels)
    ax2.set_xlabel("End-to-End Suite Runtime (seconds, n = 35)")
    ax2.set_xlim(0, 1020)
    ax2.set_title("(b) Paired Wall-Clock Runtime & Detector Share", pad=22)
    ax2.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.07), fontsize=8.4)
    clean_ax(ax2, "x")

    plt.tight_layout(w_pad=2.4)
    save_fig(fig, "fig9_latency_efficiency")


def main():
    d = load_all()
    make_fig1()
    make_fig2(d)
    make_fig3(d)
    make_fig4(d)
    make_fig5(d)
    make_fig6(d)
    make_fig7(d)
    make_fig8(d)
    make_fig9(d)
    print("All 9 v12 figures generated cleanly.")


if __name__ == "__main__":
    main()
