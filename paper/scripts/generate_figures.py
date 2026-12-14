#!/usr/bin/env python3
"""Generate publication-grade vector figures (PDF + 300-DPI PNG) for the MM-TTCL paper.

All numbers are sourced strictly from verified offline scoring JSONs and reports in docs/results/.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean NeurIPS / ICML publication styling (Okabe-Ito colorblind-safe palette)
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_VERM = "#D55E00"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#666666"
C_DARK = "#222222"


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1_phase_transition() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))
    fig.subplots_adjust(wspace=0.26)

    # Panel (a): Blind Test-Time Scaling Sign-Flip on heldout300 (N=900)
    models = ["Qwen2.5-VL-3B\n(Low Capacity)", "Qwen2.5-VL-7B\n(Mid Capacity)", "Qwen3-VL-8B\n(Sharp Next-Gen)"]
    x = np.arange(len(models))
    w = 0.34

    avg_delta = [3.90, 2.84, -2.13]
    mv_delta = [12.00, 4.00, -3.00]

    ax1.axhspan(-7.5, 0, color="#FDECEA", alpha=0.55, zorder=0)
    ax1.axhline(0, color=C_DARK, linewidth=1.1, linestyle="-", zorder=2)

    b1 = ax1.bar(x - w / 2, avg_delta, w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.7,
                 label="3-Bench Avg (SC@10 − Greedy)", zorder=3)
    b2 = ax1.bar(x + w / 2, mv_delta, w, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.7,
                 label="MathVista MC (SC@10 − Greedy)", zorder=3)

    for bars, notes in [
        (b1, ["+3.90*\n(p=.023)", "+2.84", "−2.13"]),
        (b2, ["+12.0**\n(p=.0018)", "+4.0", "−3.0\n(−5.0 vs SC@5)"]),
    ]:
        for bar, txt in zip(bars, notes):
            val = bar.get_height()
            if val >= 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.35, txt,
                         ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_DARK)
            else:
                ax1.text(bar.get_x() + bar.get_width() / 2, val - 0.35, txt,
                         ha="center", va="top", fontsize=8.2, fontweight="bold", color="#9B1C1C")

    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel("Accuracy Gain over Greedy (pp)")
    ax1.set_ylim(-6.5, 15.2)
    ax1.set_title("(a) Blind Test-Time Scaling Sign-Flip (heldout300, N=900)")
    ax1.legend(loc="upper right", frameon=True)
    ax1.text(0.03, 0.06, "Degradation Zone\n(high-temp noise dilutes greedy)",
             transform=ax1.transAxes, fontsize=8.3, color="#9B1C1C", style="italic")

    # Panel (b): Online Verified Memory Phase Transition (SQA Continual eval100, 2x2)
    x2 = np.arange(3)
    hard_vs_sc10 = [-3.0, 0.0, 6.0]
    unan_vs_sc10 = [0.0, 2.0, 4.0]
    hard_rec_shuf = [-3.0, 1.0, 4.0]

    # Regime shading
    ax2.axvspan(-0.35, 0.45, color="#FDECEA", alpha=0.45, zorder=0)
    ax2.axvspan(0.45, 1.55, color="#FFF8E1", alpha=0.55, zorder=0)
    ax2.axvspan(1.55, 2.35, color="#E8F5E9", alpha=0.55, zorder=0)
    ax2.axhline(0, color=C_DARK, linewidth=1.1, linestyle="-", zorder=2)

    ax2.plot(x2, hard_vs_sc10, "-o", color=C_VERM, linewidth=2.4, markersize=8,
             label="Contrastive hard_rec − SC@10", zorder=4)
    ax2.plot(x2, unan_vs_sc10, "-s", color=C_TEAL, linewidth=2.4, markersize=7.5,
             label="High-Reliability unan_rec − SC@10", zorder=4)
    ax2.plot(x2, hard_rec_shuf, "--^", color=C_PURPLE, linewidth=1.9, markersize=7,
             label="Order Effect (hard Rec − Shuf)", zorder=3)

    # Non-overlapping point labels
    offsets_hard = [(0.0, -0.85), (0.06, -0.85), (-0.02, 0.72)]
    for xi, yi, (dx, dy) in zip(x2, hard_vs_sc10, offsets_hard):
        ax2.text(xi + dx, yi + dy, f"{yi:+.1f} pp", ha="center", va="center",
                 fontsize=8.6, fontweight="bold", color=C_VERM)

    offsets_unan = [(0.0, 0.72), (-0.04, 0.72), (0.02, -0.82)]
    for xi, yi, (dx, dy) in zip(x2, unan_vs_sc10, offsets_unan):
        ax2.text(xi + dx, yi + dy, f"{yi:+.1f} pp", ha="center", va="center",
                 fontsize=8.6, fontweight="bold", color=C_TEAL)

    ax2.text(0.0, 9.0, "Regime I\nSycophancy\n(th=0.16)", ha="center", va="top", fontsize=8.0, color="#9B1C1C", fontweight="bold")
    ax2.text(1.0, 9.0, "Regime II\nCritical Zone\n(F1=0.36/0.65)", ha="center", va="top", fontsize=8.0, color="#8D6E00", fontweight="bold")
    ax2.text(2.0, 9.0, "Regime III\nVirtuous Cycle\n(F1=0.77, Late 86.5%)", ha="center", va="top", fontsize=8.0, color="#1B5E20", fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Qwen2.5-VL-3B", "Qwen2.5-VL-7B", "Qwen3-VL-8B"])
    ax2.set_ylabel("Continual Memory Gain (pp)")
    ax2.set_xlim(-0.38, 2.38)
    ax2.set_ylim(-4.8, 9.5)
    ax2.set_title("(b) Online Self-Evolution Regime Shift (SQA Continual)")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.3)

    save_fig(fig, "fig1_phase_transition")


def make_fig2_consensus_purity() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.7))
    fig.subplots_adjust(wspace=0.46)

    # Panel (a): Label-Free Consensus-Purity Law
    groups = [
        "3B\n(eval100)\n5/5 cov: 34%",
        "7B\n(eval100)\n5/5 cov: 68%",
        "8B-NextGen\n(eval100)\n5/5 cov: 78%",
        "7B+8B Pooled\n(N=600)\n5/5 cov: 73%",
    ]
    unan_acc = [82.4, 82.4, 85.9, 84.9]
    dis_acc = [57.6, 50.0, 45.5, 54.6]
    gaps = [24.8, 32.4, 40.5, 30.3]

    x = np.arange(len(groups))
    w = 0.35
    b1 = ax1.bar(x - w / 2, unan_acc, w, color=C_TEAL, edgecolor=C_DARK, linewidth=0.7,
                 label="Unanimous 5/5 Pseudo-Labels")
    b2 = ax1.bar(x + w / 2, dis_acc, w, color=C_VERM, edgecolor=C_DARK, linewidth=0.7, alpha=0.88,
                 label="Disagreement Items (SC@10)")

    for i, (u, d, g) in enumerate(zip(unan_acc, dis_acc, gaps)):
        ax1.text(x[i] - w / 2, u + 1.2, f"{u:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_TEAL)
        ax1.text(x[i] + w / 2, d + 1.2, f"{d:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_VERM)
        ax1.annotate(f"+{g:.1f} pp", xy=(x[i], max(u, d) + 7.5), ha="center", va="bottom",
                     fontsize=8.3, fontweight="bold", color=C_DARK,
                     bbox=dict(boxstyle="round,pad=0.22", fc="#F3F4F6", ec="#9CA3AF", lw=0.7))

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.8)
    ax1.set_ylabel("True Pseudo-Label Accuracy (%)")
    ax1.set_ylim(25, 105)
    ax1.set_title("(a) Universal Label-Free Consensus-Reliability Gap")
    ax1.legend(loc="lower left", frameon=True)

    # Panel (b): Diagnostic Evolution on Qwen2.5-VL-7B heldout300 (N=300)
    methods = [
        "Direct TF-TTCL (v1)",
        "v3 Decoupled (no ACG)",
        "v6.1 Adjudication",
        "Greedy",
        "v5 ACG-Lite",
        "SC@5",
        "v7.1 Full (MultiView+Mem)",
        "Modality-Adaptive",
    ]
    scores = [78.90, 80.80, 82.80, 83.03, 83.33, 84.03, 85.70, 86.93]
    colors = [C_VERM, "#E69F00", "#888888", C_GRAY, C_SKY, C_GRAY, C_BLUE, C_TEAL]

    y = np.arange(len(methods))
    bars = ax2.barh(y, scores, height=0.64, color=colors, edgecolor=C_DARK, linewidth=0.65)
    ax2.axvline(84.03, color=C_GRAY, linestyle=":", linewidth=1.1)

    notes = [
        "78.90% (−5.13 vs SC@5, p=.017)",
        "80.80%",
        "82.80%",
        "83.03%",
        "83.33% (−57% tok)",
        "84.03%",
        "85.70% (+6.80 vs v1, p=.0005)",
        "86.93% (−61% calls vs v1)",
    ]
    for bar, txt in zip(bars, notes):
        ax2.text(bar.get_width() + 0.18, bar.get_y() + bar.get_height() / 2, txt,
                 ha="left", va="center", fontsize=8.3, fontweight="bold", color=C_DARK)

    ax2.set_yticks(y)
    ax2.set_yticklabels(methods, fontsize=8.8)
    ax2.set_xlabel("3-Benchmark Mean Accuracy on heldout300 (%, N=300)")
    ax2.set_xlim(75.5, 93.8)
    ax2.set_title("(b) From Direct-Transfer Collapse to MM-TTCL (7B)")

    save_fig(fig, "fig2_consensus_purity")


def make_fig3_causal_intervention() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Stage 2 Cured (Sycophancy Eliminated)
    metrics = ["cal50 Unan.\nAccept Rate", "cal50 Hard\nAccept Rate", "eval100 Unan.\nReject Rate", "Frozen Thresh.\n(Unan. ×100)"]
    self_3b = [96.8, 58.4, 0.0, 15.85]
    dec_3b8b = [7.1, 9.4, 64.5, 55.76]

    x = np.arange(len(metrics))
    w = 0.35
    b1 = ax1.bar(x - w / 2, self_3b, w, color=C_VERM, edgecolor=C_DARK, linewidth=0.7, alpha=0.88,
                 label="3B Self-Verified (Baseline)")
    b2 = ax1.bar(x + w / 2, dec_3b8b, w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.7,
                 label="3B Solver + 8B Verifier (Intervention)")

    labels_s = ["96.8%", "58.4%", "0.0%", "0.159"]
    labels_d = ["7.1%", "9.4%", "64.5%", "0.558"]
    for bar, txt in zip(b1, labels_s):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, txt,
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_VERM)
    for bar, txt in zip(b2, labels_d):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, txt,
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.8)
    ax1.set_ylabel("Percentage (%) / Scaled Threshold")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Stage 2 Cured: 8B Verifier Eliminates 3B Sycophancy")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)
    ax1.text(0.50, 0.72, "Input tokens cut −24.6%\n(739K → 557K on hard_rec)",
             transform=ax1.transAxes, ha="center", fontsize=8.4, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=C_BLUE, lw=0.8))

    # Panel (b): Yet 3B Still Cannot Beat SC@10 -> Falsifies Single-Bottleneck Hypothesis
    arms = [
        "3B SC@10\n(Memoryless)",
        "3B Self\nUnan. Rec",
        "3B+8B Dec.\nUnan. Rec",
        "3B Self\nHard Rec",
        "3B+8B Dec.\nHard Rec",
    ]
    accs = [66.0, 66.0, 63.0, 63.0, 64.0]
    cols = [C_GRAY, C_TEAL, C_SKY, C_VERM, C_BLUE]

    x2 = np.arange(len(arms))
    bars2 = ax2.bar(x2, accs, width=0.56, color=cols, edgecolor=C_DARK, linewidth=0.7)
    ax2.axhline(66.0, color=C_DARK, linestyle="--", linewidth=1.2, label="3B SC@10 Ceiling (66.0%)")

    for bar, v in zip(bars2, accs):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.55, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_DARK)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(arms, fontsize=8.5)
    ax2.set_ylabel("ScienceQA Continual Accuracy (%)")
    ax2.set_ylim(54, 75.5)
    ax2.set_title("(b) Falsification: Fixing Stage 2 Alone Cannot Lift 3B > SC@10")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.4)
    ax2.text(0.50, 0.10,
             "3-Stage Multiplicative Bottleneck Proven:\n"
             "Gain = Abstraction (3B) × Verification (Fixed) × Execution (3B)\n"
             "• Hard Rec−Shuf poisoning cured (−3.0 → 0.0 pp)\n"
             "• Trace audit: 3B omits inverse distance law & mis-applies rules",
             transform=ax2.transAxes, ha="center", va="bottom", fontsize=8.1, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.35", fc="#FFFBEB", ec="#D97706", lw=0.85))

    save_fig(fig, "fig3_causal_intervention")


def make_fig4_scaled_n600_and_order() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))
    fig.subplots_adjust(wspace=0.46)

    # Panel (a): Grand Pooled N=600 (7B 300 + 8B 300) & Hardest Skill (N=150)
    labels = ["Greedy", "SC@5", "SC@10\n(No Mem)", "v8.2 Unan.\nRecurrent", "v8.1 Hard\nRecurrent"]
    overall_600 = [74.00, 76.00, 76.67, 78.17, 78.67]

    # Use ONLY 100%-verified exact numbers for both sub-panels:
    # Overall N=600: Greedy 74.00, SC@5 76.00, SC@10 76.67, Unan Rec 78.17, Hard Rec 78.67
    # Magnet N=150: Greedy 41.33, SC@10 47.33, Hard Rec 55.33, Unan Rec 56.67
    x_ov = np.arange(5)
    c_ov = [C_GRAY, "#8FAADC", "#5B9BD5", C_TEAL, C_BLUE]
    b_ov = ax1.bar(x_ov, overall_600, width=0.58, color=c_ov, edgecolor=C_DARK, linewidth=0.7)
    ax1.axhline(76.67, color="#5B9BD5", linestyle="--", linewidth=1.0, alpha=0.8)

    top_notes = [
        "74.00%",
        "76.00%",
        "76.67%",
        "78.17%\n(** vs Gr)",
        "78.67%\n(*** vs Gr\n* vs SC@5)",
    ]
    for bar, txt in zip(b_ov, top_notes):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.25, txt,
                 ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=C_DARK)

    # Inset callout for Hardest Skill (N=150)
    ax1.text(0.50, 0.10,
             "Hardest Visual Skill (Identify Magnets, N=150):\n"
             "Greedy 41.3% → SC@10 47.3% → Hard Rec 55.3% (* p=.023)\n"
             "→ Unan Rec 56.7% (+9.33 pp vs SC@10, ** p=.0066; *** p=.00019 vs Gr)",
             transform=ax1.transAxes, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F3D3E",
             bbox=dict(boxstyle="round,pad=0.35", fc="#E6FFFA", ec=C_TEAL, lw=0.9))

    ax1.set_xticks(x_ov)
    ax1.set_xticklabels(labels, fontsize=8.7)
    ax1.set_ylabel("Pooled Accuracy on 7B+8B (%, N=600)")
    ax1.set_ylim(68.0, 82.8)
    ax1.set_title("(a) Grand Pooled Continual Accuracy (7B+8B, N=600)")

    # Panel (b): 4/4 Order Causality (Recurrent - Shuffled) + Pooled N=600 CI
    streams = [
        "Qwen2.5-VL-7B\neval100 (N=100, Unan)",
        "Qwen2.5-VL-7B\neval200 (N=200, Unan)",
        "Qwen3-VL-8B\neval100 (N=100, Hard)",
        "Qwen3-VL-8B\neval200 (N=200, Hard)",
        "POOLED 7B+8B\n(N=600, 4/4 Streams)",
    ]
    deltas = [3.00, 1.50, 4.00, 2.50, 2.50]
    wins_losses = ["4/1", "7/4", "7/3", "10/5", "28/13 (* p=.0275)"]
    bar_cols = [C_SKY, C_SKY, C_ORANGE, C_ORANGE, C_TEAL]

    y2 = np.arange(len(streams))
    bars2 = ax2.barh(y2, deltas, height=0.56, color=bar_cols, edgecolor=C_DARK, linewidth=0.75)
    # Exact 95% bootstrap CI on Pooled N=600: [+0.50, +4.50]
    ax2.errorbar(2.50, 4, xerr=[[2.00], [2.00]], fmt="none", ecolor=C_DARK, elinewidth=2.0, capsize=5, zorder=5)
    ax2.axvline(0, color=C_DARK, linewidth=1.1)

    for i, (bar, d, wl) in enumerate(zip(bars2, deltas, wins_losses)):
        x_pos = d + (2.15 if i == 4 else 0.18)
        ax2.text(x_pos, bar.get_y() + bar.get_height() / 2, f"+{d:.2f} pp ({wl})",
                 ha="left", va="center", fontsize=8.4,
                 fontweight="bold" if i == 4 else "normal", color=C_DARK)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(streams, fontsize=8.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Order Causality Gain: Recurrent − Shuffled (pp)")
    ax2.set_xlim(-0.4, 12.4)
    ax2.set_title("(b) 4/4 Order Causality Proof (Recurrent > Shuffled)")
    ax2.text(0.98, 0.95,
             "Self-Reinforcing Write Accuracy (8B):\n"
             "eval100: 60.9% (shuf) → 70.0% (rec)\n"
             "eval200: 52.3% (shuf) → 59.5% (rec)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=7.9, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#94A3B8", lw=0.8))

    save_fig(fig, "fig4_scaled_n600_and_order")


if __name__ == "__main__":
    make_fig1_phase_transition()
    make_fig2_consensus_purity()
    make_fig3_causal_intervention()
    make_fig4_scaled_n600_and_order()
    print("Generated 4 figures in", OUT_DIR)
