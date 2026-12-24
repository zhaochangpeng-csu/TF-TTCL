#!/usr/bin/env python3
"""Generate 4 publication-grade ICML 2026 vector figures (PDF + 300-DPI PNG).

All numbers are sourced strictly from audited offline JSONs and reports in docs/results/.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.0,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.0,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.6,
    "legend.frameon": True,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_VERM = "#D55E00"
C_ORANGE = "#E69F00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#6E6E6E"
C_DARK = "#222222"


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig1_crossfamily_regimes() -> None:
    """Fig 1: Cross-family verifier sycophancy & competence-vs-scale regimes on ScienceQA eval100 (6 models)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))
    fig.subplots_adjust(wspace=0.28)

    models = [
        "Qwen2.5\n3B",
        "Qwen3\n4B*",
        "Gemma-3\n4B",
        "Gemma-3\n12B",
        "Qwen2.5\n7B",
        "Qwen3\n8B",
    ]
    x = np.arange(len(models))

    # Panel (a): Zero-label cal50 verifier acceptance rate & sycophancy boundary
    accept_unan = [96.8, 0.0, 96.1, 30.1, 25.0, 20.0]
    theta_unan = [0.16, 0.0, 0.16, 0.52, 0.61, 0.57]
    bar_colors = [C_VERM, C_GRAY, C_VERM, C_SKY, C_BLUE, C_TEAL]

    ax1.axhspan(85, 108, color="#FDECEA", alpha=0.65, zorder=0)
    ax1.axhline(85, color="#B91C1C", linewidth=1.2, linestyle="--", zorder=2)
    bars = ax1.bar(x, accept_unan, width=0.58, color=bar_colors, edgecolor=C_DARK, linewidth=0.75, zorder=3)

    labels_a = [
        "96.8%\n($\\theta$=.16)",
        "0 rules\n(JSON fail)",
        "96.1%\n($\\theta$=.16)",
        "30.1%\n($\\theta$=.52)",
        "25.0%\n($\\theta$=.61)",
        "20.0%\n($\\theta$=.57)",
    ]
    for bar, txt, val in zip(bars, labels_a, accept_unan):
        y_pos = val + 2.0 if val < 88 else val + 1.5
        ax1.text(bar.get_x() + bar.get_width() / 2, y_pos, txt,
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_DARK)

    ax1.text(3.85, 96.5, "Regime I Sycophancy\n(>85% accept)",
             ha="center", va="center", fontsize=8.3,
             fontweight="bold", color="#991B1B")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    ax1.set_ylabel("cal50 Verifier Accept Rate (%)")
    ax1.set_ylim(0, 116)
    ax1.set_title("(a) Cross-Family Verifier Sycophancy (cal50, Zero Labels)")

    # Panel (b): Task-specific SC@10 baseline vs hard_rec / unan_rec delta on ScienceQA eval100
    sc10 = [66.0, 72.0, 61.0, 61.0, 72.0, 77.0]
    hard_delta = [-3.0, 0.0, 5.0, -3.0, 0.0, 6.0]
    unan_delta = [0.0, 0.0, -2.0, -1.0, 2.0, 4.0]
    w = 0.34

    ax2.axhspan(-5.5, 0, color="#FDECEA", alpha=0.45, zorder=0)
    ax2.axhline(0, color=C_DARK, linewidth=1.1, zorder=2)

    b_h = ax2.bar(x - w / 2, hard_delta, w, color=C_VERM, edgecolor=C_DARK, linewidth=0.7,
                  label="hard_only − SC@10", zorder=3)
    b_u = ax2.bar(x + w / 2, unan_delta, w, color=C_TEAL, edgecolor=C_DARK, linewidth=0.7,
                  label="unanimous_only − SC@10", zorder=3)

    for bars_grp in (b_h, b_u):
        for bar in bars_grp:
            val = bar.get_height()
            if val > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.22, f"+{val:.0f}",
                         ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_DARK)
            elif val < 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, val - 0.25, f"{val:.0f}",
                         ha="center", va="top", fontsize=8.0, fontweight="bold", color="#991B1B")
            else:
                ax2.text(bar.get_x() + bar.get_width() / 2, 0.22, "0",
                         ha="center", va="bottom", fontsize=7.8, color=C_GRAY)

    # Annotate SC@10 baseline competence along bottom
    for xi, base in zip(x, sc10):
        ax2.text(xi, -4.95, f"SC10:{base:.0f}%", ha="center", va="bottom", fontsize=7.4, color=C_GRAY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    ax2.set_ylabel("Accuracy Gain over SC@10 (pp)")
    ax2.set_ylim(-5.4, 8.2)
    ax2.set_title("(b) Competence vs. Scale on ScienceQA Hard-Skill (eval100)")
    ax2.legend(loc="upper left", frameon=True)

    fig.text(0.5, -0.02, "*Qwen3-VL-4B failed 100% of 160-tok JSON rule syntheses (0 rules); Auto-MM-TTCL abstained losslessly to SC@10 (72.0%).",
             ha="center", fontsize=8.2, color=C_GRAY, style="italic")
    save_fig(fig, "fig1_crossfamily_regimes")


def make_fig2_causal_5cell() -> None:
    """Fig 2: Complete 5-Cell Quantitative Causal Decomposition + Consensus-Reliability Gap."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): 5-Cell Causal Swap (ScienceQA eval100, N=100)
    cells = [
        "Cell 1\n3B/3B/3B",
        "Cell 2\n3B/8B/3B",
        "Cell 3\n8B/8B/3B",
        "Cell 4\n3B/8B/8B",
        "Cell 5\n8B/8B/8B",
    ]
    x = np.arange(len(cells))
    hard_delta = [-3.0, -2.0, -6.0, 3.0, 6.0]
    unan_delta = [0.0, -3.0, 0.0, 3.0, 4.0]
    w = 0.35

    ax1.axvspan(-0.45, 2.45, color="#FDECEA", alpha=0.35, zorder=0)
    ax1.axvspan(2.55, 4.45, color="#E8F5E9", alpha=0.45, zorder=0)
    ax1.axhline(0, color=C_DARK, linewidth=1.1, zorder=2)

    b1 = ax1.bar(x - w / 2, hard_delta, w, color=C_VERM, edgecolor=C_DARK, linewidth=0.75,
                 label="hard_rec − Exec SC@10", zorder=3)
    b2 = ax1.bar(x + w / 2, unan_delta, w, color=C_TEAL, edgecolor=C_DARK, linewidth=0.75,
                 label="unan_rec − Exec SC@10", zorder=3)

    for bars_grp in (b1, b2):
        for bar in bars_grp:
            val = bar.get_height()
            if val > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.25, f"+{val:.0f}",
                         ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_DARK)
            elif val < 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, val - 0.28, f"{val:.0f}",
                         ha="center", va="top", fontsize=8.4, fontweight="bold", color="#991B1B")
            else:
                ax1.text(bar.get_x() + bar.get_width() / 2, 0.25, "0",
                         ha="center", va="bottom", fontsize=8.2, color=C_GRAY)

    ax1.text(1.0, 9.1, "3B Executor (SC@10=66%)\nStage-3 Bottleneck", ha="center", va="top",
             fontsize=8.3, fontweight="bold", color="#991B1B")
    ax1.text(3.5, 9.1, "8B Executor (SC@10=77%)\nStage-1 Worth +3.0 pp", ha="center", va="top",
             fontsize=8.3, fontweight="bold", color="#065F46")

    # Verifier rejection annotation on Cell 4 vs Cell 5
    ax1.annotate("68.3% ver. rej.", xy=(3 - w / 2, 3.7), xytext=(2.95, 5.7),
                 fontsize=7.6, color=C_DARK, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=0.9))
    ax1.annotate("17.4% rej.", xy=(4 - w / 2, 6.65), xytext=(4.05, 7.35),
                 fontsize=7.6, color="#065F46", ha="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cells)
    ax1.set_ylabel("Accuracy Gain vs. Executor SC@10 (pp)")
    ax1.set_ylim(-7.4, 9.6)
    ax1.set_title("(a) 5-Cell Causal Swap (Abs / Ver / Exec, N=100)")
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Universal Consensus-Reliability Principle (5/5 Unanimous vs Disagreement)
    b_models = ["Qwen2.5-3B", "Qwen2.5-7B", "Qwen3-8B"]
    xb = np.arange(len(b_models))
    unan_acc = [82.4, 83.6, 85.9]
    disagr_acc = [57.6, 51.2, 45.4]
    gaps = ["+24.8 pp", "+32.4 pp", "+40.5 pp"]

    bu = ax2.bar(xb - w / 2, unan_acc, w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.75,
                 label="5/5 Unanimous Pseudo-Labels", zorder=3)
    bd = ax2.bar(xb + w / 2, disagr_acc, w, color=C_ORANGE, edgecolor=C_DARK, linewidth=0.75,
                 label="Disagreement Majority (SC@10)", zorder=3)

    for bar, v in zip(bu, unan_acc):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_DARK)
    for bar, v in zip(bd, disagr_acc):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_DARK)
    for xi, g in zip(xb, gaps):
        ax2.text(xi, 95.0, g, ha="center", va="center", fontsize=8.5, fontweight="bold",
                 color=C_BLUE, bbox=dict(boxstyle="round,pad=0.22", fc="#EBF5FB", ec=C_BLUE, lw=0.8))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_models)
    ax2.set_ylabel("True Pseudo-Label Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("(b) Consensus–Reliability Gap (ScienceQA eval100)")
    ax2.legend(loc="lower left", frameon=True)

    save_fig(fig, "fig2_causal_5cell")


def make_fig3_confirmatory_n1200() -> None:
    """Fig 3: Preregistered N=1,200 Confirmatory Ladder & Compute-Accuracy Tradeoff."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.5))
    fig.subplots_adjust(wspace=0.48)

    # Panel (a): Full Baseline Ladder on Preregistered Primary Pool (N=1,200), monotonically sorted
    methods = [
        "MM-DynamicCheatsheet",
        "Greedy (1 call)",
        "MM-ReMem",
        "SC@5 (stateless)",
        "MM-ExpeL",
        "Adaptive SC@15",
        "Auto-MM-TTCL (Shuf)",
        "Auto-MM-TTCL (Rec)",
        "Adaptive SC@10",
    ]
    accs = [83.42, 83.50, 84.67, 84.83, 84.83, 86.08, 86.17, 86.17, 86.25]
    colors = [C_VERM, C_GRAY, C_ORANGE, C_SKY, C_ORANGE, C_SKY, C_PURPLE, C_TEAL, C_BLUE]
    y = np.arange(len(methods))

    ax1.axvline(86.25, color=C_BLUE, linewidth=1.2, linestyle="--", alpha=0.75, zorder=1)
    ax1.axvline(83.50, color=C_GRAY, linewidth=1.0, linestyle=":", alpha=0.8, zorder=1)
    bars = ax1.barh(y, accs, height=0.64, color=colors, edgecolor=C_DARK, linewidth=0.75, zorder=3)

    notes = [
        "83.42% (7.0 calls)",
        "83.50% (1.0 call)",
        "84.67% (6.0 calls)",
        "84.83% (5.0 calls)",
        "84.83% (6.0 calls)",
        "86.08% (7.4 calls)",
        "86.17% (8.2 calls)",
        "86.17% (8.4 calls)",
        "86.25% (6.2 calls)",
    ]
    for bar, txt in zip(bars, notes):
        w_val = bar.get_width()
        ax1.text(w_val + 0.12, bar.get_y() + bar.get_height() / 2, txt,
                 ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_DARK)

    ax1.set_yticks(y)
    ax1.set_yticklabels(methods)
    ax1.set_xlabel("Pooled Accuracy on Preregistered Primary Pool (%, N=1,200)")
    ax1.set_xlim(80.0, 90.2)
    ax1.set_title("(a) Preregistered Confirmatory Ladder (3 Families × 2 Domains)")

    # Panel (b): Paired Difference vs Auto-MM-TTCL (Rec) with 10k Paired Bootstrap 95% CIs
    comp_labels = [
        "vs. MM-DynamicCheatsheet\n(p_Holm = 0.018*)",
        "vs. MM-ReMem\n(p_Holm = 0.643)",
        "vs. MM-ExpeL\n(p_Holm = 0.680)",
        "vs. Adaptive SC@15\n(p_Holm = 1.000)",
        "vs. Auto-MM-TTCL Shuf\n(H2: p_Holm = 1.000)",
        "vs. Adaptive SC@10\n(H1: p_Holm = 1.000)",
    ]
    deltas = [2.75, 1.50, 1.33, 0.08, 0.00, -0.08]
    ci_lo = [1.08, -0.17, -0.25, -0.92, -1.00, -1.08]
    ci_hi = [4.50, 3.17, 2.83, 1.08, 1.00, 0.92]
    yc = np.arange(len(comp_labels))

    ax2.axvline(0, color=C_DARK, linewidth=1.1, linestyle="-", zorder=2)
    ax2.axvspan(-2.5, 0, color="#FDECEA", alpha=0.35, zorder=0)
    ax2.axvspan(0, 5.5, color="#E8F5E9", alpha=0.35, zorder=0)

    for yi, d, lo, hi in zip(yc, deltas, ci_lo, ci_hi):
        col = C_TEAL if lo > 0 else (C_BLUE if d >= 0 else C_VERM)
        ax2.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt="o", color=col,
                     ecolor=col, elinewidth=2.2, capsize=4.5, markersize=7.5, zorder=4)
        ax2.text(hi + 0.16, yi, f"{d:+.2f} pp", ha="left", va="center",
                 fontsize=8.3, fontweight="bold", color=C_DARK)

    ax2.set_yticks(yc)
    ax2.set_yticklabels(comp_labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Auto-MM-TTCL (Rec) − Baseline (pp, 95% Paired Bootstrap CI)")
    ax2.set_xlim(-2.2, 5.7)
    ax2.set_title("(b) Preregistered Paired Contrasts (Holm-Bonferroni)")

    save_fig(fig, "fig3_confirmatory_n1200")


def make_fig4_confounds_and_gui() -> None:
    """Fig 4: Three Boundaries & Hidden Confounds (Mechanism Ablations + Format Scaffolding + GUI Agent)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.4))
    fig.subplots_adjust(wspace=0.46)

    # Panel (a): Qwen3-VL-8B ScienceQA Hard-Skill Mechanism Ablations (N=100)
    arms_a = ["Greedy\n(2-sent)", "SC@10", "Static\nRules", "Prompt\nOnly", "Vanilla\n(1-call)", "Random\nRules", "Online\nVerified"]
    acc_a = [77.0, 77.0, 78.0, 79.0, 82.0, 82.0, 83.0]
    col_a = [C_GRAY, C_BLUE, C_ORANGE, C_ORANGE, C_PURPLE, C_VERM, C_TEAL]
    xa = np.arange(len(arms_a))
    ba = ax1.bar(xa, acc_a, width=0.62, color=col_a, edgecolor=C_DARK, linewidth=0.7, zorder=3)
    for bar, v in zip(ba, acc_a):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.0f}%",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_DARK)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(arms_a, fontsize=7.8)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(70, 88.0)
    ax1.set_title("(a) Mechanism Controls (Qwen3-8B, SQA)")
    ax1.text(0.04, 0.90, "Vanilla (254 tok/q) & Random Rules\nreach 82% (within 1 pp of Online 83%)",
             transform=ax1.transAxes, fontsize=7.5, color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.22", fc="#FFF8E1", ec=C_ORANGE, lw=0.8))

    # Panel (b): Qwen2.5-VL-3B ChartQA Format-Scaffolding Confound (N=200)
    arms_b = ["Vanilla", "Greedy", "SC@5", "SC@10", "Prompt", "Static", "Random", "Auto\nTTCL"]
    acc_b = [0.0, 24.0, 28.5, 40.5, 48.5, 48.0, 48.0, 53.0]
    empty_pct = [100.0, 56.0, 52.0, 34.5, 30.5, 28.0, 26.5, 16.0]
    xb = np.arange(len(arms_b))

    bb = ax2.bar(xb, acc_b, width=0.60, color=C_BLUE, edgecolor=C_DARK, linewidth=0.7,
                 label="ChartQA Accuracy (%)", zorder=3)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(xb, empty_pct, "-o", color=C_VERM, linewidth=2.1, markersize=5.6,
               label="Empty / Unboxed (%)", zorder=4)

    for idx_b, (bar, v) in enumerate(zip(bb, acc_b)):
        lbl = "0" if v == 0 else f"{v:.1f}"
        if idx_b == 2:
            # Place inside top of SC@5 bar so orange empty-rate curve never collides
            ax2.text(bar.get_x() + bar.get_width() / 2, v - 4.8, lbl,
                     ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=5)
        else:
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.3, lbl,
                     ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_BLUE, zorder=5)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(arms_b, fontsize=7.5)
    ax2.set_ylabel("ChartQA Relaxed Acc (%)", color=C_BLUE)
    ax2_r.set_ylabel("Empty / Unboxed Rate (%)", color=C_VERM)
    ax2.set_ylim(0, 72)
    ax2_r.set_ylim(0, 114)
    ax2.set_title("(b) Format Confound (3B ChartQA)")
    lines_l, labels_l = ax2.get_legend_handles_labels()
    lines_r, labels_r = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_l + lines_r, labels_l + labels_r, loc="upper right", fontsize=7.3)

    # Panel (c): Domain 2B ScreenSpot-Workflow GUI Agent Competence Dichotomy (N=200)
    arms_c = ["SC@10", "Auto\nRec", "MM-\nDC", "MM-\nExpeL", "MM-\nReMem"]
    q8_gui = [92.0, 93.0, 90.0, 95.0, 92.0]
    g12_gui = [42.0, 37.0, 35.0, 40.0, 30.0]
    xc = np.arange(len(arms_c))
    w = 0.36

    b_q8 = ax3.bar(xc - w / 2, q8_gui, w, color=C_TEAL, edgecolor=C_DARK, linewidth=0.7,
                   label="Qwen3-VL-8B (High Comp.)", zorder=3)
    b_g12 = ax3.bar(xc + w / 2, g12_gui, w, color=C_VERM, edgecolor=C_DARK, linewidth=0.7,
                    label="Gemma-3-12B (Low Comp.)", zorder=3)
    for bars_grp in (b_q8, b_g12):
        for bar in bars_grp:
            v = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, v + 1.3, f"{v:.0f}",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_DARK)

    ax3.axhline(25.0, color=C_GRAY, linewidth=1.1, linestyle=":", label="4-Choice Chance (25%)", zorder=2)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(arms_c, fontsize=8.0)
    ax3.set_ylabel("GUI Grounding Acc (%)")
    ax3.set_ylim(0, 110)
    ax3.set_title("(c) GUI Competence Boundary (ScreenSpot)")
    ax3.legend(loc="center right", fontsize=7.3)

    save_fig(fig, "fig4_confounds_and_gui")


if __name__ == "__main__":
    make_fig1_crossfamily_regimes()
    make_fig2_causal_5cell()
    make_fig3_confirmatory_n1200()
    make_fig4_confounds_and_gui()
    print("Generated all 4 ICML 2026 figures in", OUT_DIR)
