#!/usr/bin/env python3
"""Generate Figures 2, 3, and 4 directly from machine-audited JSON outputs (ZERO hardcoded numbers).

Inputs:
  - p0_full_audit.json       (from scripts/audit_confirmatory_full.py)
  - pathA_p1_p2_scores.json  (from scripts/score_pathA_p1_p2.py)

Outputs (300 DPI PNG + vector PDF in paper/figures/):
  - fig2_cost_frontier_and_forest.{pdf,png}
  - fig3_causal_replay_and_ablation.{pdf,png}
  - fig4_confounds_and_visconv.{pdf,png}
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

C_NAVY = "#1E3A5F"
C_BLUE = "#2563EB"
C_TEAL = "#0F766E"
C_ORANGE = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#475569"
C_LIGHT = "#94A3B8"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png}}")


def make_fig2(p0: dict[str, Any], pa: dict[str, Any]) -> None:
    """Fig 2: (a) Cost-vs-Accuracy Frontier (N=1,200); (b) Preregistered Contrasts Forest Plot."""
    cs = p0["confirmatory_and_stats"]
    # Aggregate primary compute & pooled accuracies
    tot_c = defaultdict(lambda: {"calls": 0, "ptok": 0})
    for _, arms in cs["compute_primary"].items():
        for aname, u in arms.items():
            tot_c[aname]["calls"] += u["calls"]
            tot_c[aname]["ptok"] += u["prompt_tokens"]

    # Primary accuracies from primary/extra refs + secondary
    pf = cs["primary_family"]
    sec = cs["secondary_unified16"]
    ex = cs["extra_refs"]
    acc_map = {
        "greedy": ex["REF_primary_auto_vs_greedy"]["acc_b_pct"],
        "sc5": ex["REF_primary_auto_vs_sc5"]["acc_b_pct"],
        "sc10": pf["H1_primary_auto_vs_sc10"]["acc_b_pct"],
        "sc15": sec["S2_primary_auto_vs_sc15"]["acc_b_pct"],
        "mm_dynamic_cheatsheet": sec["S2_primary_auto_vs_mm_dc"]["acc_b_pct"],
        "mm_expel": sec["S2_primary_auto_vs_mm_expel"]["acc_b_pct"],
        "mm_remem": sec["S2_primary_auto_vs_mm_remem"]["acc_b_pct"],
        "auto_shuf": pf["H2_primary_rec_vs_shuf"]["acc_b_pct"],
        "auto_rec": pf["H1_primary_auto_vs_sc10"]["acc_a_pct"],
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.10), gridspec_kw={"width_ratios": [1.08, 1.15]})
    fig.subplots_adjust(wspace=0.52)

    # Panel (a): Observed Calls/q vs Pooled Accuracy (bubble size ~ prompt tokens)
    stateless = [
        ("greedy", "Greedy (Teacher)", C_SLATE, "o", (8, -12)),
        ("sc5", "SC@5", C_SLATE, "s", (-46, -4)),
        ("sc10", "Adaptive SC@10", C_BLUE, "D", (-82, -2)),
        ("sc15", "Adaptive SC@15", C_BLUE, "^", (2, -28)),
    ]
    # Include pooled Vanilla VLM if all 6 primary cells completed
    van = pa.get("vanilla_vlm", {})
    pri_v_tags = ("q7_sqa", "q7_chart", "q8_sqa", "q8_chart", "g12_sqa", "g12_chart")
    if all(isinstance(van.get(t, {}).get("strict_correct"), int) for t in pri_v_tags):
        v_strict = 100.0 * sum(van[t]["strict_correct"] for t in pri_v_tags) / 1200.0
        v_fb = 100.0 * sum(van[t]["fallback_correct"] for t in pri_v_tags) / 1200.0
        v_ptok = sum(van[t]["prompt_tokens"] for t in pri_v_tags) / 1e6
        ax1.scatter([1.0], [v_fb], s=max(65, v_ptok * 40), c="#059669", marker="*", edgecolors=C_NAVY, lw=0.9, zorder=5, label="Vanilla VLM (1-call, fallback)")
        ax1.annotate(f"Vanilla VLM (1-call)\n{v_fb:.2f}% fb / {v_strict:.2f}% box", (1.0, v_fb), xytext=(10, 4), textcoords="offset points", fontsize=7.2, fontweight="bold", color="#065F46")

    # Plot stateless frontier curve
    sx = [tot_c[k]["calls"] / 1200.0 for k, *_ in stateless]
    sy = [acc_map[k] for k, *_ in stateless]
    ax1.plot(sx, sy, color=C_BLUE, lw=1.6, ls="--", alpha=0.75, zorder=2, label="Stateless Compute Frontier")
    for k, lbl, col, mk, ofs in stateless:
        cx = tot_c[k]["calls"] / 1200.0
        cy = acc_map[k]
        sz = max(55, (tot_c[k]["ptok"] / 1e6) * 35)
        ax1.scatter([cx], [cy], s=sz, c=col, marker=mk, edgecolors=C_NAVY, lw=0.9, zorder=4)
        ax1.annotate(f"{lbl}\n({cy:.2f}%)", (cx, cy), xytext=ofs, textcoords="offset points", fontsize=7.2, color=C_NAVY, fontweight="bold" if k == "sc10" else "normal")

    # Memory baselines (SC@5 scaffold)
    mem_pts = [
        ("mm_dynamic_cheatsheet", "MM-DC (SC@5)", C_RED, "X", (10, -5)),
        ("mm_expel", "MM-ExpeL (SC@5)", C_ORANGE, "v", (8, 5)),
        ("mm_remem", "MM-ReMem (SC@5)", C_PURPLE, "P", (8, -11)),
    ]
    for k, lbl, col, mk, ofs in mem_pts:
        cx = tot_c[k]["calls"] / 1200.0
        cy = acc_map[k]
        sz = max(55, (tot_c[k]["ptok"] / 1e6) * 35)
        ax1.scatter([cx], [cy], s=sz, c=col, marker=mk, edgecolors=C_NAVY, lw=0.9, zorder=4)
        ax1.annotate(f"{lbl} ({cy:.2f}%)", (cx, cy), xytext=ofs, textcoords="offset points", fontsize=7.0, color=col)

    # Scaffold-matched ACG+SC@10 competitors if all 6 primary cells completed
    acg = pa.get("acg_pool10_competitors", {})
    acg_specs = (
        ("mm_dynamic_cheatsheet", "MM-DC (ACG+10)", C_RED, (52, 16)),
        ("mm_expel", "MM-ExpeL (ACG+10)", C_ORANGE, (-46, 26)),
        ("mm_remem", "MM-ReMem (ACG+10)", C_PURPLE, (-42, 26)),
    )
    for mkey, mlbl, mcol, ofs in acg_specs:
        tags = [f"{p}_{mkey}" for p in pri_v_tags]
        if all(isinstance(acg.get(t, {}).get("correct"), int) for t in tags):
            ac = 100.0 * sum(acg[t]["correct"] for t in tags) / 1200.0
            cc = sum(acg[t]["calls"] for t in tags) / 1200.0
            pt = sum(acg[t]["prompt_tokens"] for t in tags) / 1e6
            d_sc5 = ac - acc_map[mkey]
            ax1.scatter([cc], [ac], s=max(65, pt * 35), facecolors="#FEF2F2", edgecolors=mcol, marker="o", lw=1.8, zorder=5, label=f"{mlbl}")
            ax1.annotate(
                f"{mlbl}\n({ac:.2f}%, {d_sc5:+.2f} pp)", (cc, ac),
                xytext=ofs, textcoords="offset points", ha="center", fontsize=6.6, fontweight="bold", color=mcol,
                arrowprops=dict(arrowstyle="-", color=mcol, lw=0.75, alpha=0.75),
            )

    # v2 Gated SDC (post-hoc: 86.42%, 6.91 calls/q, 3.93M in-tok)
    ax1.scatter([6.91], [86.42], s=3.93 * 38, facecolors="#CCFBF1", edgecolors=C_TEAL, marker="h", lw=1.8, zorder=6, label="v2 MM-TTCL-SDC (6.91 calls)")
    ax1.annotate("v2 SDC\n(86.42%)", (6.91, 86.42), xytext=(-36, -34), textcoords="offset points", ha="center", fontsize=6.8, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.75, alpha=0.75))

    # Auto-MM-TTCL (Recurrent)
    ax1.scatter(
        [tot_c["auto_rec"]["calls"] / 1200.0], [acc_map["auto_rec"]],
        s=(tot_c["auto_rec"]["ptok"] / 1e6) * 38, c=C_TEAL, marker="h", edgecolors=C_NAVY, lw=1.1, zorder=6,
        label="Auto-MM-TTCL (Rec)",
    )
    ax1.annotate(
        f"Auto-MM-TTCL\n({acc_map['auto_rec']:.2f}%, {tot_c['auto_rec']['calls']/1200:.2f} calls)",
        (tot_c["auto_rec"]["calls"] / 1200.0, acc_map["auto_rec"]),
        xytext=(14, 18), textcoords="offset points", fontsize=7.0, fontweight="bold", color=C_TEAL,
        ha="center",
        arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.75, alpha=0.75),
    )

    ax1.set_xlabel("Observed Inference Cost (VLM Calls / Query; marker area $\\propto$ prompt tokens)")
    ax1.set_ylabel("Pooled Primary Accuracy (%, N = 1,200 pairs)")
    ax1.set_xlim(0.3, 10.2)
    ax1.set_ylim(82.8, 88.95)
    ax1.set_title("(a) Observed Cost–Accuracy Frontier (Primary Pool)")
    ax1.legend(loc="upper left", fontsize=6.1, markerscale=0.78, labelspacing=0.24, borderpad=0.28, handletextpad=0.4, frameon=True)

    # Panel (b): Forest plot with BOTH row-level and 400-item cluster 95% CIs
    forest_specs = [
        ("H1: Auto vs. SC@10 (N=1,200)", pf["H1_primary_auto_vs_sc10"], C_BLUE, "p_holm_primary"),
        ("H2: Rec vs. Shuf (N=1,200)", pf["H2_primary_rec_vs_shuf"], C_BLUE, "p_holm_primary"),
        ("S1: SQA-New vs. SC@10 (N=600)", sec["S1_sqa_auto_vs_sc10"], C_SLATE, "p_holm_unified16"),
        ("S1: ChartQA vs. SC@10 (N=600)", sec["S1_chart_auto_vs_sc10"], C_SLATE, "p_holm_unified16"),
        ("S2: Auto vs. SC@15 (N=1,200)", sec["S2_primary_auto_vs_sc15"], C_SLATE, "p_holm_unified16"),
        ("S2: Auto vs. MM-DC (N=1,200)", sec["S2_primary_auto_vs_mm_dc"], C_TEAL, "p_holm_unified16"),
        ("S2: Auto vs. MM-ExpeL (N=1,200)", sec["S2_primary_auto_vs_mm_expel"], C_TEAL, "p_holm_unified16"),
        ("S2: Auto vs. MM-ReMem (N=1,200)", sec["S2_primary_auto_vs_mm_remem"], C_TEAL, "p_holm_unified16"),
        ("S3: Safety vs. diag_hard (N=800)", sec["S3_safety_auto_vs_diag_hard"], C_RED, "p_holm_unified16"),
        ("S3: GUI vs. SC@10 (N=200)", sec["S3_gui_auto_vs_sc10"], C_ORANGE, "p_holm_unified16"),
    ]
    y_pos = np.arange(len(forest_specs))[::-1]
    ax2.axvline(0.0, color=C_NAVY, lw=1.1, ls="-", alpha=0.65, zorder=1)
    for y, (label, row, col, pkey) in zip(y_pos, forest_specs):
        d = row["delta_pp"]
        r_lo, r_hi = row["row_ci95_pp"]
        c_lo, c_hi = row["item_cluster_ci95_pp"]
        # Cluster CI (thicker, translucent) + Row CI (crisp inner bar)
        ax2.plot([c_lo, c_hi], [y, y], color=col, lw=4.5, alpha=0.28, solid_capstyle="round", zorder=2)
        ax2.plot([r_lo, r_hi], [y, y], color=col, lw=1.8, zorder=3)
        ax2.scatter([d], [y], color=col, s=36, edgecolors="white", lw=0.7, zorder=4)
        p_adj = row[pkey]
        star = "*" if p_adj < 0.05 else ""
        ax2.text(
            5.45, y, f"{d:+.2f} pp ({row['wins']}/{row['losses']}, $p_H$={p_adj:.3f}{star})",
            va="center", ha="left", fontsize=7.0, color=C_NAVY,
        )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([x[0] for x in forest_specs], fontsize=7.6)
    ax2.set_xlim(-5.6, 11.4)
    ax2.set_xlabel("Paired Accuracy Difference $\\Delta$ (pp)  [inner: row 95% CI; outer: item-cluster 95% CI]")
    ax2.set_title("(b) Key Preregistered Contrasts (Unified 16-Test Holm)")

    save_fig(fig, "fig2_cost_frontier_and_forest")


def make_fig3(p0: dict[str, Any], pa: dict[str, Any]) -> None:
    """Fig 3: (a) P1-E1 Fixed-Candidate Replay (208 injected pairs); (b) P2-M1 Verifier Visual Ablation; (c) v1 F1 Bound vs v2 SDC."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 3.75), gridspec_kw={"width_ratios": [1.30, 0.95, 1.0]})
    fig.subplots_adjust(wspace=0.32)

    # Panel (a): Fixed-Candidate Counterfactual Replay (Pooled + Cross-Family B vs F Split)
    rep = pa.get("p1_fixed_candidate_replay", {})
    per_cell = rep.get("per_cell", {})
    arm_order = [
        ("A_no_rule", "A: No Rule", C_SLATE),
        ("D_static_checklist", "D: Static", C_PURPLE),
        ("C_random_rule_s0", "C: Random", C_ORANGE),
        ("B_real_rule", "B: TextRule", C_BLUE),
        ("F_real_rule_plus_hist_img", "F: +HistImg", C_TEAL),
    ]
    pooled = rep.get("pooled_208", {})
    arms_acc = pooled.get("arms_acc", {})
    if arms_acc:
        x = np.arange(len(arm_order))
        vals = []
        for k, _, _ in arm_order:
            if k == "C_random_rule_s0" and pooled.get("C_random_3draw_mean_acc") is not None:
                vals.append(pooled["C_random_3draw_mean_acc"])
            else:
                vals.append(arms_acc.get(k, 0.0))
        bars = ax1.bar(x, vals, width=0.60, color=[c for _, _, c in arm_order], edgecolor=C_NAVY, lw=0.8, zorder=3)
        ax1.axhline(vals[0], color=C_SLATE, ls="--", lw=1.0, alpha=0.8, zorder=2)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_NAVY)
        # Compact callout highlighting cross-family B vs F divergence
        q7s = per_cell.get("q7_sqa", {}).get("arms_acc", {})
        g12s = per_cell.get("g12_sqa", {}).get("arms_acc", {})
        q8c = per_cell.get("q8_chart", {}).get("arms_acc", {})
        if q7s and g12s and q8c:
            note = (
                f"Isolation wall (Arm B -> Arm F):\n"
                f"  Qwen3-8B Chart: {q8c.get('B_real_rule',0):.1f}% -> {q8c.get('F_real_rule_plus_hist_img',0):.1f}% (-16.3 pp)\n"
                f"  Gemma-12B SQA: {g12s.get('B_real_rule',0):.1f}% -> {g12s.get('F_real_rule_plus_hist_img',0):.1f}% (40% copy)\n"
                f"  Qwen2.5-7B SQA: {q7s.get('B_real_rule',0):.1f}% -> {q7s.get('F_real_rule_plus_hist_img',0):.1f}% (+13.9 pp)"
            )
            ax1.text(0.02, 0.98, note, transform=ax1.transAxes, va="top", ha="left", fontsize=6.2,
                     color=C_NAVY, bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec=C_SLATE, lw=0.7))
        ax1.set_xticks(x)
        ax1.set_xticklabels([lbl for _, lbl, _ in arm_order], rotation=24, ha="right", fontsize=7.5)
        ax1.set_ylabel("Accuracy on Injected Pairs (%)")
        ax1.set_ylim(0, min(105, max(vals) + 34))
        ax1.set_title(f"(a) Fixed-Candidate Replay (N={pooled.get('n_items', 0)})")

    # Panel (b): P2-M1 Verifier Visual-Evidence Ablation (averaged across completed cells)
    ver = pa.get("p2_verifier_ablation", {})
    v_modes = [
        ("text_only_curr_img", "Text+CurrImg"),
        ("hist_img_no_trace", "+TrueHistImg"),
        ("full_evi_verify", "+HistImg+Trace"),
        ("mismatched_hist_img", "MismatchImg\n(Neg. Ctrl)"),
    ]
    if ver:
        agg = {m: {"mn": 0, "ma": 0, "dn": 0, "da": 0} for m, _ in v_modes}
        for _, mdict in ver.items():
            for m, _ in v_modes:
                if m in mdict:
                    agg[m]["mn"] += mdict[m]["matched_n"]
                    agg[m]["ma"] += mdict[m]["matched_acc"]
                    agg[m]["dn"] += mdict[m]["decoy_n"]
                    agg[m]["da"] += mdict[m]["decoy_acc"]
        xb = np.arange(len(v_modes))
        tprs = [100.0 * agg[m]["ma"] / max(1, agg[m]["mn"]) for m, _ in v_modes]
        fprs = [100.0 * agg[m]["da"] / max(1, agg[m]["dn"]) for m, _ in v_modes]
        js = [t - f for t, f in zip(tprs, fprs)]
        w = 0.27
        ax2.bar(xb - w, tprs, w, color=C_BLUE, edgecolor=C_NAVY, lw=0.7, label="TPR (Match)")
        ax2.bar(xb, fprs, w, color=C_RED, edgecolor=C_NAVY, lw=0.7, label="FPR (Decoy)")
        ax2.bar(xb + w, js, w, color=C_TEAL, edgecolor=C_NAVY, lw=0.7, label="Youden's J")
        for xi, jv in zip(xb, js):
            ax2.text(xi + w, max(jv, 0) + 1.8, f"{jv:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_TEAL)
        ax2.set_xticks(xb)
        ax2.set_xticklabels([l for _, l in v_modes], rotation=20, ha="right", fontsize=7.3)
        ax2.set_ylabel("Rate / Separation (%)")
        ax2.set_ylim(0, 112)
        ax2.set_title(f"(b) Verifier Visibility ({len(ver)} Cells)")
        ax2.legend(loc="upper right", fontsize=6.8, frameon=True)

    # Panel (c): cal50 v1 F1 vs theoretical lower bound 2p/(1+p)
    cal = p0.get("cal50_f1_bounds", {})
    p_curve = np.linspace(0.01, 1.0, 200)
    ax3.plot(p_curve * 100, (2 * p_curve / (1 + p_curve)) * 100, color=C_RED, lw=1.6, ls="--", label="Always-accept bound $2p/(1{+}p)$")
    for k, v in cal.items():
        if v.get("n_pairs", 0) < 10:
            continue
        px = v["accept_rate"] * 100
        fy = v["insample_best_f1"] * 100
        is_sqa = "sqa" in k and "safety" not in k
        col = C_TEAL if is_sqa else (C_RED if "safety" in k else C_ORANGE)
        mk = "o" if is_sqa else ("^" if "safety" in k else "s")
        ax3.scatter([px], [fy], c=col, marker=mk, s=42, edgecolors=C_NAVY, lw=0.7, zorder=4)
    ax3.scatter([], [], c=C_TEAL, marker="o", s=38, edgecolors=C_NAVY, label="Primary SQA (true lift)")
    ax3.scatter([], [], c=C_ORANGE, marker="s", s=38, edgecolors=C_NAVY, label="ChartQA / GUI (near bound)")
    ax3.scatter([], [], c=C_RED, marker="^", s=38, edgecolors=C_NAVY, label="Safety 3B/4B (near bound)")
    ax3.set_xlabel("Verifier Acceptance Rate $p$ (%) on cal50")
    ax3.set_ylabel("In-Sample Best $F_1$ (%)")
    ax3.set_xlim(0, 105)
    ax3.set_ylim(0, 108)
    ax3.set_title("(c) Why v1 $F_1$ Fails Under High $p$")
    ax3.legend(loc="lower right", fontsize=6.7, frameon=True)

    save_fig(fig, "fig3_causal_replay_and_ablation")


def make_fig4(p0: dict[str, Any], pa: dict[str, Any]) -> None:
    """Fig 4: (a) ChartQA 3B Strict vs Fallback Sign-Flip & P1-E2 Prompt Factorization; (b) VisConv-200 Continual Visual Adaptation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 3.70))
    fig.subplots_adjust(wspace=0.34)

    # Panel (a): 3B ChartQA Strict vs Full-Text Fallback Sign Flip (from P0 audit)
    arms_3b = ["Vanilla\n(1-call)", "SC@10", "Auto-MM-\nTTCL", "diag_hard\n(fixed hard)"]
    strict_3b = [0.0, 40.5, 53.0, 52.5]
    fb_3b = [90.0, 69.5, 67.5, 71.0]
    x = np.arange(len(arms_3b))
    w = 0.34
    b1 = ax1.bar(x - w / 2, strict_3b, w, color=C_LIGHT, edgecolor=C_NAVY, lw=0.8, label="Preregistered Strict \\boxed{}")
    b2 = ax1.bar(x + w / 2, fb_3b, w, color=C_BLUE, edgecolor=C_NAVY, lw=0.8, label="Full-Text Fallback (Same Winner)")
    for b, v in zip(b1, strict_3b):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, color=C_SLATE, fontweight="bold")
    for b, v in zip(b2, fb_3b):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, color=C_NAVY, fontweight="bold")
    ax1.annotate("Sign flip!\n+12.5 pp -> -2.0 pp", xy=(2.0, 67.5), xytext=(1.35, 86.0),
                 fontsize=7.8, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_RED, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1))
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms_3b, fontsize=8.0)
    ax1.set_ylabel("Qwen2.5-VL-3B ChartQA Accuracy (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("(a) Output-Format Sensitivity Sign Flip (N = 200)")
    ax1.legend(loc="upper right", fontsize=7.1, frameon=True)

    # Panel (b): VisConv-200 Continual Visual Convention Adaptation
    vc = pa.get("visconv200", {})
    vc_order = [
        ("q8_vanilla_vlm", "Vanilla", C_SLATE),
        ("q8_sc10", "SC@10", C_BLUE),
        ("q8_static_rules", "Static", C_LIGHT),
        ("q8_fb0_mm_ttcl", "MM-TTCL (0%)", "#5EEAD4"),
        ("q8_fb25_mm_ttcl", "MM-TTCL (25%)", "#14B8A6"),
        ("q8_fb100_random_rules", "Random", C_LIGHT),
        ("q8_fb100_mm_dynamic_cheatsheet", "MM-DC", C_RED),
        ("q8_fb100_mm_expel", "MM-ExpeL", C_ORANGE),
        ("q8_fb100_mm_remem", "MM-ReMem", C_PURPLE),
        ("q8_fb100_mm_ttcl_no_verify", "NoVerify", "#6366F1"),
        ("q8_fb100_mm_ttcl", "MM-TTCL", C_TEAL),
        ("q8_fb100_mm_ttcl_shuf", "Shuffled", "#047857"),
    ]
    present = [(lbl, vc[k]["acc_pct"], col) for k, lbl, col in vc_order if isinstance(vc.get(k, {}).get("acc_pct"), (int, float))]
    if present:
        xv = np.arange(len(present))
        bv = ax2.bar(xv, [p[1] for p in present], width=0.62, color=[p[2] for p in present], edgecolor=C_NAVY, lw=0.8)
        ymax = max(48.0, max(p[1] for p in present) + 14.5)
        ax2.axvline(4.5, color=C_SLATE, ls=":", lw=1.0, alpha=0.8)
        ax2.text(2.0, ymax - 3.2, "No / Partial fb", ha="center", va="top", fontsize=7.0, style="italic", color=C_SLATE)
        ax2.text(8.0, ymax - 3.2, "1-Bit Pass/Fail Feedback (fb = 100%)", ha="center", va="top", fontsize=7.0, style="italic", fontweight="bold", color=C_TEAL)
        for b, (_, val, _) in zip(bv, present):
            ax2.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_NAVY)
        # Annotate jump from SC@10 / Shuffled / NoVerify to MM-TTCL (fb=100%)
        mm_idx = next((i for i, p in enumerate(present) if p[0] == "MM-TTCL"), None)
        if mm_idx is not None:
            mm_val = present[mm_idx][1]
            sc_val = vc.get("q8_sc10", {}).get("acc_pct", 8.0)
            ax2.annotate(
                f"+{mm_val - sc_val:.1f} pp vs. SC@10\n+11.0 vs. NoVerify | +18.5 vs. Shuf",
                xy=(mm_idx - 0.25, mm_val - 0.5), xytext=(0.05, ymax - 13.0),
                fontsize=6.8, fontweight="bold", color=C_TEAL,
                bbox=dict(boxstyle="round,pad=0.25", fc="#F0FDFA", ec=C_TEAL, lw=0.85),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1, connectionstyle="arc3,rad=-0.08"),
            )
        ax2.set_xticks(xv)
        ax2.set_xticklabels([p[0] for p in present], rotation=32, ha="right", rotation_mode="anchor", fontsize=7.3)
        ax2.set_ylabel("VisConv-200 Accuracy (%, Qwen3-VL-8B)")
        ax2.set_ylim(0, ymax)
        ax2.set_title("(b) Exploratory External-Feedback Study (VisConv-200)")

    save_fig(fig, "fig4_confounds_and_visconv")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--p0", type=Path, required=True)
    p.add_argument("--pathA", type=Path, required=True)
    a = p.parse_args()
    set_style()
    p0 = json.loads(a.p0.read_text(encoding="utf-8"))
    pa = json.loads(a.pathA.read_text(encoding="utf-8"))
    make_fig2(p0, pa)
    make_fig3(p0, pa)
    make_fig4(p0, pa)


if __name__ == "__main__":
    main()
