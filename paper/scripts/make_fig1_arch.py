#!/usr/bin/env python3
"""Generate Figure 1: MM-TTCL Architecture, Information Isolation Boundary, and Primary Funnel.

Designed for Page 1 of the ICML manuscript (two-column full width).
Answers five reader questions at a single glance:
  1. When to read? (ACG disagreement gate: 921/1,200 early exit; 279/1,200 retrieve)
  2. Who sees historical images? (ONLY Verifier V; Solver is strictly isolated behind a red boundary)
  3. What enters Round-2 Solver? (Current image I_t + question q_t + verified rule text U_t ONLY)
  4. What if no rule passes? (71/1,200 lossless fallback to identical Adaptive SC@10)
  5. When to write & calibrate? (Strictly post-decision t -> t+1, labels_read=False, zero-label SDC)
"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parents[1] / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(
    ax, x, y, w, h, title, body="", *,
    fc="#F8FAFC", ec="#334155", lw=1.2, title_color="#0F172A", body_color="#1E293B",
    title_size=8.8, body_size=7.6, radius=0.014, ls="-", zorder=3, header_fc=None,
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(box)
    if header_fc:
        hh = min(h * 0.31, 0.068)
        hdr = FancyBboxPatch(
            (x, y + h - hh), w, hh,
            boxstyle=f"round,pad=0.004,rounding_size={radius * 0.75}",
            facecolor=header_fc, edgecolor="none", zorder=zorder + 0.2,
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2, y + h - hh / 2, title,
            ha="center", va="center", fontsize=title_size, fontweight="bold",
            color="white", zorder=zorder + 1,
        )
        if body:
            ax.text(
                x + w / 2, y + (h - hh) / 2, body,
                ha="center", va="center", fontsize=body_size, color=body_color,
                linespacing=1.30, zorder=zorder + 1,
            )
    else:
        if body:
            ax.text(
                x + w / 2, y + h * 0.72, title,
                ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color, zorder=zorder + 1,
            )
            ax.text(
                x + w / 2, y + h * 0.32, body,
                ha="center", va="center", fontsize=body_size, color=body_color,
                linespacing=1.28, zorder=zorder + 1,
            )
        else:
            ax.text(
                x + w / 2, y + h / 2, title,
                ha="center", va="center", fontsize=title_size, fontweight="bold",
                color=title_color, zorder=zorder + 1,
            )


def draw_arrow(
    ax, p1, p2, *, color="#334155", lw=1.5, ls="-", rad=0.0,
    label="", lpos=(0.5, 0.025), lcolor=None, lsize=7.6, zorder=4,
):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)
    if label:
        mx = p1[0] * (1 - lpos[0]) + p2[0] * lpos[0]
        my = p1[1] * (1 - lpos[0]) + p2[1] * lpos[0] + lpos[1]
        ax.text(
            mx, my, label, ha="center", va="center", fontsize=lsize,
            fontweight="bold", color=lcolor or color,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.94),
            zorder=zorder + 2,
        )


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(13.6, 5.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    C_NAVY = "#1E3A5F"
    C_BLUE = "#2563EB"
    C_TEAL = "#0F766E"
    C_AMBER = "#B45309"
    C_RED = "#B91C1C"
    C_SLATE = "#334155"
    C_MUTED = "#64748B"

    # ---- Zone backgrounds ----
    ax.add_patch(FancyBboxPatch(
        (0.010, 0.245), 0.226, 0.725,
        boxstyle="round,pad=0.005,rounding_size=0.018",
        fc="#F1F5F9", ec="#CBD5E1", lw=1.0, zorder=1,
    ))
    ax.text(0.123, 0.944, "1. Strictly Causal Memory  ($j < t$)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_NAVY, zorder=2)

    ax.add_patch(FancyBboxPatch(
        (0.258, 0.245), 0.344, 0.725,
        boxstyle="round,pad=0.005,rounding_size=0.018",
        fc="#EFF6FF", ec="#BFDBFE", lw=1.0, zorder=1,
    ))
    ax.text(0.430, 0.944, "2. Selective Read & Cross-Image Verification",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_BLUE, zorder=2)

    ax.add_patch(FancyBboxPatch(
        (0.656, 0.245), 0.334, 0.725,
        boxstyle="round,pad=0.005,rounding_size=0.018",
        fc="#F0FDFA", ec="#99F6E4", lw=1.0, zorder=1,
    ))
    ax.text(0.823, 0.944, "3. Isolated Round-2 Solver (TextInject)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_TEAL, zorder=2)

    # ---- RED VERTICAL INFORMATION ISOLATION WALL ----
    ax.plot([0.629, 0.629], [0.255, 0.955], color=C_RED, lw=2.2, ls="--", zorder=5)
    ax.text(
        0.629, 0.725, "ISOLATION WALL\n(No $I_j$ / $\\tau_j$ crosses)",
        ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_RED,
        rotation=90,
        bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec=C_RED, lw=1.0),
        zorder=6,
    )

    # ---- Zone 1: Top = Calibration, Bottom = Evidence Rule Store (direct Commit arrow!) ----
    draw_box(
        ax, 0.022, 0.635, 0.202, 0.270,
        "Zero-Label Calibration (cal50)",
        "• v1 (Auto): cosine $F_1$ gating\n"
        "• v2 (SDC): synthetic decoys\n"
        "  $J_{\\mathrm{gated}} = \\mathrm{TPR}_{\\geq\\theta} - \\mathrm{FPR}_{\\mathrm{decoy}}$\n"
        "• Abstain if separation fails",
        fc="#FFFBEB", ec=C_AMBER, lw=1.2, header_fc=C_AMBER, body_size=7.3,
    )
    draw_box(
        ax, 0.022, 0.285, 0.202, 0.305,
        "Evidence Rule Store $\\mathcal{R}_t$",
        "• Condition + Rule text $u_j$\n"
        "• Text-only vector $\\mathbf{e}_j = E(u_j)$\n"
        "• Historical image $I_j$ + trace $\\tau_j$\n"
        "• Scrubbed: no source Q / OCR",
        fc="white", ec=C_NAVY, lw=1.2, header_fc=C_NAVY, body_size=7.4,
    )

    # ---- Zone 2: Current Query -> ACG -> Multimodal Verifier ----
    draw_box(
        ax, 0.270, 0.745, 0.145, 0.160,
        "Current Query $(I_t, q_t)$",
        "Frozen VLM $M_\\theta$\n5-cand. ensemble\n(1 Greedy + 4 $T{=}0.7$)",
        fc="white", ec=C_BLUE, lw=1.2, title_color=C_NAVY, body_size=7.3,
    )
    draw_box(
        ax, 0.440, 0.745, 0.150, 0.160,
        "ACG Disagreement Gate",
        "Round-1 support $c_t \\in [1,5]$\n• $c_t{=}5$: Exit (921/1,200)\n• $c_t{<}5$: Read (279/1,200)",
        fc="#DBEAFE", ec=C_BLUE, lw=1.3, title_color=C_NAVY, body_size=7.2,
    )

    draw_box(
        ax, 0.270, 0.285, 0.320, 0.375,
        "Multimodal Verifier $\\mathcal{V}$ (EviVerify, $T{=}0$)",
        "1. Retrieve causal $r_j$ ($j{<}t$) with $\\cos(E(I_t,q_t), \\mathbf{e}_j) \\geq \\theta_{\\mathrm{cal}}$\n"
        "2. Verifier SEES BOTH images + trace:\n"
        "     Current $(I_t, q_t)$ + Historical $(I_j, \\tau_j)$ + Rule $u_j$\n"
        "3. Judges method transfer & grounding (NOT entities)\n"
        "4. Emits text-only verified rules $\\mathcal{U}_t$ ($\\leq$1 pos, $\\leq$1 neg)",
        fc="white", ec=C_BLUE, lw=1.4, header_fc=C_BLUE, body_size=7.5,
    )

    # ---- Zone 3: Early Exit + Branch A + Branch B ----
    draw_box(
        ax, 0.672, 0.755, 0.304, 0.150,
        "Early Exit ($c_t{=}5$, Unanimous) — 921 / 1,200",
        "Return Round-1 plurality $\\hat{y}_t = \\hat{a}_t^{(5)}$ directly (5 calls).\n"
        "Zero retrieval, zero verification, zero disruption.",
        fc="#ECFDF5", ec="#059669", lw=1.2, title_color="#065F46", body_size=7.4,
    )
    draw_box(
        ax, 0.672, 0.495, 0.304, 0.215,
        "Branch A: Rule-Conditioned Round 2 — 208 / 1,200",
        "Solver sees ONLY $(I_t, q_t, \\mathcal{U}_t)$ — NO historical $I_j$!\n"
        "5 Round-2 samples ($T{=}0.7$) $\\to$ 10-vote consensus.\n"
        "Primary audit: 208 injected (17W / 11L vs. indep. SC@10).",
        fc="white", ec=C_TEAL, lw=1.4, header_fc=C_TEAL, body_size=7.4,
    )
    draw_box(
        ax, 0.672, 0.285, 0.304, 0.175,
        "Branch B: Lossless Fallback ($\\mathcal{U}_t{=}\\emptyset$) — 71 / 1,200",
        "No rule passed $\\to$ identical stateless Adaptive SC@10.\n"
        "Primary audit: 71 plain (0W / 7L from indep. R1 drift).",
        fc="#F8FAFC", ec=C_MUTED, lw=1.2, ls="--", title_color=C_SLATE, body_size=7.3,
    )

    # ---- Bottom Strip: Strictly Post-Decision Write Loop ----
    draw_box(
        ax, 0.010, 0.030, 0.980, 0.165,
        "4. Strictly Post-Decision Distillation & Audit Contract (After $\\hat{y}_t$ Is Frozen, $t \\to t{+}1$; labels_read=False)",
        "• Write scope $W \\in$ {unanimous_only, hard_only, abstain} frozen on unlabeled cal50 before evaluation (current query $t$ NEVER reads $r_t$).\n"
        "• Distills visual checklist $u_t$ (JSON, $T{=}0.7$) + deterministic & VLM leakage checks + atomic SQLite commit with historical $(I_t, \\tau_t)$.\n"
        "• Core test via Fixed-Candidate Replay (Sec. 5.2): With locked Round-1 candidates, does real text rule $\\mathcal{U}_t$ beat plain Round-2, random rules, or $+I_j$?",
        fc="#FFF7ED", ec="#C2410C", lw=1.2, header_fc="#C2410C", body_size=7.4,
    )

    # ---- Crisp Non-Crossing Arrows ----
    draw_arrow(ax, (0.415, 0.825), (0.440, 0.825), color=C_BLUE, lw=1.5)
    draw_arrow(ax, (0.590, 0.840), (0.672, 0.840), color="#059669", lw=1.6, label="$c_t{=}5$", lpos=(0.48, 0.034), lcolor="#059669")
    draw_arrow(ax, (0.515, 0.745), (0.515, 0.660), color=C_BLUE, lw=1.6, label="$c_t{<}5$", lpos=(0.50, 0.0), lcolor=C_BLUE)
    # Calibration -> Verifier (top-left to verifier)
    draw_arrow(ax, (0.224, 0.700), (0.270, 0.560), color=C_AMBER, lw=1.5, rad=0.12, label="$\\theta_{\\mathrm{cal}}$", lpos=(0.52, 0.030), lcolor=C_AMBER)
    # Evidence Rule Store -> Verifier (bottom-left straight right to verifier!)
    draw_arrow(ax, (0.224, 0.435), (0.270, 0.435), color=C_NAVY, lw=1.6, label="$u_j, I_j, \\tau_j$", lpos=(0.50, 0.042), lcolor=C_NAVY)
    # Verifier -> Branch A (crossing red wall cleanly BELOW the red badge!)
    draw_arrow(ax, (0.590, 0.545), (0.672, 0.545), color=C_TEAL, lw=2.1, label="Text $\\mathcal{U}_t$", lpos=(0.50, 0.036), lcolor=C_TEAL)
    # Verifier -> Branch B
    draw_arrow(ax, (0.590, 0.370), (0.672, 0.370), color=C_MUTED, lw=1.5, ls="--", label="$\\mathcal{U}_t{=}\\emptyset$", lpos=(0.50, 0.036), lcolor=C_MUTED)
    # Zone 3 -> Bottom Post-Decision Write -> Directly up into Evidence Rule Store!
    draw_arrow(ax, (0.824, 0.285), (0.824, 0.195), color="#C2410C", lw=1.6, label="Frozen $\\hat{y}_t$", lpos=(0.50, 0.0))
    draw_arrow(ax, (0.123, 0.195), (0.123, 0.285), color="#C2410C", lw=1.6, label="Commit $r_t$", lpos=(0.50, 0.0))

    fig.tight_layout(pad=0.15)
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig1_mmttcl_architecture.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved polished fig1_mmttcl_architecture.{pdf,png}")


if __name__ == "__main__":
    main()
