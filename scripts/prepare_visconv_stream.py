#!/usr/bin/env python3
"""Generate VisConv-200: A Strictly Visual Non-Pretrained Continual SOP Convention Benchmark.

Constructs 4 visually distinct, high-resolution (768x576) workplace inspection domains
whose domain-specific Standard Operating Procedures (SOPs) are 100% visually grounded
in pixels (badges, hatching, colored edges, hollow/filled markers) and deliberately
orthogonal to default VLM pretraining heuristics:
  1. SensorPanel-SOP: 4 sensor gauges (A-D); ONLY blue-diamond-badged units are active;
     among active units select the LOWEST readout (decoy tallest red circle-badged bar).
  2. LedgerChart-SOP: 4 quarters (A-D), each with a solid blue bar and a diagonally
     hatched orange bar; hatched bars are DEDUCTIONS; select max NET (solid - hatched)
     (decoy max solid and max sum quarters differ from max net).
  3. RouteGraph-SOP: 4 terminals (A-D) reachable from START via 2-hop colored edges;
     GREEN edges carry a -15 priority credit; select min EFFECTIVE cost (raw - 15*green)
     (decoy min raw-weight path differs from min effective-cost path).
  4. SignalMatrix-SOP: 2x2 inspection board (quadrants A-D) with filled/hollow geometric
     markers; ONLY HOLLOW markers indicate defects; select quadrant with MOST hollow
     markers (decoy max total / max filled quadrant differs).

Outputs strictly label-isolated streams (`cal50`, `eval200` 4x50 recurrent blocks,
`evaluation_shuffled` 200) plus segregated `gold_offline/` and SHA-256 manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

DOMAINS = ("sensor_panel", "ledger_chart", "route_graph", "signal_matrix")
CHOICES = ["A", "B", "C", "D"]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def render_sensor_panel(rng: random.Random, out_png: Path) -> dict[str, Any]:
    """Domain 1: Active = blue diamond badge above bar; pick LOWEST active reading."""
    # Pick 2 active indices and 2 inactive indices
    idxs = [0, 1, 2, 3]
    rng.shuffle(idxs)
    active = set(idxs[:2])
    inactive = list(idxs[2:])
    # Construct values so that:
    #  - One inactive bar is the TALLEST overall (strong red decoy)
    #  - The other inactive bar is the LOWEST overall (or mid) so naive min/max both fail!
    # Wait: make naive MAX = inactive[0] (tallest, red), naive MIN = inactive[1] (lowest, gray/orange),
    # while active units sit in the middle and target = lower of the two active units!
    v_min_inact = rng.randint(14, 24)
    v_target = rng.randint(v_min_inact + 10, 46)
    v_other_act = rng.randint(v_target + 12, 70)
    v_max_inact = rng.randint(max(v_other_act + 12, 76), 96)

    act_list = sorted(active)
    rng.shuffle(act_list)
    target_idx = act_list[0]
    other_act_idx = act_list[1]
    vals = [0] * 4
    vals[target_idx] = v_target
    vals[other_act_idx] = v_other_act
    vals[inactive[0]] = v_max_inact
    vals[inactive[1]] = v_min_inact

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=120)
    ax.set_facecolor("#F8FAFC")
    colors = []
    for i in range(4):
        if i == inactive[0]:
            colors.append("#DC2626")  # bright red tall decoy
        elif i in active:
            colors.append("#3B82F6")
        else:
            colors.append("#94A3B8")
    x = np.arange(4)
    bars = ax.bar(x, vals, width=0.52, color=colors, edgecolor="#1E293B", linewidth=1.4, zorder=3)
    for i, (b, v) in enumerate(zip(bars, vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v}", ha="center", va="bottom",
                fontsize=12, fontweight="bold", color="#0F172A")
        # Draw badge at y = 107
        if i in active:
            ax.scatter([i], [107], marker="D", s=240, facecolor="#1D4ED8", edgecolor="#0F172A", linewidth=1.4, zorder=5)
        else:
            ax.scatter([i], [107], marker="o", s=240, facecolor="#CBD5E1", edgecolor="#475569", linewidth=1.4, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Unit {c}" for c in CHOICES], fontsize=12, fontweight="bold")
    ax.set_ylabel("Sensor Load Index", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.set_title("Facility-A Telemetry Monitor (SOP-1)", fontsize=13, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)

    return {
        "domain": "sensor_panel",
        "question": "According to the Facility-A Telemetry Monitor (SOP-1) visual inspection rule, which sensor unit (A, B, C, or D) requires priority intervention?",
        "choices": [f"Unit {c}" for c in CHOICES],
        "answer_letter": CHOICES[target_idx],
    }


def render_ledger_chart(rng: random.Random, out_png: Path) -> dict[str, Any]:
    """Domain 2: Orange hatched bar is a DEDUCTION; pick max NET = solid - hatched."""
    # Construct 4 quarters so:
    #  - target has highest net (solid - hatched)
    #  - decoy_solid has highest solid AND highest sum (solid + hatched)
    #  - remaining two have lower net, lower solid/sum
    while True:
        target_idx = rng.randrange(4)
        decoy_idx = (target_idx + rng.randint(1, 3)) % 4
        solid = [0] * 4
        hatched = [0] * 4
        # Target: moderate-high solid, very small hatched -> highest net
        solid[target_idx] = rng.randint(56, 72)
        hatched[target_idx] = rng.randint(6, 14)
        net_t = solid[target_idx] - hatched[target_idx]
        # Decoy: much higher solid AND high hatched -> max solid & max sum, but lower net!
        solid[decoy_idx] = rng.randint(solid[target_idx] + 10, 94)
        hatched[decoy_idx] = rng.randint(solid[decoy_idx] - net_t + 8, min(88, solid[decoy_idx] - 10))
        if hatched[decoy_idx] >= solid[decoy_idx] - 6 or solid[decoy_idx] - hatched[decoy_idx] >= net_t - 6:
            continue
        ok = True
        for i in range(4):
            if i in (target_idx, decoy_idx):
                continue
            solid[i] = rng.randint(35, solid[decoy_idx] - 4)
            hatched[i] = rng.randint(max(12, solid[i] - net_t + 8), max(14, solid[i] - 8))
            if solid[i] - hatched[i] >= net_t - 6 or hatched[i] >= solid[i] - 4:
                ok = False
                break
        if ok:
            break

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=120)
    ax.set_facecolor("#FFFFFF")
    x = np.arange(4)
    w = 0.34
    b1 = ax.bar(x - w / 2, solid, w, color="#0284C7", edgecolor="#0F172A", linewidth=1.2, label="Series I (Solid)", zorder=3)
    b2 = ax.bar(x + w / 2, hatched, w, color="#F97316", edgecolor="#0F172A", linewidth=1.2, hatch="///", label="Series II (Hatched)", zorder=3)
    for bar, v in zip(b1, solid):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#0369A1")
    for bar, v in zip(b2, hatched):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v}", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#C2410C")

    ax.set_xticks(x)
    ax.set_xticklabels([f"Quarter {c}" for c in CHOICES], fontsize=12, fontweight="bold")
    ax.set_ylabel("Ledger Units", fontsize=11, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="upper right", fontsize=10, frameon=True)
    ax.set_title("Division-C Quarterly Ledger Audit (SOP-2)", fontsize=13, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)

    return {
        "domain": "ledger_chart",
        "question": "Under the Division-C Quarterly Ledger Audit (SOP-2) evaluation rule, which quarter (A, B, C, or D) achieves the highest score?",
        "choices": [f"Quarter {c}" for c in CHOICES],
        "answer_letter": CHOICES[target_idx],
    }


def render_route_graph(rng: random.Random, out_png: Path) -> dict[str, Any]:
    """Domain 3: 4 terminals A-D from START via 2 hops; GREEN edge gives -15 credit; pick min effective cost."""
    while True:
        target_idx = rng.randrange(4)
        decoy_idx = (target_idx + rng.randint(1, 3)) % 4
        edges = []  # list of (w1, c1_green, w2, c2_green)
        ok = True
        raws = []
        effs = []
        for i in range(4):
            if i == target_idx:
                # Both hops green (credit -30), raw cost moderate (e.g., 38..48) -> eff 8..18
                w1 = rng.randint(18, 25)
                w2 = rng.randint(18, 25)
                g1, g2 = True, True
            elif i == decoy_idx:
                # Both hops gray (credit 0), raw cost LOWEST (e.g., 24..30) -> eff 24..30
                w1 = rng.randint(11, 15)
                w2 = rng.randint(12, 16)
                g1, g2 = False, False
            else:
                g1 = rng.choice([True, False])
                g2 = False
                w1 = rng.randint(18, 30)
                w2 = rng.randint(18, 30)
            raw = w1 + w2
            eff = raw - 15 * (int(g1) + int(g2))
            edges.append((w1, g1, w2, g2))
            raws.append(raw)
            effs.append(eff)
        # Ensure target is strictly minimum effective cost (by >= 6) AND decoy is strictly minimum raw cost (by >= 4)
        if (
            effs[target_idx] + 6 <= min(effs[j] for j in range(4) if j != target_idx)
            and raws[decoy_idx] + 4 <= min(raws[j] for j in range(4) if j != decoy_idx)
        ):
            break

    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=120)
    ax.set_facecolor("#F8FAFC")
    start_xy = (0.8, 2.5)
    ys = [4.0, 3.0, 2.0, 1.0]

    # Draw START node
    ax.add_patch(patches.Circle(start_xy, 0.36, facecolor="#1E293B", edgecolor="#0F172A", linewidth=1.6, zorder=5))
    ax.text(start_xy[0], start_xy[1], "START", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold", zorder=6)

    for i, (y, (w1, g1, w2, g2)) in enumerate(zip(ys, edges)):
        mid_xy = (3.2, y)
        end_xy = (5.6, y)
        col1 = "#16A34A" if g1 else "#64748B"
        col2 = "#16A34A" if g2 else "#64748B"
        lw1 = 3.2 if g1 else 2.0
        lw2 = 3.2 if g2 else 2.0

        # Edge 1
        ax.annotate("", xy=(mid_xy[0] - 0.32, mid_xy[1]), xytext=(start_xy[0] + 0.34, start_xy[1]),
                    arrowprops=dict(arrowstyle="-|>", color=col1, lw=lw1), zorder=3)
        mx1, my1 = (start_xy[0] + mid_xy[0]) / 2, (start_xy[1] + mid_xy[1]) / 2
        ax.text(mx1, my1 + 0.14, f"{w1}", ha="center", va="center", fontsize=10.5, fontweight="bold",
                color=col1, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col1, lw=1.0), zorder=6)

        # Mid relay node
        ax.add_patch(patches.Circle(mid_xy, 0.28, facecolor="#E2E8F0", edgecolor="#334155", linewidth=1.4, zorder=5))
        ax.text(mid_xy[0], mid_xy[1], f"R{i+1}", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A", zorder=6)

        # Edge 2
        ax.annotate("", xy=(end_xy[0] - 0.34, end_xy[1]), xytext=(mid_xy[0] + 0.30, mid_xy[1]),
                    arrowprops=dict(arrowstyle="-|>", color=col2, lw=lw2), zorder=3)
        mx2, my2 = (mid_xy[0] + end_xy[0]) / 2, y
        ax.text(mx2, my2 + 0.22, f"{w2}", ha="center", va="center", fontsize=10.5, fontweight="bold",
                color=col2, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=col2, lw=1.0), zorder=6)

        # Terminal node
        ax.add_patch(patches.FancyBboxPatch((end_xy[0] - 0.32, end_xy[1] - 0.25), 0.64, 0.50,
                                            boxstyle="round,pad=0.06", facecolor="#DBEAFE", edgecolor="#1D4ED8", linewidth=1.6, zorder=5))
        ax.text(end_xy[0], end_xy[1], CHOICES[i], ha="center", va="center", fontsize=12, fontweight="bold", color="#1E3A8A", zorder=6)

    ax.set_xlim(0, 6.4)
    ax.set_ylim(0.3, 4.8)
    ax.axis("off")
    ax.set_title("Ops-B Logistics Routing Graph (SOP-3)", fontsize=13, fontweight="bold", pad=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)

    return {
        "domain": "route_graph",
        "question": "Under the Ops-B Logistics Routing Graph (SOP-3) dispatch rule, which terminal node (A, B, C, or D) should be selected from START?",
        "choices": [f"Terminal {c}" for c in CHOICES],
        "answer_letter": CHOICES[target_idx],
    }


def render_signal_matrix(rng: random.Random, out_png: Path) -> dict[str, Any]:
    """Domain 4: 2x2 quadrants A-D with filled & hollow shapes; pick quadrant with MOST HOLLOW shapes."""
    target_idx = rng.randrange(4)
    decoy_idx = (target_idx + rng.randint(1, 3)) % 4
    hollow_counts = [0] * 4
    filled_counts = [0] * 4

    hollow_counts[target_idx] = rng.randint(4, 5)
    filled_counts[target_idx] = rng.randint(0, 1)  # total 4-6 (low total, highest hollow!)

    hollow_counts[decoy_idx] = rng.randint(0, 1)
    filled_counts[decoy_idx] = rng.randint(7, 8)   # total 7-9 (highest total & filled decoy!)

    for i in range(4):
        if i in (target_idx, decoy_idx):
            continue
        hollow_counts[i] = rng.randint(1, hollow_counts[target_idx] - 2)
        filled_counts[i] = rng.randint(3, 5)

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.8), dpi=120)
    fig.suptitle("Lab-D Optical Inspection Board (SOP-4)", fontsize=13, fontweight="bold", y=0.97)
    coords_grid = [(cx, cy) for cy in (0.76, 0.48, 0.20) for cx in (0.22, 0.50, 0.78)]

    for i, ax in enumerate(axes.flat):
        ax.set_facecolor("#F8FAFC")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.5)
        ax.set_title(f"Quadrant {CHOICES[i]}", fontsize=11.5, fontweight="bold", pad=4)

        slots = list(coords_grid)
        rng.shuffle(slots)
        n_h = hollow_counts[i]
        n_f = filled_counts[i]
        for cx, cy in slots[:n_h]:
            mk = rng.choice(["o", "s"])
            ax.scatter([cx], [cy], marker=mk, s=260, facecolor="white", edgecolor="#DC2626", linewidth=2.4, zorder=4)
        for cx, cy in slots[n_h:n_h + n_f]:
            mk = rng.choice(["o", "^"])
            ax.scatter([cx], [cy], marker=mk, s=240, facecolor="#1D4ED8", edgecolor="#0F172A", linewidth=1.2, zorder=4)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=120)
    plt.close(fig)

    return {
        "domain": "signal_matrix",
        "question": "Under the Lab-D Optical Inspection Board (SOP-4) defect rule, which quadrant (A, B, C, or D) has the highest alert priority?",
        "choices": [f"Quadrant {c}" for c in CHOICES],
        "answer_letter": CHOICES[target_idx],
    }


RENDERERS = {
    "sensor_panel": render_sensor_panel,
    "ledger_chart": render_ledger_chart,
    "route_graph": render_route_graph,
    "signal_matrix": render_signal_matrix,
}


def build_split(
    out_dir: Path,
    split_name: str,
    domain_counts: list[tuple[str, int]],
    seed: int,
    *,
    shuffle_order: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    img_dir = out_dir / split_name / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    inf_rows: list[dict[str, Any]] = []
    gold_rows: list[dict[str, Any]] = []

    idx = 0
    for dom, cnt in domain_counts:
        for k in range(cnt):
            sid = f"visconv_{split_name}_{dom}_{k:03d}"
            img_name = f"{sid}.png"
            img_path = img_dir / img_name
            meta = RENDERERS[dom](rng, img_path)
            inf_rows.append(
                {
                    "id": sid,
                    "dataset": "visconv_mc",
                    "question": meta["question"],
                    "choices": meta["choices"],
                    "image": img_name,
                    "metadata": {"domain": dom, "split": split_name},
                }
            )
            gold_rows.append(
                {
                    "id": sid,
                    "domain": dom,
                    "answer": meta["answer_letter"].lower(),
                }
            )
            idx += 1

    if shuffle_order:
        order = list(range(len(inf_rows)))
        rng.shuffle(order)
        inf_rows = [inf_rows[i] for i in order]
        gold_rows = [gold_rows[i] for i in order]

    inf_path = out_dir / split_name / "inference.jsonl"
    inf_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in inf_rows) + "\n", encoding="utf-8")
    gold_dir = out_dir / "gold_offline"
    gold_dir.mkdir(parents=True, exist_ok=True)
    gold_path = gold_dir / f"{split_name}_gold.jsonl"
    gold_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in gold_rows) + "\n", encoding="utf-8")
    return inf_rows, gold_rows


def main() -> None:
    p = argparse.ArgumentParser(description="Build VisConv-200 continual SOP convention benchmark.")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261225)
    p.add_argument("--cal-per-domain", type=int, default=12)
    p.add_argument("--eval-per-domain", type=int, default=50)
    a = p.parse_args()

    a.output.mkdir(parents=True, exist_ok=True)
    # cal48 (4 x 12) + 2 extras = cal50
    cal_counts = [(DOMAINS[0], a.cal_per_domain + 1), (DOMAINS[1], a.cal_per_domain + 1),
                  (DOMAINS[2], a.cal_per_domain), (DOMAINS[3], a.cal_per_domain)]
    eval_counts = [(d, a.eval_per_domain) for d in DOMAINS]

    build_split(a.output, "calibration", cal_counts, a.seed + 1, shuffle_order=False)
    eval_inf, eval_gold = build_split(a.output, "evaluation", eval_counts, a.seed + 2, shuffle_order=False)

    # Shuffled order of the EXACT same evaluation images/questions (for strict H2 order causality!)
    shuf_dir = a.output / "evaluation_shuffled"
    shuf_img = shuf_dir / "images"
    shuf_img.mkdir(parents=True, exist_ok=True)
    order = list(range(len(eval_inf)))
    random.Random(a.seed + 99).shuffle(order)
    shuf_inf = [eval_inf[i] for i in order]
    shuf_gold = [eval_gold[i] for i in order]
    for row in shuf_inf:
        src = a.output / "evaluation" / "images" / row["image"]
        dst = shuf_img / row["image"]
        if not dst.exists():
            dst.symlink_to(src)
    (shuf_dir / "inference.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in shuf_inf) + "\n", encoding="utf-8")
    (a.output / "gold_offline" / "evaluation_shuffled_gold.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in shuf_gold) + "\n", encoding="utf-8"
    )

    manifest = {
        "dataset": "visconv_mc",
        "seed": a.seed,
        "domains": list(DOMAINS),
        "labels_read": False,
        "counts": {"calibration": sum(c for _, c in cal_counts), "evaluation": len(eval_inf)},
        "sha256": {
            "calibration_inference": _sha256_file(a.output / "calibration/inference.jsonl"),
            "evaluation_inference": _sha256_file(a.output / "evaluation/inference.jsonl"),
            "evaluation_gold": _sha256_file(a.output / "gold_offline/evaluation_gold.jsonl"),
            "evaluation_shuffled_inference": _sha256_file(shuf_dir / "inference.jsonl"),
            "evaluation_shuffled_gold": _sha256_file(a.output / "gold_offline/evaluation_shuffled_gold.jsonl"),
        },
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
