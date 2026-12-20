#!/usr/bin/env python3
"""Preregistered ICML 2026 confirmatory statistical scorer with Holm-Bonferroni correction.

Frozen BEFORE executing any confirmatory evaluation stream.
Computes:
  - Exact two-sided binomial sign test p-values
  - 10,000-resample paired bootstrap 95% confidence intervals
  - Holm-Bonferroni step-down adjusted p-values (primary family & secondary family separately)
  - Full compute-parity accounting (calls, prompt_tokens, completion_tokens, latency_seconds)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.tf_ttcl_direct_runner import raw_final_answer


def exact_sign_test_two_sided(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign test p-value under H0: p = 0.5."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 20261220,
) -> tuple[float, float]:
    """Paired bootstrap 95% CI for mean(A - B) in percentage points."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("Mismatched or empty paired score arrays")
    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        means.append(100.0 * total / n)
    means.sort()
    lo = means[int(0.025 * n_resamples)]
    hi = means[int(0.975 * n_resamples)]
    return round(lo, 4), round(hi, 4)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(items):
        adj = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, adj)
        adjusted[name] = running_max
    return adjusted


def paired_comparison(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 20261220,
) -> dict[str, Any]:
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("Mismatched or empty paired score arrays")
    n = len(scores_a)
    mean_a = 100.0 * sum(scores_a) / n
    mean_b = 100.0 * sum(scores_b) / n
    wins = sum(1 for a, b in zip(scores_a, scores_b) if a > b + 1e-12)
    losses = sum(1 for a, b in zip(scores_a, scores_b) if b > a + 1e-12)
    ties = n - wins - losses
    p_val = exact_sign_test_two_sided(wins, losses)
    ci_lo, ci_hi = paired_bootstrap_ci(scores_a, scores_b, n_resamples=n_resamples, seed=seed)
    return {
        "n": n,
        "acc_a_pct": round(mean_a, 4),
        "acc_b_pct": round(mean_b, 4),
        "delta_pp": round(mean_a - mean_b, 4),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "discordant": wins + losses,
        "p_raw": p_val,
        "ci95_pp": [ci_lo, ci_hi],
    }


def normalize_mc_letter(text: str) -> str:
    raw = raw_final_answer(text or "") or (text or "").strip()
    m = re.search(r"\b([A-E])\b", raw.upper())
    return m.group(1) if m else raw.strip().upper()


def chartqa_relaxed_correct(pred: str, gold: str) -> float:
    """Standard ChartQA relaxed-5% numeric match or case-insensitive exact match."""
    p = (raw_final_answer(pred or "") or (pred or "")).strip()
    p = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", p).replace("\\%", "%").replace("\\$", "$").strip()
    p_str = p.rstrip(".").strip()
    g_str = str(gold).strip().rstrip(".").strip()
    if p_str.lower() == g_str.lower():
        return 1.0
    try:
        p_num = float(p_str.lstrip("$").rstrip("%").replace(",", "").strip())
        g_num = float(g_str.lstrip("$").rstrip("%").replace(",", "").strip())
        if g_num == 0.0:
            return 1.0 if abs(p_num) <= 1e-6 else 0.0
        return 1.0 if abs(p_num - g_num) / abs(g_num) <= 0.05 else 0.0
    except ValueError:
        return 0.0


def score_prediction_row(row: dict[str, Any], gold: Any, metric: str, arm: str = "tf_ttcl_mm_direct") -> float:
    if "arms" in row:
        final = row["arms"][arm].get("final_answer") or row["arms"][arm].get("answer") or ""
    else:
        final = row.get("final_answer") or row.get("answer") or ""
    if metric == "mc_em":
        return 1.0 if normalize_mc_letter(str(final)) == normalize_mc_letter(str(gold)) else 0.0
    if metric == "chartqa_relaxed":
        return chartqa_relaxed_correct(str(final), str(gold))
    raise ValueError(f"Unsupported metric: {metric}")


def summarize_compute(rows: Sequence[dict[str, Any]], arm: str = "tf_ttcl_mm_direct") -> dict[str, Any]:
    calls = 0
    prompt_tok = 0
    comp_tok = 0
    latency = 0.0
    for row in rows:
        part = row["arms"][arm] if "arms" in row else row
        usage = part["usage"]
        calls += int(usage.get("calls", len(part.get("calls", []))))
        prompt_tok += int(usage.get("prompt_tokens", 0))
        comp_tok += int(usage.get("completion_tokens", 0))
        latency += float(usage.get("latency_seconds", 0.0))
    return {
        "n": len(rows),
        "calls": calls,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "latency_seconds": round(latency, 2),
    }


def load_arm_scores(
    pred_path: Path,
    gold_by_id: dict[str, Any],
    ordered_ids: Sequence[str],
    metric: str,
    arm: str = "tf_ttcl_mm_direct",
) -> tuple[list[float], dict[str, Any]]:
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {str(r["sample_id"]): r for r in rows}
    missing = [sid for sid in ordered_ids if sid not in by_id]
    if missing:
        raise ValueError(f"{pred_path} missing {len(missing)} IDs, e.g. {missing[:3]}")
    ordered_rows = [by_id[sid] for sid in ordered_ids]
    scores = [score_prediction_row(r, gold_by_id[str(r["sample_id"])], metric, arm=arm) for r in ordered_rows]
    return scores, summarize_compute(ordered_rows, arm=arm)


def run_confirmatory_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Score a preregistered multi-model, multi-domain confirmatory JSON spec."""
    n_resamples = int(spec.get("bootstrap_resamples", 10000))
    seed = int(spec.get("seed", 20261220))

    per_cell: list[dict[str, Any]] = []
    pooled: dict[str, list[float]] = {}
    pooled_by_domain: dict[str, dict[str, list[float]]] = {}
    pooled_compute: dict[str, dict[str, Any]] = {}

    for cell in spec["cells"]:
        gold_path = Path(cell["gold_file"])
        gold_rows = [json.loads(s) for s in gold_path.read_text(encoding="utf-8").splitlines() if s.strip()]
        gold_by_id = {str(r["id"]): r["answer"] for r in gold_rows}
        ordered_ids = [str(r["id"]) for r in gold_rows]
        metric = str(cell["metric"])
        domain = str(cell["domain"])
        model = str(cell["model"])

        cell_scores: dict[str, list[float]] = {}
        cell_compute: dict[str, dict[str, Any]] = {}
        for arm_name, arm_cfg in cell["arms"].items():
            pred_path = Path(arm_cfg["predictions"])
            inner_arm = str(arm_cfg.get("arm", "tf_ttcl_mm_direct"))
            sc, comp = load_arm_scores(pred_path, gold_by_id, ordered_ids, metric, arm=inner_arm)
            cell_scores[arm_name] = sc
            cell_compute[arm_name] = comp
            if cell.get("include_in_primary_pool", True):
                pooled.setdefault(arm_name, []).extend(sc)
                pooled_by_domain.setdefault(domain, {}).setdefault(arm_name, []).extend(sc)
                agg = pooled_compute.setdefault(
                    arm_name, {"n": 0, "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_seconds": 0.0}
                )
                agg["n"] += comp["n"]
                agg["calls"] += comp["calls"]
                agg["prompt_tokens"] += comp["prompt_tokens"]
                agg["completion_tokens"] += comp["completion_tokens"]
                agg["latency_seconds"] = round(agg["latency_seconds"] + comp["latency_seconds"], 2)

        per_cell.append({
            "model": model,
            "domain": domain,
            "n": len(ordered_ids),
            "include_in_primary_pool": bool(cell.get("include_in_primary_pool", True)),
            "accuracies_pct": {k: round(100.0 * sum(v) / len(v), 4) for k, v in cell_scores.items()},
            "compute": cell_compute,
        })

    # Primary family: H1 (Auto-MM-TTCL Rec vs SC@10) and H2 (Auto-MM-TTCL Rec vs Auto-MM-TTCL Shuf)
    primary_comparisons: dict[str, dict[str, Any]] = {}
    if "auto_rec" in pooled and "sc10" in pooled:
        primary_comparisons["H1_auto_rec_vs_sc10"] = paired_comparison(
            pooled["auto_rec"], pooled["sc10"], n_resamples=n_resamples, seed=seed
        )
    if "auto_rec" in pooled and "auto_shuf" in pooled:
        primary_comparisons["H2_auto_rec_vs_auto_shuf"] = paired_comparison(
            pooled["auto_rec"], pooled["auto_shuf"], n_resamples=n_resamples, seed=seed + 1
        )
    primary_adj = holm_bonferroni({k: v["p_raw"] for k, v in primary_comparisons.items()})
    for k, adj_p in primary_adj.items():
        primary_comparisons[k]["p_holm"] = adj_p
        primary_comparisons[k]["significant_holm_0_05"] = adj_p < 0.05

    # Secondary family: SC@15 call-parity, literature baselines, and per-domain splits
    secondary_comparisons: dict[str, dict[str, Any]] = {}
    if "auto_rec" in pooled:
        for baseline in ("sc15", "mm_dynamic_cheatsheet", "mm_expel", "mm_remem", "greedy", "sc5"):
            if baseline in pooled:
                secondary_comparisons[f"S_auto_rec_vs_{baseline}"] = paired_comparison(
                    pooled["auto_rec"], pooled[baseline], n_resamples=n_resamples, seed=seed + 10
                )
        for dom, dmap in pooled_by_domain.items():
            if "auto_rec" in dmap and "sc10" in dmap:
                secondary_comparisons[f"S_domain_{dom}_vs_sc10"] = paired_comparison(
                    dmap["auto_rec"], dmap["sc10"], n_resamples=n_resamples, seed=seed + 20
                )
            if "auto_rec" in dmap and "auto_shuf" in dmap:
                secondary_comparisons[f"S_domain_{dom}_rec_vs_shuf"] = paired_comparison(
                    dmap["auto_rec"], dmap["auto_shuf"], n_resamples=n_resamples, seed=seed + 30
                )
    secondary_adj = holm_bonferroni({k: v["p_raw"] for k, v in secondary_comparisons.items()})
    for k, adj_p in secondary_adj.items():
        secondary_comparisons[k]["p_holm"] = adj_p
        secondary_comparisons[k]["significant_holm_0_05"] = adj_p < 0.05

    return {
        "preregistered_scorer_version": "icml2026_confirmatory_v1",
        "primary_n": len(pooled.get("auto_rec", [])),
        "primary_hypotheses": primary_comparisons,
        "secondary_hypotheses": secondary_comparisons,
        "pooled_accuracies_pct": {k: round(100.0 * sum(v) / len(v), 4) for k, v in pooled.items()},
        "pooled_compute": pooled_compute,
        "per_cell": per_cell,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Score preregistered ICML confirmatory streams with Holm-Bonferroni.")
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    spec = json.loads(a.spec.read_text(encoding="utf-8"))
    result = run_confirmatory_spec(spec)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
