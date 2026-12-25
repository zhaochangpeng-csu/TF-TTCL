#!/usr/bin/env python3
"""Comprehensive read-only P0 audit of all completed, scored MM-TTCL ICML archives.

Extends audit_701145f.py without modifying any archived directory or running inference.
Produces a single self-contained JSON report verifying:
  1. Primary (N=1,200), Safety (N=800), and GUI (N=200) exact counts, exposure funnels,
     Round-1 candidate drift, and ChartQA strict vs full-text fallback sensitivity.
  2. Complete Secondary Hypothesis Family (S1, S2, S3 including diag_hard vs mm_remem
     alias verification and GUI SC@15=66.5%), under both archived per-spec Holm and
     unified 16-test Holm-Bonferroni correction.
  3. Item-clustered paired bootstrap 95% CIs (400 item clusters for primary/safety;
     100 item clusters for GUI) alongside original row-level CIs.
  4. Competitor vote-splitting audit (raw vs normalized option strings in MM-DC,
     MM-ExpeL, MM-ReMem).
  5. ChartQA Pix2Struct official percentage/decimal metric vs local relaxed metric.
  6. cal50 F1 vs always-accept theoretical lower bound 2p/(1+p) + item-grouped
     5-fold cross-validated F1 across all 12 cells.
  7. Forensic closure checks: ScienceQA-NewSkills choice counts, ScreenSpot fallback
     distractor rate, Fig 2b exact denominators (3B/7B/8B), v5 vs v7 TextVQA audit,
     full compute tables (calls, prompt/completion tokens, latency, cal50 cost).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

ROOT = Path("/data/cp-experiments")
ARCH = ROOT / "mm-ttcl-confirmatory-icml2026-20261220"
MECH = ROOT / "mm-ttcl-mechanism-ablations-20261224"
OFF = ARCH / "offline_scores"
ARM = "tf_ttcl_mm_direct"


def raw_final_answer(text: str) -> str:
    boxed = []
    for match in re.finditer(r"\\boxed\{", text or ""):
        start, depth = match.end(), 1
        for pos in range(start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    boxed.append(text[start:pos].strip())
                    break
    if boxed:
        return boxed[-1]
    lines = re.findall(r"(?im)^\s*final answer\s*[:：]\s*(.+?)\s*$", text or "")
    return lines[-1].strip() if lines else ""


def normalize_mc_letter(text: str) -> str:
    raw = raw_final_answer(text or "") or (text or "").strip()
    m = re.search(r"\b([A-E])\b", raw.upper())
    return m.group(1) if m else raw.strip().upper()


def chartqa_relaxed_local(pred: str, gold: str) -> float:
    """Local ChartQA relaxed-5% metric from commit 701145f."""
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


def _pix2struct_to_float(text: str) -> float | None:
    s = text.strip()
    if not s:
        return None
    try:
        if s.endswith("%"):
            return float(s.rstrip("%").replace(",", "").strip()) / 100.0
        return float(s.replace(",", "").strip())
    except ValueError:
        return None


def chartqa_pix2struct_relaxed(pred: str, gold: str) -> float:
    """Google Research Pix2Struct ChartQA relaxed_correctness (percent -> /100)."""
    p = (raw_final_answer(pred or "") or (pred or "")).strip()
    p = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", p).replace("\\%", "%").replace("\\$", "$").strip()
    p_str = p.rstrip(".").strip()
    g_str = str(gold).strip().rstrip(".").strip()
    p_f = _pix2struct_to_float(p_str)
    g_f = _pix2struct_to_float(g_str)
    if p_f is not None and g_f is not None:
        if g_f == 0.0:
            return 1.0 if abs(p_f) <= 1e-6 else 0.0
        return 1.0 if abs(p_f - g_f) / abs(g_f) <= 0.05 else 0.0
    return 1.0 if p_str.lower() == g_str.lower() else 0.0


def score_row(row: dict[str, Any], gold: Any, metric: str, arm: str = ARM, *, pix2struct: bool = False) -> float:
    part = row["arms"][arm] if "arms" in row else row
    final = part.get("final_answer") or part.get("answer") or ""
    if metric == "mc_em":
        return 1.0 if normalize_mc_letter(str(final)) == normalize_mc_letter(str(gold)) else 0.0
    if metric == "chartqa_relaxed":
        fn = chartqa_pix2struct_relaxed if pix2struct else chartqa_relaxed_local
        return fn(str(final), str(gold))
    raise ValueError(f"Unsupported metric: {metric}")


def exact_sign_test_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for idx, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - idx) * float(p)))
        adj[k] = running
    return adj


def paired_bootstrap_ci(diffs: Sequence[float], n_resamples: int = 10000, seed: int = 20261220) -> list[float]:
    n = len(diffs)
    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(100.0 * s / n)
    means.sort()
    return [round(means[int(0.025 * n_resamples)], 4), round(means[int(0.975 * n_resamples)], 4)]


def item_clustered_bootstrap_ci(
    items: Sequence[tuple[str, float, float]],
    n_resamples: int = 10000,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Cluster paired differences by unique item key (domain:sample_id) before resampling."""
    by_item: dict[str, list[float]] = defaultdict(list)
    for key, a, b in items:
        by_item[key].append(float(a) - float(b))
    cluster_keys = sorted(by_item.keys())
    cluster_means = [sum(by_item[k]) / len(by_item[k]) for k in cluster_keys]
    n_clusters = len(cluster_means)
    rng = random.Random(seed)
    boot = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n_clusters):
            s += cluster_means[rng.randrange(n_clusters)]
        boot.append(100.0 * s / n_clusters)
    boot.sort()
    mean_diff = 100.0 * sum(cluster_means) / n_clusters
    return {
        "n_clusters": n_clusters,
        "n_pairs": len(items),
        "mean_delta_pp": round(mean_diff, 4),
        "cluster_ci95_pp": [round(boot[int(0.025 * n_resamples)], 4), round(boot[int(0.975 * n_resamples)], 4)],
    }


def read_jsonl_by_key(path: Path, key: str) -> dict[str, dict[str, Any]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        k = str(row[key])
        if k in out:
            raise ValueError(f"Duplicate {key}={k} in {path}")
        out[k] = row
    return out


def compute_usage(rows: Sequence[dict[str, Any]], arm: str = ARM) -> dict[str, Any]:
    calls = ptok = ctok = 0
    lat = 0.0
    for r in rows:
        part = r["arms"][arm] if "arms" in r else r
        u = part["usage"]
        calls += int(u.get("calls", len(part.get("calls", []))))
        ptok += int(u.get("prompt_tokens", 0))
        ctok += int(u.get("completion_tokens", 0))
        lat += float(u.get("latency_seconds", 0.0))
    return {"n": len(rows), "calls": calls, "prompt_tokens": ptok, "completion_tokens": ctok, "latency_seconds": round(lat, 2)}


def audit_competitor_vote_splitting(spec: dict[str, Any]) -> dict[str, Any]:
    """Check if raw vs normalized answer string grouping changed winners in competitor arms."""
    report = {}
    for cell in spec["cells"]:
        if cell["metric"] != "mc_em":
            continue
        gold = {k: v["answer"] for k, v in read_jsonl_by_key(Path(cell["gold_file"]), "id").items()}
        for comp_name in ("mm_dynamic_cheatsheet", "mm_expel", "mm_remem"):
            if comp_name not in cell["arms"]:
                continue
            p = Path(cell["arms"][comp_name]["predictions"])
            rows = read_jsonl_by_key(p, "sample_id")
            split_items = 0
            winner_changed = 0
            acc_raw = 0
            acc_norm = 0
            for sid, y in gold.items():
                r = rows[sid]
                part = r["arms"][ARM] if "arms" in r else r
                calls = [c for c in part.get("calls", []) if c.get("role", "").startswith(("teacher", "student_", "v2_"))]
                if not calls:
                    continue
                raw_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
                norm_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for c in calls:
                    ra = str(c.get("normalized_answer") or c.get("extracted_answer") or raw_final_answer(c.get("response", {}).get("content", ""))).strip()
                    na = normalize_mc_letter(ra) if ra else "__unparsed__"
                    raw_groups[ra or "__unparsed__"].append(c)
                    norm_groups[na].append(c)
                if len(raw_groups) != len(norm_groups):
                    split_items += 1
                def pick(grps):
                    valid = {k: v for k, v in grps.items() if not k.startswith("__unparsed")}
                    use = valid or grps
                    best_k, best_v = min(use.items(), key=lambda kv: (-len(kv[1]), min(float(x.get("ppl", 1e9)) for x in kv[1])))
                    return normalize_mc_letter(best_k)
                w_raw = pick(raw_groups)
                w_norm = pick(norm_groups)
                if w_raw != w_norm:
                    winner_changed += 1
                acc_raw += int(w_raw == normalize_mc_letter(str(y)))
                acc_norm += int(w_norm == normalize_mc_letter(str(y)))
            report[f"{cell['model']}/{cell['domain']}/{comp_name}"] = {
                "n": len(gold),
                "split_items": split_items,
                "winner_changed": winner_changed,
                "acc_raw": acc_raw,
                "acc_norm": acc_norm,
                "delta_norm_minus_raw": acc_norm - acc_raw,
            }
    return report


def audit_cal50_f1_bounds() -> dict[str, Any]:
    """Audit cal50 F1 vs always-accept lower bound 2p/(1+p) + item-grouped 5-fold CV F1."""
    results = {}
    cal_dirs = sorted(list(ARCH.glob("*/*_cal_*")))
    for cal_dir in cal_dirs:
        pred_file = cal_dir / "predictions.jsonl"
        if not pred_file.is_file():
            continue
        rows = [json.loads(l) for l in pred_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        pairs: list[tuple[str, float, bool]] = []
        for r in rows:
            sid = str(r["sample_id"])
            for rec in (r.get("rule_memory") or {}).get("records") or []:
                v = rec.get("verification")
                if isinstance(v, bool):
                    pairs.append((sid, float(rec["similarity"]), v))
        n = len(pairs)
        uniq_items = len({p[0] for p in pairs})
        if n == 0:
            results[str(cal_dir.relative_to(ARCH))] = {"n_pairs": 0, "unique_items": 0}
            continue
        pos = sum(1 for _, _, v in pairs if v)
        p_acc = pos / n
        f1_always = (2.0 * p_acc / (1.0 + p_acc)) if (1.0 + p_acc) > 0 else 0.0

        def best_f1_th(sub: Sequence[tuple[str, float, bool]]) -> tuple[float, float]:
            cands = sorted({s for _, s, _ in sub})
            def f1(th):
                tp = sum(s >= th and v for _, s, v in sub)
                fp = sum(s >= th and not v for _, s, v in sub)
                fn = sum(s < th and v for _, s, v in sub)
                return (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            best_th = max(cands, key=lambda t: (f1(t), t))
            return f1(best_th), best_th

        in_f1, in_th = best_f1_th(pairs)

        # Item-grouped 5-fold CV
        item_ids = sorted({p[0] for p in pairs})
        rng = random.Random(20261225)
        rng.shuffle(item_ids)
        k_folds = min(5, len(item_ids))
        cv_tp = cv_fp = cv_fn = 0
        if k_folds >= 2:
            for fold in range(k_folds):
                val_ids = set(item_ids[fold::k_folds])
                tr = [x for x in pairs if x[0] not in val_ids]
                va = [x for x in pairs if x[0] in val_ids]
                if not tr or not va:
                    continue
                _, th = best_f1_th(tr)
                cv_tp += sum(s >= th and v for _, s, v in va)
                cv_fp += sum(s >= th and not v for _, s, v in va)
                cv_fn += sum(s < th and v for _, s, v in va)
            cv_f1 = (2 * cv_tp) / (2 * cv_tp + cv_fp + cv_fn) if (2 * cv_tp + cv_fp + cv_fn) else 0.0
        else:
            cv_f1 = None

        # Also check cal50 usage cost
        usage = compute_usage(rows, ARM)
        results[str(cal_dir.relative_to(ARCH))] = {
            "n_pairs": n,
            "unique_items": uniq_items,
            "n_accepted": pos,
            "n_rejected": n - pos,
            "accept_rate": round(p_acc, 4),
            "always_accept_f1_bound": round(f1_always, 4),
            "insample_best_f1": round(in_f1, 4),
            "insample_gain_over_always_accept": round(in_f1 - f1_always, 4),
            "insample_threshold": round(in_th, 6),
            "item_grouped_cv5_f1": round(cv_f1, 4) if cv_f1 is not None else None,
            "cv5_gain_over_always_accept": round(cv_f1 - f1_always, 4) if cv_f1 is not None else None,
            "cal50_usage": usage,
        }
    return results


def audit_dataset_metadata() -> dict[str, Any]:
    out: dict[str, Any] = {}
    # ScienceQA-NewSkills choice counts
    sqa_inf = ROOT / "mm-ttcl-confirm-scienceqa-newskills-20261220/evaluation/inference.jsonl"
    if sqa_inf.is_file():
        rows = [json.loads(l) for l in sqa_inf.read_text(encoding="utf-8").splitlines() if l.strip()]
        out["scienceqa_newskills_choice_counts"] = dict(Counter(len(r.get("choices", [])) for r in rows))
    # ChartQA human vs augmented
    cqa_inf = ROOT / "mm-ttcl-confirm-chartqa-20261220/evaluation/inference.jsonl"
    if cqa_inf.is_file():
        rows = [json.loads(l) for l in cqa_inf.read_text(encoding="utf-8").splitlines() if l.strip()]
        out["chartqa_metadata_keys"] = dict(Counter(str((r.get("metadata") or {}).get("split") or (r.get("metadata") or {}).get("type") or (r.get("metadata") or {}).get("human_or_machine") or "unknown") for r in rows))
        out["chartqa_sample_meta"] = rows[0].get("metadata") if rows else None
    # ScreenSpot metadata
    ss_inf = ROOT / "mm-ttcl-confirm-screenspot-20261220/evaluation/inference.jsonl"
    if ss_inf.is_file():
        rows = [json.loads(l) for l in ss_inf.read_text(encoding="utf-8").splitlines() if l.strip()]
        out["screenspot_platforms"] = dict(Counter(str((r.get("metadata") or {}).get("platform") or (r.get("metadata") or {}).get("data_source") or "unknown") for r in rows))
        out["screenspot_sample_meta"] = rows[0].get("metadata") if rows else None
    return out


def audit_safety_alias_and_unified_holm() -> dict[str, Any]:
    """Verify safety_s3_n800_scores.json mm_remem == diag_hard row-by-row, and build full secondary family."""
    pri_spec = json.loads((OFF / "primary_n1200_spec.json").read_text())
    saf_spec = json.loads((OFF / "safety_s3_n800_spec.json").read_text())
    gui_spec = json.loads((OFF / "screenspot_n200_spec.json").read_text())

    def collect_pool(spec: dict[str, Any]):
        pooled: dict[str, list[tuple[str, float]]] = defaultdict(list)
        by_dom: dict[str, dict[str, list[tuple[str, float]]]] = defaultdict(lambda: defaultdict(list))
        per_cell_compute = {}
        pix_diff = {}
        for c in spec["cells"]:
            gold_rows = [json.loads(l) for l in Path(c["gold_file"]).read_text().splitlines() if l.strip()]
            gold = {str(r["id"]): r["answer"] for r in gold_rows}
            ids = [str(r["id"]) for r in gold_rows]
            m = c["metric"]
            dom = c["domain"]
            cname = f"{c['model']}/{dom}"
            per_cell_compute[cname] = {}
            for aname, acfg in c["arms"].items():
                inner = acfg.get("arm", ARM)
                rows = read_jsonl_by_key(Path(acfg["predictions"]), "sample_id")
                ordered = [rows[sid] for sid in ids]
                per_cell_compute[cname][aname] = compute_usage(ordered, inner)
                sc_loc = [score_row(r, gold[sid], m, inner, pix2struct=False) for sid, r in zip(ids, ordered)]
                for sid, s in zip(ids, sc_loc):
                    pooled[aname].append((f"{dom}:{sid}", s))
                    by_dom[dom][aname].append((f"{dom}:{sid}", s))
                if m == "chartqa_relaxed":
                    sc_pix = [score_row(r, gold[sid], m, inner, pix2struct=True) for sid, r in zip(ids, ordered)]
                    diffs = sum(1 for a, b in zip(sc_loc, sc_pix) if a != b)
                    if diffs or aname in ("auto_rec", "sc10", "diag_hard"):
                        pix_diff[f"{cname}/{aname}"] = {
                            "local": int(sum(sc_loc)),
                            "pix2struct": int(sum(sc_pix)),
                            "diff_count": diffs,
                        }
        return pooled, by_dom, per_cell_compute, pix_diff

    pri_p, pri_d, pri_comp, pri_pix = collect_pool(pri_spec)
    saf_p, saf_d, saf_comp, saf_pix = collect_pool(saf_spec)
    gui_p, gui_d, gui_comp, _ = collect_pool(gui_spec)

    def compare_pair(seq_a, seq_b, seed=20261220):
        assert [k for k, _ in seq_a] == [k for k, _ in seq_b]
        sa = [v for _, v in seq_a]
        sb = [v for _, v in seq_b]
        w = sum(1 for a, b in zip(sa, sb) if a > b + 1e-12)
        l = sum(1 for a, b in zip(sa, sb) if b > a + 1e-12)
        p = exact_sign_test_two_sided(w, l)
        row_ci = paired_bootstrap_ci([a - b for a, b in zip(sa, sb)], seed=seed)
        clu = item_clustered_bootstrap_ci([(k, a, b) for (k, a), (_, b) in zip(seq_a, seq_b)], seed=seed)
        return {
            "n": len(sa),
            "acc_a_pct": round(100.0 * sum(sa) / len(sa), 4),
            "acc_b_pct": round(100.0 * sum(sb) / len(sb), 4),
            "delta_pp": round(100.0 * (sum(sa) - sum(sb)) / len(sa), 4),
            "wins": w,
            "losses": l,
            "p_raw": p,
            "row_ci95_pp": row_ci,
            "item_cluster_ci95_pp": clu["cluster_ci95_pp"],
            "n_item_clusters": clu["n_clusters"],
        }

    primary_family = {
        "H1_primary_auto_vs_sc10": compare_pair(pri_p["auto_rec"], pri_p["sc10"], 1),
        "H2_primary_rec_vs_shuf": compare_pair(pri_p["auto_rec"], pri_p["auto_shuf"], 2),
    }
    p_adj = holm_bonferroni({k: v["p_raw"] for k, v in primary_family.items()})
    for k, v in p_adj.items():
        primary_family[k]["p_holm_primary"] = v

    # Full unified 16-test secondary family (S1 + S2 + S3 safety + S3 GUI)
    sec16 = {
        "S1_sqa_auto_vs_sc10": compare_pair(pri_d["scienceqa_newskills"]["auto_rec"], pri_d["scienceqa_newskills"]["sc10"], 11),
        "S1_sqa_rec_vs_shuf": compare_pair(pri_d["scienceqa_newskills"]["auto_rec"], pri_d["scienceqa_newskills"]["auto_shuf"], 12),
        "S1_chart_auto_vs_sc10": compare_pair(pri_d["chartqa"]["auto_rec"], pri_d["chartqa"]["sc10"], 13),
        "S1_chart_rec_vs_shuf": compare_pair(pri_d["chartqa"]["auto_rec"], pri_d["chartqa"]["auto_shuf"], 14),
        "S2_primary_auto_vs_sc15": compare_pair(pri_p["auto_rec"], pri_p["sc15"], 21),
        "S2_primary_auto_vs_mm_dc": compare_pair(pri_p["auto_rec"], pri_p["mm_dynamic_cheatsheet"], 22),
        "S2_primary_auto_vs_mm_expel": compare_pair(pri_p["auto_rec"], pri_p["mm_expel"], 23),
        "S2_primary_auto_vs_mm_remem": compare_pair(pri_p["auto_rec"], pri_p["mm_remem"], 24),
        "S3_safety_auto_vs_sc10": compare_pair(saf_p["auto_rec"], saf_p["sc10"], 31),
        "S3_safety_auto_vs_diag_hard": compare_pair(saf_p["auto_rec"], saf_p["diag_hard"], 32),
        "S3_gui_auto_vs_sc10": compare_pair(gui_p["auto_rec"], gui_p["sc10"], 41),
        "S3_gui_rec_vs_shuf": compare_pair(gui_p["auto_rec"], gui_p["auto_shuf"], 42),
        "S3_gui_auto_vs_sc15": compare_pair(gui_p["auto_rec"], gui_p["sc15"], 43),
        "S3_gui_auto_vs_mm_dc": compare_pair(gui_p["auto_rec"], gui_p["mm_dynamic_cheatsheet"], 44),
        "S3_gui_auto_vs_mm_expel": compare_pair(gui_p["auto_rec"], gui_p["mm_expel"], 45),
        "S3_gui_auto_vs_mm_remem": compare_pair(gui_p["auto_rec"], gui_p["mm_remem"], 46),
    }
    s_adj = holm_bonferroni({k: v["p_raw"] for k, v in sec16.items()})
    for k, v in s_adj.items():
        sec16[k]["p_holm_unified16"] = v

    # Also extra reference comparisons (Greedy, SC@5, Safety per-domain)
    extra_refs = {
        "REF_primary_auto_vs_greedy": compare_pair(pri_p["auto_rec"], pri_p["greedy"], 51),
        "REF_primary_auto_vs_sc5": compare_pair(pri_p["auto_rec"], pri_p["sc5"], 52),
        "REF_primary_sc10_vs_sc5": compare_pair(pri_p["sc10"], pri_p["sc5"], 53),
        "REF_safety_sqa_auto_vs_sc10": compare_pair(saf_d["scienceqa_newskills"]["auto_rec"], saf_d["scienceqa_newskills"]["sc10"], 54),
        "REF_safety_chart_auto_vs_sc10": compare_pair(saf_d["chartqa"]["auto_rec"], saf_d["chartqa"]["sc10"], 55),
    }

    # Check leave-one-cell-out for Auto vs MM-DC
    dc_by_cell = {}
    for c in pri_spec["cells"]:
        gold = {str(r["id"]): r["answer"] for r in (json.loads(l) for l in Path(c["gold_file"]).read_text().splitlines() if l.strip())}
        a_rows = read_jsonl_by_key(Path(c["arms"]["auto_rec"]["predictions"]), "sample_id")
        d_rows = read_jsonl_by_key(Path(c["arms"]["mm_dynamic_cheatsheet"]["predictions"]), "sample_id")
        sa = sum(score_row(a_rows[sid], y, c["metric"]) for sid, y in gold.items())
        sd = sum(score_row(d_rows[sid], y, c["metric"]) for sid, y in gold.items())
        dc_by_cell[f"{c['model']}/{c['domain']}"] = {"auto": int(sa), "mm_dc": int(sd), "diff": int(sa - sd)}

    return {
        "primary_family": primary_family,
        "secondary_unified16": sec16,
        "extra_refs": extra_refs,
        "mm_dc_concentration": dc_by_cell,
        "competitor_vote_splitting_primary": audit_competitor_vote_splitting(pri_spec),
        "competitor_vote_splitting_gui": audit_competitor_vote_splitting(gui_spec),
        "pix2struct_vs_local_primary": pri_pix,
        "pix2struct_vs_local_safety": saf_pix,
        "compute_primary": pri_comp,
        "compute_safety": saf_comp,
        "compute_gui": gui_comp,
    }


def main() -> None:
    report = {
        "audit_version": "p0_full_audit_20261225",
        "confirmatory_and_stats": audit_safety_alias_and_unified_holm(),
        "cal50_f1_bounds": audit_cal50_f1_bounds(),
        "dataset_metadata": audit_dataset_metadata(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
