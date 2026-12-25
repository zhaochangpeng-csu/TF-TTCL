#!/usr/bin/env python3
"""Unified offline scorer for all Path-A & GPT P1/P2 experiments.

Reads ONLY completed JSONL outputs and offline gold files; computes exact accuracies,
paired W/L sign tests, 10,000-resample paired bootstrap 95% CIs, entity-leakage checks
for Arm F (Solver Isolation), and strict/fallback/Pix2Struct sensitivity where applicable.
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_confirmatory_full import (
    chartqa_pix2struct_relaxed,
    chartqa_relaxed_local,
    exact_sign_test_two_sided,
    normalize_mc_letter,
    paired_bootstrap_ci,
    raw_final_answer,
)

ROOT = Path("/data/cp-experiments")
RES = ROOT / "mm-ttcl-pathA-20261225/results"
CONF = ROOT / "mm-ttcl-confirmatory-icml2026-20261220"

GOLD_MAP = {
    "sqa": ROOT / "mm-ttcl-confirm-scienceqa-newskills-20261220/gold_offline/evaluation_gold.jsonl",
    "chart": ROOT / "mm-ttcl-confirm-chartqa-20261220/gold_offline/evaluation_gold.jsonl",
    "sspot": ROOT / "mm-ttcl-confirm-screenspot-20261220/gold_offline/evaluation_gold.jsonl",
    "visconv": ROOT / "mm-ttcl-visconv200-20261225/gold_offline/evaluation_gold.jsonl",
    "visconv_shuf": ROOT / "mm-ttcl-visconv200-20261225/gold_offline/evaluation_shuffled_gold.jsonl",
}

SQA_CANONICAL_SRC = ROOT / "tf-ttcl-hygon-20261124/project/data/multimodal/scienceqa_modelscope_train/scienceqa_img_train_canonical.jsonl"
MV_PARQUET_SRC = ROOT / "mm-ttcl-mathvista-20261210/source/data/testmini-00000-of-00001-725687bf7a18d64b.parquet"
TVQA_PARQUET_SRC = ROOT / "mm-ttcl-assets-20261210/textvqa-train-shard/data/train-00000-of-00020.parquet"


def load_gold(path: Path) -> dict[str, Any]:
    return {str(json.loads(l)["id"]): json.loads(l)["answer"] for l in path.read_text().splitlines() if l.strip()}


def load_sqa_canonical_gold(ids: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    if not SQA_CANONICAL_SRC.is_file():
        return out
    for ln in SQA_CANONICAL_SRC.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        sid = str(r["id"])
        if sid in ids:
            out[sid] = chr(ord("A") + int(r["answer"]))
    return out


def load_mv_parquet_gold(ids: set[str]) -> dict[str, str]:
    if not MV_PARQUET_SRC.is_file():
        return {}
    import pyarrow.parquet as pq
    rows = pq.read_table(MV_PARQUET_SRC, columns=["pid", "choices", "answer"]).to_pylist()
    out: dict[str, str] = {}
    for r in rows:
        pid = str(r["pid"])
        if pid not in ids:
            continue
        choices = [str(c).strip() for c in (r.get("choices") or [])]
        ans = str(r.get("answer") or "").strip()
        if ans in choices:
            out[pid] = chr(ord("A") + choices.index(ans))
        else:
            lo = [c.lower() for c in choices]
            if ans.lower() in lo:
                out[pid] = chr(ord("A") + lo.index(ans.lower()))
            elif len(ans) == 1 and ans.lower() in "abcde":
                out[pid] = ans.upper()
    return out


def load_tvqa_parquet_gold(ids: set[str]) -> dict[str, list[str]]:
    if not TVQA_PARQUET_SRC.is_file():
        return {}
    import pyarrow.parquet as pq
    rows = pq.read_table(TVQA_PARQUET_SRC, columns=["question_id", "answers"]).to_pylist()
    return {str(r["question_id"]): list(r["answers"]) for r in rows if str(r["question_id"]) in ids}


def vqa_soft_acc(pred: str, gt_answers: Sequence[str]) -> float:
    """Standard VQA 10-annotator soft accuracy min(count/3, 1) with simple normalization."""
    def _norm(s: str) -> str:
        s = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", str(s or ""))
        s = s.strip().lower()
        s = re.sub(r"[^\w\s]", " ", s)
        return " ".join(s.split())
    p = _norm(pred)
    matches = sum(1 for g in gt_answers if _norm(g) == p)
    return min(1.0, matches / 3.0)


def score_val(pred: str, gold: Any, metric: str) -> float:
    if metric == "mc_em":
        return 1.0 if normalize_mc_letter(str(pred)) == normalize_mc_letter(str(gold)) else 0.0
    if metric == "chartqa_relaxed":
        return chartqa_relaxed_local(str(pred), str(gold))
    if metric == "chartqa_pix2struct":
        return chartqa_pix2struct_relaxed(str(pred), str(gold))
    raise ValueError(metric)


def pair_stats(sa: Sequence[float], sb: Sequence[float], seed: int = 20261225) -> dict[str, Any]:
    n = len(sa)
    w = sum(1 for a, b in zip(sa, sb) if a > b + 1e-12)
    l = sum(1 for a, b in zip(sa, sb) if b > a + 1e-12)
    return {
        "n": n,
        "acc_a": round(100.0 * sum(sa) / n, 2) if n else 0.0,
        "acc_b": round(100.0 * sum(sb) / n, 2) if n else 0.0,
        "delta_pp": round(100.0 * (sum(sa) - sum(sb)) / n, 2) if n else 0.0,
        "W": w,
        "L": l,
        "p_raw": round(exact_sign_test_two_sided(w, l), 4),
        "ci95_pp": [round(x, 2) for x in paired_bootstrap_ci([a - b for a, b in zip(sa, sb)], seed=seed)] if n else [0.0, 0.0],
    }


def score_vanilla_vlm() -> dict[str, Any]:
    out = {}
    specs = [
        ("q7_sqa", "sqa", "mc_em"), ("q7_chart", "chart", "chartqa_relaxed"),
        ("q8_sqa", "sqa", "mc_em"), ("q8_chart", "chart", "chartqa_relaxed"), ("q8_sspot", "sspot", "mc_em"),
        ("g12_sqa", "sqa", "mc_em"), ("g12_chart", "chart", "chartqa_relaxed"), ("g12_sspot", "sspot", "mc_em"),
    ]
    for tag, gkey, metric in specs:
        p = RES / "vanilla" / tag / "predictions.jsonl"
        if not p.is_file():
            continue
        gold = load_gold(GOLD_MAP[gkey])
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        if len(rows) != len(gold):
            out[tag] = {"status": f"incomplete ({len(rows)}/{len(gold)})"}
            continue
        strict = fb = pix = unmarked = ptok = ctok = 0
        for r in rows:
            sid = str(r["sample_id"])
            y = gold[sid]
            fin = r.get("final_answer") or r.get("answer") or ""
            raw = (r.get("calls") or [{}])[0].get("response", {}).get("content", "")
            strict += int(score_val(fin, y, metric))
            fb += int(score_val(raw, y, metric))
            if metric == "chartqa_relaxed":
                pix += int(score_val(fin, y, "chartqa_pix2struct"))
            unmarked += int(not raw_final_answer(raw))
            ptok += int(r.get("usage", {}).get("prompt_tokens", 0))
            ctok += int(r.get("usage", {}).get("completion_tokens", 0))
        out[tag] = {
            "n": len(rows),
            "strict_correct": strict,
            "strict_pct": round(100.0 * strict / len(rows), 2),
            "fallback_correct": fb,
            "fallback_pct": round(100.0 * fb / len(rows), 2),
            "pix2struct_strict": pix if metric == "chartqa_relaxed" else None,
            "unmarked": unmarked,
            "prompt_tokens": ptok,
            "completion_tokens": ctok,
        }
    return out


def score_sdc() -> dict[str, Any]:
    out = {}
    for p in sorted((RES / "sdc").glob("*/sdc_policy.json")):
        d = json.loads(p.read_text())
        out[p.parent.name] = {
            "regime": d["regime"],
            "scope": d["selected_write_scope"],
            "fusion": d["selected_fusion"],
            "unan": d["unan_sdc"],
            "hard": d["hard_sdc"],
        }
    return out


def contingency(sa: Sequence[float], sb: Sequence[float]) -> dict[str, int]:
    """Full 2x2 contingency of Arm A vs Reference B: wrong->right (W), right->wrong (L), stay_right, stay_wrong."""
    wr = rw = rr = ww = 0
    for a, b in zip(sa, sb):
        aa, bb = a > 0.5, b > 0.5
        if aa and not bb:
            wr += 1
        elif not aa and bb:
            rw += 1
        elif aa and bb:
            rr += 1
        else:
            ww += 1
    return {"n": len(sa), "wrong_to_right": wr, "right_to_wrong": rw, "net": wr - rw, "stay_right": rr, "stay_wrong": ww}


def score_p1_replay() -> dict[str, Any]:
    out: dict[str, Any] = {"per_cell": {}, "by_domain": {}, "pooled_208": {}}
    cells = [
        ("q8_sqa", "sqa", "mc_em", CONF / "qwen3_8b/sqa_auto_rec/predictions.jsonl"),
        ("q8_chart", "chart", "chartqa_relaxed", CONF / "qwen3_8b/chart_auto_rec/predictions.jsonl"),
        ("q7_sqa", "sqa", "mc_em", CONF / "qwen25_7b/sqa_auto_rec/predictions.jsonl"),
        ("q7_chart", "chart", "chartqa_relaxed", CONF / "qwen25_7b/chart_auto_rec/predictions.jsonl"),
        ("g12_sqa", "sqa", "mc_em", CONF / "gemma3_12b/sqa_auto_rec/predictions.jsonl"),
        ("g12_chart", "chart", "chartqa_relaxed", CONF / "gemma3_12b/chart_auto_rec/predictions.jsonl"),
    ]
    pooled_scores: dict[str, list[float]] = defaultdict(list)
    dom_scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    pooled_tokens: dict[str, int] = defaultdict(int)
    pooled_arch: list[float] = []
    pooled_r1: list[float] = []
    replay_fidelity_exact = 0
    replay_fidelity_total = 0
    f_leak_stats = Counter()

    for tag, gkey, metric, arch_path in cells:
        p = RES / "p1_replay" / tag / "replay_predictions.jsonl"
        if not p.is_file():
            continue
        gold = load_gold(GOLD_MAP[gkey])
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        # Load archived written_rules to inspect historical trajectory answers / entities
        rules_by_id: dict[str, dict[str, Any]] = {}
        if arch_path.is_file():
            for ln in arch_path.read_text().splitlines():
                if ln.strip():
                    ar = json.loads(ln)
                    for wr in ar.get("written_rules") or []:
                        rules_by_id[wr["rule_id"]] = wr
        cell_arms: dict[str, list[float]] = defaultdict(list)
        r1_list: list[float] = []
        arch_list: list[float] = []
        cell_toks: dict[str, int] = defaultdict(int)
        cell_f_leak = Counter()
        for r in rows:
            sid = str(r["sample_id"])
            y = gold[sid]
            r1_s = score_val(r.get("r1_final_answer") or r.get("r1_winner_answer") or "", y, metric)
            ar_s = score_val(r.get("archived_auto_final_answer") or r.get("archived_auto_answer") or "", y, metric)
            r1_list.append(r1_s)
            arch_list.append(ar_s)
            pooled_r1.append(r1_s)
            pooled_arch.append(ar_s)
            for arm_name, adata in r["arms"].items():
                sc = score_val(adata.get("final_answer") or adata.get("answer") or "", y, metric)
                cell_arms[arm_name].append(sc)
                pooled_scores[arm_name].append(sc)
                dom_scores[gkey][arm_name].append(sc)
                pt = int(adata["usage"]["prompt_tokens"])
                cell_toks[arm_name] += pt
                pooled_tokens[arm_name] += pt
            if "B_real_rule" in r["arms"]:
                replay_fidelity_total += 1
                replay_fidelity_exact += int(str(r["arms"]["B_real_rule"].get("answer", "")) == str(r.get("archived_auto_answer", "")))
            if "F_real_rule_plus_hist_img" in r["arms"]:
                f_arm = r["arms"]["F_real_rule_plus_hist_img"]
                rids = f_arm.get("meta", {}).get("injected_rule_ids", [])
                hist_ans_set = set()
                for rid in rids:
                    tr = (rules_by_id.get(rid) or {}).get("trajectory", "")
                    ha = raw_final_answer(tr)
                    if ha:
                        hist_ans_set.add(normalize_mc_letter(ha) if metric == "mc_em" else ha.strip().lower())
                f_ans_norm = normalize_mc_letter(f_arm.get("final_answer") or f_arm.get("answer") or "") if metric == "mc_em" else str(f_arm.get("answer") or "").strip().lower()
                g_norm = normalize_mc_letter(str(y)) if metric == "mc_em" else str(y).strip().lower()
                cell_f_leak["n"] += 1
                f_leak_stats["n"] += 1
                if f_ans_norm and f_ans_norm in hist_ans_set:
                    cell_f_leak["f_matches_hist_ans"] += 1
                    f_leak_stats["f_matches_hist_ans"] += 1
                    if f_ans_norm != g_norm:
                        cell_f_leak["f_wrong_copy_hist_ans"] += 1
                        f_leak_stats["f_wrong_copy_hist_ans"] += 1
                if g_norm in hist_ans_set:
                    cell_f_leak["gold_matches_hist_ans"] += 1
                    f_leak_stats["gold_matches_hist_ans"] += 1

        man_path = p.parent / "manifest.json"
        done = man_path.is_file()
        out["per_cell"][tag] = {
            "n": len(rows),
            "completed": done,
            "r1_acc": round(100.0 * sum(r1_list) / len(r1_list), 2) if r1_list else 0.0,
            "archived_auto_acc": round(100.0 * sum(arch_list) / len(arch_list), 2) if arch_list else 0.0,
            "arms_acc": {k: round(100.0 * sum(v) / len(v), 2) for k, v in cell_arms.items()},
            "vs_A_contingency": {k: contingency(v, cell_arms["A_no_rule"]) for k, v in cell_arms.items() if "A_no_rule" in cell_arms and k != "A_no_rule"},
            "arms_prompt_tokens": dict(cell_toks),
            "arm_F_hist_answer_audit": dict(cell_f_leak),
        }

    for gkey, dmap in dom_scores.items():
        if "A_no_rule" in dmap and "B_real_rule" in dmap:
            out["by_domain"][gkey] = {
                "n": len(dmap["A_no_rule"]),
                "arms_acc": {k: round(100.0 * sum(v) / len(v), 2) for k, v in dmap.items()},
                "B_vs_A": pair_stats(dmap["B_real_rule"], dmap["A_no_rule"], 101),
                "F_vs_A": pair_stats(dmap["F_real_rule_plus_hist_img"], dmap["A_no_rule"], 102) if "F_real_rule_plus_hist_img" in dmap else None,
                "F_vs_B": pair_stats(dmap["F_real_rule_plus_hist_img"], dmap["B_real_rule"], 103) if "F_real_rule_plus_hist_img" in dmap else None,
                "D_vs_A": pair_stats(dmap["D_static_checklist"], dmap["A_no_rule"], 104) if "D_static_checklist" in dmap else None,
            }

    if pooled_scores.get("A_no_rule") and pooled_scores.get("B_real_rule"):
        n = len(pooled_scores["A_no_rule"])
        c_avg = [
            (pooled_scores["C_random_rule_s0"][i] + pooled_scores["C_random_rule_s1"][i] + pooled_scores["C_random_rule_s2"][i]) / 3.0
            for i in range(n)
        ] if all(k in pooled_scores for k in ("C_random_rule_s0", "C_random_rule_s1", "C_random_rule_s2")) else []
        out["pooled_208"] = {
            "n_items": n,
            "r1_acc": round(100.0 * sum(pooled_r1) / n, 2),
            "archived_auto_acc": round(100.0 * sum(pooled_arch) / n, 2),
            "B_vs_archived_exact_answer_agreement": round(100.0 * replay_fidelity_exact / max(1, replay_fidelity_total), 2),
            "arms_acc": {k: round(100.0 * sum(v) / len(v), 2) for k, v in pooled_scores.items()},
            "C_random_3draw_mean_acc": round(100.0 * sum(c_avg) / n, 2) if c_avg else None,
            "arms_prompt_tokens": dict(pooled_tokens),
            "vs_A_contingency": {k: contingency(v, pooled_scores["A_no_rule"]) for k, v in pooled_scores.items() if k != "A_no_rule"},
            "vs_R1_contingency": {k: contingency(v, pooled_r1) for k, v in pooled_scores.items()},
            "arm_F_hist_answer_audit": dict(f_leak_stats),
            "contrasts": {
                "B_real_vs_A_no_rule": pair_stats(pooled_scores["B_real_rule"], pooled_scores["A_no_rule"], 1),
                "A2_rep_vs_A_no_rule": pair_stats(pooled_scores["A2_no_rule_rep2"], pooled_scores["A_no_rule"], 2),
                "B_real_vs_C_rand_s0": pair_stats(pooled_scores["B_real_rule"], pooled_scores["C_random_rule_s0"], 3),
                "B_real_vs_C_rand_s1": pair_stats(pooled_scores["B_real_rule"], pooled_scores["C_random_rule_s1"], 4),
                "B_real_vs_C_rand_s2": pair_stats(pooled_scores["B_real_rule"], pooled_scores["C_random_rule_s2"], 5),
                "B_real_vs_D_static": pair_stats(pooled_scores["B_real_rule"], pooled_scores["D_static_checklist"], 6),
                "B_real_vs_E_format": pair_stats(pooled_scores["B_real_rule"], pooled_scores["E_format_only"], 7),
                "B_text_only_vs_F_hist_img": pair_stats(pooled_scores["B_real_rule"], pooled_scores["F_real_rule_plus_hist_img"], 8),
                "F_hist_img_vs_A_no_rule": pair_stats(pooled_scores["F_real_rule_plus_hist_img"], pooled_scores["A_no_rule"], 9),
                "D_static_vs_A_no_rule": pair_stats(pooled_scores["D_static_checklist"], pooled_scores["A_no_rule"], 10),
            },
        }
    return out


def score_p2_verifier() -> dict[str, Any]:
    out = {}
    for p in sorted((RES / "p2_verifier").glob("*/manifest.json")):
        d = json.loads(p.read_text())
        out[p.parent.name] = d["metrics"]
    return out


def score_p1_ortho() -> dict[str, Any]:
    out = {}
    specs = [("q7_chart", "chart", "chartqa_relaxed"), ("q8_sqahard", "sqahard", "mc_em"), ("q3_chart", "chart", "chartqa_relaxed")]
    for tag, gkey, metric in specs:
        d = RES / "p1_ortho" / tag
        if not d.is_dir():
            continue
        if gkey == "sqahard":
            inf_p = ROOT / "mm-ttcl-continual-scienceqa-20261212/evaluation/inference.jsonl"
            ids = {str(json.loads(l)["id"]) for l in inf_p.read_text().splitlines() if l.strip()} if inf_p.is_file() else set()
            gold = load_sqa_canonical_gold(ids)
        else:
            gold = load_gold(GOLD_MAP[gkey])
        res = {}
        for arm_dir in sorted(d.iterdir()):
            pred = arm_dir / "predictions.jsonl"
            if not pred.is_file():
                continue
            rows = [json.loads(l) for l in pred.read_text().splitlines() if l.strip()]
            if len(rows) != len(gold):
                res[arm_dir.name] = {"status": f"incomplete ({len(rows)}/{len(gold)})"}
                continue
            strict = fb = pix_fb = unmarked = ctok = 0
            for r in rows:
                y = gold[str(r["sample_id"])]
                strict += int(score_val(r.get("final_answer") or r.get("answer") or "", y, metric))
                fb_txt = r.get("fallback_last_line") or r.get("raw_content") or ""
                fb += int(score_val(fb_txt, y, metric))
                if metric == "chartqa_relaxed":
                    pix_fb += int(score_val(fb_txt, y, "chartqa_pix2struct"))
                unmarked += int(not r.get("final_answer"))
                ctok += int(r["usage"]["completion_tokens"])
            res[arm_dir.name] = {
                "n": len(rows),
                "strict_pct": round(100.0 * strict / len(rows), 2),
                "fallback_pct": round(100.0 * fb / len(rows), 2),
                "pix2struct_fallback_pct": round(100.0 * pix_fb / len(rows), 2) if metric == "chartqa_relaxed" else None,
                "unmarked": unmarked,
                "mean_ctok": round(ctok / len(rows), 1),
            }
        out[tag] = res
    return out


def score_acg_competitors() -> dict[str, Any]:
    out = {}
    for p in sorted((RES / "acg_competitors").glob("*/predictions.jsonl")):
        tag = p.parent.name
        gkey = "sqa" if "_sqa_" in tag else ("chart" if "_chart_" in tag else "sspot")
        metric = "chartqa_relaxed" if gkey == "chart" else "mc_em"
        gold = load_gold(GOLD_MAP[gkey])
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        if len(rows) != len(gold):
            out[tag] = {"status": f"incomplete ({len(rows)}/{len(gold)})"}
            continue
        corr = calls = ptok = 0
        for r in rows:
            part = r["arms"]["tf_ttcl_mm_direct"] if "arms" in r else r
            corr += int(score_val(part.get("final_answer") or part.get("answer") or "", gold[str(r["sample_id"])], metric))
            calls += int(part["usage"]["calls"])
            ptok += int(part["usage"]["prompt_tokens"])
        out[tag] = {"n": len(rows), "correct": corr, "acc_pct": round(100.0 * corr / len(rows), 2), "calls": calls, "prompt_tokens": ptok}
    return out


def score_visconv() -> dict[str, Any]:
    out = {}
    if not (RES / "visconv").is_dir():
        return out
    gold_rec = load_gold(GOLD_MAP["visconv"])
    gold_shuf = load_gold(GOLD_MAP["visconv_shuf"])
    for p in sorted((RES / "visconv").glob("*/predictions.jsonl")):
        tag = p.parent.name
        gold = gold_shuf if "shuf" in tag else gold_rec
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        if len(rows) != len(gold):
            out[tag] = {"status": f"incomplete ({len(rows)}/{len(gold)})"}
            continue
        corr = calls = ptok = 0
        by_dom = defaultdict(lambda: [0, 0])
        q1_c = q4_c = 0
        for i, r in enumerate(rows):
            ok = int(score_val(r.get("final_answer") or r.get("answer") or "", gold[str(r["sample_id"])], "mc_em"))
            corr += ok
            dom = r.get("domain", "unk")
            by_dom[dom][0] += ok
            by_dom[dom][1] += 1
            if i % 50 < 10:
                q1_c += ok
            if i % 50 >= 25:
                q4_c += ok
            calls += int(r["usage"]["calls"])
            ptok += int(r["usage"]["prompt_tokens"])
        out[tag] = {
            "n": len(rows),
            "acc_pct": round(100.0 * corr / len(rows), 2),
            "first10_per_block_pct": round(100.0 * q1_c / 40, 2),
            "second_half_per_block_pct": round(100.0 * q4_c / 100, 2),
            "by_domain": {k: round(100.0 * v[0] / v[1], 1) for k, v in sorted(by_dom.items())},
            "calls": calls,
            "prompt_tokens": ptok,
        }
    return out


def score_direct_topk10() -> dict[str, Any]:
    out = {}
    mmf_eval = None
    for cand in (
        ROOT / "tf-ttcl-hygon-20261124/textvqa/eval_mmf.py",
        ROOT / "mm-ttcl-assets-20261210/mmf_textvqa_eval.py",
    ):
        if cand.is_file():
            try:
                from scripts.score_dev400 import load_mmf
                mmf_eval = load_mmf(cand)
                break
            except Exception:
                pass
    for ds in ("scienceqa_img", "mathvista_mc", "textvqa"):
        p = RES / "direct_topk10" / ds / "predictions.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        ids = {str(r["sample_id"]) for r in rows}
        if ds == "scienceqa_img":
            gold = load_sqa_canonical_gold(ids)
        elif ds == "mathvista_mc":
            gold = load_mv_parquet_gold(ids)
        else:
            gold = load_tvqa_parquet_gold(ids)
        if not rows or not gold:
            continue
        arm_res = {}
        for a in sorted(rows[0]["arms"].keys()):
            tot = 0.0
            calls = ptok = 0
            for r in rows:
                sid = str(r["sample_id"])
                part = r["arms"][a]
                ans = raw_final_answer(str(part.get("final_answer") or "")) or str(part.get("answer") or "")
                ans = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", ans)
                if ds == "textvqa":
                    if mmf_eval is not None:
                        tot += float(mmf_eval.eval_pred_list([{"pred_answer": ans, "gt_answers": gold[sid]}]))
                    else:
                        tot += vqa_soft_acc(ans, gold[sid])
                else:
                    tot += score_val(ans, gold[sid], "mc_em")
                calls += len(part.get("calls") or [])
                ptok += int((part.get("usage") or {}).get("prompt_tokens", 0))
            arm_res[a] = {
                "n": len(rows),
                "acc_pct": round(100.0 * tot / len(rows), 2),
                "calls": calls,
                "prompt_tokens": ptok,
            }
        out[ds] = {"n": len(rows), "completed": len(rows) == 100, "used_mmf": bool(ds == "textvqa" and mmf_eval is not None), "arms": arm_res}
    return out


def score_g4_ablations() -> dict[str, Any]:
    out = {}
    d = RES / "g4_ablations"
    if not d.is_dir():
        return out
    gold_sqa = load_gold(GOLD_MAP["sqa"])
    inf_h = ROOT / "mm-ttcl-continual-scienceqa-20261212/evaluation/inference.jsonl"
    ids_h = {str(json.loads(l)["id"]) for l in inf_h.read_text().splitlines() if l.strip()} if inf_h.is_file() else set()
    gold_sqah = load_sqa_canonical_gold(ids_h)
    for p in sorted(d.glob("*/predictions.jsonl")):
        tag = p.parent.name
        gold = gold_sqah if "sqahard" in tag else gold_sqa
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        if len(rows) != len(gold):
            out[tag] = {"status": f"incomplete ({len(rows)}/{len(gold)})"}
            continue
        corr = calls = ptok = ctok = 0
        for r in rows:
            sid = str(r["sample_id"])
            part = r["arms"]["tf_ttcl_mm_direct"] if "arms" in r else r
            corr += int(score_val(part.get("final_answer") or part.get("answer") or "", gold[sid], "mc_em"))
            calls += int((part.get("usage") or {}).get("calls", len(part.get("calls") or [])))
            ptok += int((part.get("usage") or {}).get("prompt_tokens", 0))
            ctok += int((part.get("usage") or {}).get("completion_tokens", 0))
        out[tag] = {"n": len(rows), "correct": corr, "acc_pct": round(100.0 * corr / len(rows), 2), "calls": calls, "prompt_tokens": ptok, "completion_tokens": ctok}
    return out


def score_dup_sc10() -> dict[str, Any]:
    out = {}
    d = RES / "dup_sc10"
    if not d.is_dir():
        return out
    gold = load_gold(GOLD_MAP["chart"])
    arch_map = {
        "q7_chart_dup": CONF / "qwen25_7b/chart_sc10/predictions.jsonl",
        "q8_chart_dup": CONF / "qwen3_8b/chart_sc10/predictions.jsonl",
        "g12_chart_dup": CONF / "gemma3_12b/chart_sc10/predictions.jsonl",
    }
    for tag, arch_p in arch_map.items():
        p = d / tag / "predictions.jsonl"
        if not p.is_file():
            continue
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        if len(rows) != len(gold):
            out[tag] = {"status": f"incomplete ({len(rows)}/{len(gold)})"}
            continue
        corr = sum(int(score_val((r["arms"]["tf_ttcl_mm_direct"] if "arms" in r else r).get("final_answer") or "", gold[str(r["sample_id"])], "chartqa_relaxed")) for r in rows)
        arch_corr = diffs = None
        if arch_p.is_file():
            arows = {str(json.loads(l)["sample_id"]): json.loads(l) for l in arch_p.read_text().splitlines() if l.strip()}
            arch_corr = sum(int(score_val(arows[sid]["arms"]["tf_ttcl_mm_direct"].get("final_answer") or "", gold[sid], "chartqa_relaxed")) for sid in gold if sid in arows)
            diffs = sum(
                1 for r in rows
                if str((r["arms"]["tf_ttcl_mm_direct"] if "arms" in r else r).get("answer") or "")
                != str(arows.get(str(r["sample_id"]), {}).get("arms", {}).get("tf_ttcl_mm_direct", {}).get("answer") or "")
            )
        out[tag] = {"n": len(rows), "dup_correct": corr, "dup_acc_pct": round(100.0 * corr / len(rows), 2), "arch_correct": arch_corr, "answer_diffs": diffs}
    return out


def main() -> None:
    report = {
        "vanilla_vlm": score_vanilla_vlm(),
        "sdc_policies": score_sdc(),
        "p2_verifier_ablation": score_p2_verifier(),
        "p1_orthogonal_prompt": score_p1_ortho(),
        "p1_fixed_candidate_replay": score_p1_replay(),
        "acg_pool10_competitors": score_acg_competitors(),
        "direct_topk10": score_direct_topk10(),
        "g4_ablations": score_g4_ablations(),
        "dup_sc10": score_dup_sc10(),
        "visconv200": score_visconv(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
