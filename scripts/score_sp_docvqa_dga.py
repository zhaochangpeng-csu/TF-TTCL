#!/usr/bin/env python3
"""Independent offline auditor & official ANLS scorer for 3-arm SP-DocVQA DGA streams.

Enforces strict audit gate BEFORE opening `gold_offline/*.jsonl`:
  1. Complete item alignment (zero missing items) & `labels_read == False` on every row.
  2. Zero candidate truncations (`finish_reason == "stop"`), real finite non-positive
     per-token logprobs, and exact PPL recomputation on EVERY candidate call across A, B, C.
  3. Strict shared Round-1 identity across Arms A, B, C.
  4. Strict causal cross-document isolation for Arm C (`source_sample_index < t`,
     `source_doc_id != doc_id`, `source_image_hash != image_sha256`).
  5. Exact lossless fallback (`C == B` answer & normalized key whenever `fallback_to_B == True`).

When `--audit-only` is set (e.g. 20-item unlabeled smoke), exits after audit WITHOUT opening gold.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.dga_runner import (
    compute_anls,
    extract_docvqa_short_answer,
    normalize_docvqa_cluster_key,
)


def recompute_ppl(token_logprobs: Sequence[float]) -> float:
    if not token_logprobs:
        raise ValueError("Empty token_logprobs")
    for lp in token_logprobs:
        if not isinstance(lp, (int, float)) or not math.isfinite(lp) or lp > 1e-6:
            raise ValueError(f"Invalid logprob {lp}")
    return math.exp(-sum(min(0.0, float(x)) for x in token_logprobs) / len(token_logprobs))


def paired_bootstrap_ci(diffs: Sequence[float], n_boot: int = 10000, seed: int = 20261226) -> tuple[float, float]:
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        vals.append(100.0 * s / n)
    vals.sort()
    return (round(vals[int(0.025 * n_boot)], 3), round(vals[int(0.975 * n_boot)], 3))


def audit_stream(run_dir: Path, inference_path: Path) -> dict[str, Any]:
    inf_rows = [json.loads(l) for l in inference_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    pred_path = run_dir / "predictions.jsonl"
    if not pred_path.is_file():
        raise FileNotFoundError(pred_path)
    pred_rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if len(pred_rows) != len(inf_rows):
        raise ValueError(f"Row count mismatch: pred={len(pred_rows)} vs inf={len(inf_rows)}")

    mem_path = run_dir / "memory.jsonl"
    mem_rows = [json.loads(l) for l in mem_path.read_text(encoding="utf-8").splitlines() if l.strip()] if mem_path.exists() else []
    mem_by_id = {m["rule_id"]: m for m in mem_rows}

    cand_checked = 0
    truncated = 0
    unanimous_cnt = 0
    disagree_cnt = 0
    injected_cnt = 0
    fallback_cnt = 0
    provenance_counts = Counter()

    for idx, (inf_r, pr) in enumerate(zip(inf_rows, pred_rows)):
        if pr.get("sample_index") != idx or pr.get("sample_id") != inf_r["sample_id"]:
            raise ValueError(f"Alignment error at idx={idx}: {pr.get('sample_id')} vs {inf_r['sample_id']}")
        if pr.get("labels_read") is not False:
            raise ValueError(f"labels_read is not False at idx={idx}")
        if pr.get("doc_id") != inf_r["doc_id"] or pr.get("image_sha256") != inf_r["image_sha256"]:
            raise ValueError(f"Doc/image hash mismatch at idx={idx}")

        # Verify all candidate calls have finish_reason==stop, real logprobs, exact PPL
        raw_calls = pr.get("raw_calls") or {}
        for bucket in ("r1_shared", "r2_A", "r2_B", "r2_C"):
            for cl in raw_calls.get(bucket, []):
                resp = cl.get("response") or {}
                if resp.get("finish_reason") != "stop":
                    truncated += 1
                    raise ValueError(f"Truncated candidate in {bucket} at idx={idx}")
                p_re = recompute_ppl(resp.get("logprobs") or [])
                if abs(p_re - float(cl["ppl"])) > 1e-3:
                    raise ValueError(f"PPL mismatch at idx={idx}: logged={cl['ppl']} vs recomputed={p_re}")
                # Verify frozen short-answer extractor matches logged extracted_answer
                ext = extract_docvqa_short_answer(resp.get("content", ""))
                if ext != cl.get("extracted_answer"):
                    raise ValueError(f"Extractor mismatch at idx={idx}")
                cand_checked += 1

        arms = pr["arms"]
        a_r = arms["A_adaptive_sc10"]
        b_r = arms["B_memfree_audit"]
        c_r = arms["C_mm_ttcl_dga"]

        if pr["r1_unanimous"]:
            unanimous_cnt += 1
            if not (a_r["normalized_key"] == b_r["normalized_key"] == c_r["normalized_key"]):
                raise ValueError(f"Unanimous R1 mismatch across arms at idx={idx}")
        else:
            disagree_cnt += 1
            if c_r["injected"]:
                injected_cnt += 1
                if c_r["fallback_to_B"]:
                    raise ValueError(f"Contradictory injected & fallback_to_B at idx={idx}")
                for prule in c_r.get("passed_rules", []):
                    src_idx = int(prule["source_sample_index"])
                    if src_idx >= idx:
                        raise ValueError(f"Causality violation at idx={idx}: src={src_idx}")
                    if prule["source_doc_id"] == pr["doc_id"]:
                        raise ValueError(f"Same-document leakage at idx={idx}: doc={pr['doc_id']}")
                    if prule["source_image_hash"] == pr["image_sha256"]:
                        raise ValueError(f"Same-image leakage at idx={idx}")
                    if prule["rule_id"] in mem_by_id:
                        provenance_counts[mem_by_id[prule["rule_id"]].get("provenance", "unknown")] += 1
            else:
                fallback_cnt += 1
                if not c_r["fallback_to_B"]:
                    raise ValueError(f"Non-injected item did not set fallback_to_B at idx={idx}")
                if c_r["normalized_key"] != b_r["normalized_key"] or c_r["answer"] != b_r["answer"]:
                    raise ValueError(f"Fallback C != B at idx={idx}: C={c_r['answer']} vs B={b_r['answer']}")

    return {
        "audit_passed": True,
        "n_items": len(pred_rows),
        "candidates_verified_real_ppl": cand_checked,
        "truncated_candidates": truncated,
        "r1_unanimous": unanimous_cnt,
        "r1_disagreement": disagree_cnt,
        "c_injected_count": injected_cnt,
        "c_injected_rate_all_pct": round(100.0 * injected_cnt / max(1, len(pred_rows)), 2),
        "c_injected_rate_disagree_pct": round(100.0 * injected_cnt / max(1, disagree_cnt), 2),
        "c_fallback_to_B_on_disagree": fallback_cnt,
        "c_fallback_rate_disagree_pct": round(100.0 * fallback_cnt / max(1, disagree_cnt), 2),
        "memory_written_total": len(mem_rows),
        "injected_rule_provenance": dict(provenance_counts),
        "labels_read_verified_false": True,
    }


def score_stream(run_dir: Path, inference_path: Path, gold_path: Path) -> dict[str, Any]:
    audit = audit_stream(run_dir, inference_path)
    gold_rows = [json.loads(l) for l in gold_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    gold_by_id = {str(r["sample_id"]): r["answers"] for r in gold_rows}
    pred_rows = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")) if (run_dir / "manifest.json").is_file() else {}

    arm_keys = ("A_adaptive_sc10", "B_memfree_audit", "C_mm_ttcl_dga")
    scores: dict[str, list[float]] = {k: [] for k in arm_keys}
    by_block: dict[str, dict[str, list[float]]] = {}
    usage_totals: dict[str, dict[str, float]] = {k: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_seconds": 0.0} for k in arm_keys}
    shared_totals = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_seconds": 0.0}
    c_vs_b_diffs: list[dict[str, Any]] = []
    c_injected_items: list[dict[str, Any]] = []

    for pr in pred_rows:
        sid = str(pr["sample_id"])
        golds = gold_by_id[sid]
        blk = str(pr["block"])
        by_block.setdefault(blk, {k: [] for k in arm_keys})
        row_sc = {}
        for k in arm_keys:
            ans = pr["arms"][k]["answer"]
            sc = compute_anls(ans, golds)
            scores[k].append(sc)
            by_block[blk][k].append(sc)
            row_sc[k] = sc
            u = pr["arms"][k]["standalone_usage"]
            for uk in usage_totals[k]:
                usage_totals[k][uk] += u[uk]
        su = pr["shared_actual_usage"]
        for uk in shared_totals:
            shared_totals[uk] += su[uk]

        item_summary = {
            "sample_index": pr["sample_index"],
            "sample_id": sid,
            "doc_id": pr["doc_id"],
            "block": blk,
            "question": pr["question"],
            "gold_answers": golds,
            "A_answer": pr["arms"]["A_adaptive_sc10"]["answer"],
            "A_anls": round(row_sc["A_adaptive_sc10"], 4),
            "B_answer": pr["arms"]["B_memfree_audit"]["answer"],
            "B_anls": round(row_sc["B_memfree_audit"], 4),
            "C_answer": pr["arms"]["C_mm_ttcl_dga"]["answer"],
            "C_anls": round(row_sc["C_mm_ttcl_dga"], 4),
            "delta_C_minus_B": round(row_sc["C_mm_ttcl_dga"] - row_sc["B_memfree_audit"], 4),
            "injected_rules": pr["arms"]["C_mm_ttcl_dga"]["passed_rules"],
        }
        if pr["arms"]["C_mm_ttcl_dga"]["injected"]:
            c_injected_items.append(item_summary)
        if abs(row_sc["C_mm_ttcl_dga"] - row_sc["B_memfree_audit"]) > 1e-9:
            c_vs_b_diffs.append(item_summary)

    n = len(pred_rows)
    mean_anls = {k: round(100.0 * sum(scores[k]) / n, 3) for k in arm_keys}
    diff_cb = [c - b for c, b in zip(scores["C_mm_ttcl_dga"], scores["B_memfree_audit"])]
    diff_ca = [c - a for c, a in zip(scores["C_mm_ttcl_dga"], scores["A_adaptive_sc10"])]
    diff_ba = [b - a for b, a in zip(scores["B_memfree_audit"], scores["A_adaptive_sc10"])]

    def wl(diffs: Sequence[float]) -> tuple[int, int]:
        return (sum(1 for d in diffs if d > 1e-9), sum(1 for d in diffs if d < -1e-9))

    cb_w, cb_l = wl(diff_cb)
    ca_w, ca_l = wl(diff_ca)
    ba_w, ba_l = wl(diff_ba)

    block_summary = {
        blk: {
            k: round(100.0 * sum(vals) / len(vals), 2)
            for k, vals in d.items()
        }
        for blk, d in sorted(by_block.items())
    }

    return {
        "audit": audit,
        "manifest": manifest,
        "official_metric": "SP-DocVQA ANLS (0-100 scale, threshold=0.5)",
        "mean_anls_pct": mean_anls,
        "primary_contrast_C_minus_B": {
            "delta_anls_pp": round(100.0 * sum(diff_cb) / n, 3),
            "ci95_pp": list(paired_bootstrap_ci(diff_cb)),
            "wins_C_gt_B": cb_w,
            "losses_C_lt_B": cb_l,
        },
        "secondary_contrast_C_minus_A": {
            "delta_anls_pp": round(100.0 * sum(diff_ca) / n, 3),
            "ci95_pp": list(paired_bootstrap_ci(diff_ca)),
            "wins_C_gt_A": ca_w,
            "losses_C_lt_A": ca_l,
        },
        "secondary_contrast_B_minus_A": {
            "delta_anls_pp": round(100.0 * sum(diff_ba) / n, 3),
            "ci95_pp": list(paired_bootstrap_ci(diff_ba)),
            "wins_B_gt_A": ba_w,
            "losses_B_lt_A": ba_l,
        },
        "by_block_anls_pct": block_summary,
        "standalone_usage": {
            k: {
                "calls_total": int(v["calls"]),
                "calls_per_q": round(v["calls"] / n, 3),
                "prompt_tokens": int(v["prompt_tokens"]),
                "completion_tokens": int(v["completion_tokens"]),
                "latency_seconds": round(v["latency_seconds"], 2),
            }
            for k, v in usage_totals.items()
        },
        "shared_actual_usage": {
            "calls_total": int(shared_totals["calls"]),
            "prompt_tokens": int(shared_totals["prompt_tokens"]),
            "completion_tokens": int(shared_totals["completion_tokens"]),
            "latency_seconds": round(shared_totals["latency_seconds"], 2),
        },
        "all_C_vs_B_score_changes": c_vs_b_diffs,
        "all_C_injected_items": c_injected_items,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Audit (and optionally score) 3-arm SP-DocVQA DGA run.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--inference", type=Path, required=True)
    p.add_argument("--gold", type=Path, default=None)
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    a = p.parse_args()

    if a.audit_only:
        res = audit_stream(a.run_dir, a.inference)
    else:
        if a.gold is None or not a.gold.is_file():
            raise ValueError("--gold is required unless --audit-only is set")
        res = score_stream(a.run_dir, a.inference, a.gold)

    txt = json.dumps(res, indent=2, ensure_ascii=False)
    if a.output is not None:
        a.output.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
