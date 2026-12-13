#!/usr/bin/env python3
"""Offline label-gated cross-model scorer for heldout300 (Wave 1) and ScienceQA Continual (Wave 2)."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_rule_memory import audit


def sign_p(w: int, l: int) -> float:
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def boot_ci(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 20261213) -> tuple[float, float]:
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def compare(a: list[float], b: list[float]) -> dict:
    diffs = [x - y for x, y in zip(a, b)]
    w = sum(d > 1e-12 for d in diffs)
    l = sum(d < -1e-12 for d in diffs)
    lo, hi = boot_ci(a, b)
    return {
        "mean_a": round(100.0 * sum(a) / len(a), 2),
        "mean_b": round(100.0 * sum(b) / len(b), 2),
        "diff_pp": round(100.0 * sum(diffs) / len(diffs), 2),
        "wins": w,
        "losses": l,
        "ties": len(diffs) - w - l,
        "sign_p": round(sign_p(w, l), 4),
        "ci95_pp": [round(100.0 * lo, 2), round(100.0 * hi, 2)],
    }


def score_heldout300(results_root: Path, mv_stream: str, out_json: Path) -> None:
    import pyarrow.parquet as pq

    streams_cfg = {
        "textvqa_visonly": results_root / "textvqa_visonly",
        "textvqa_sc10": results_root / "textvqa_sc10",
        "scienceqa_sc10": results_root / "scienceqa_sc10",
        "mathvista_mc_sc10": results_root / mv_stream,
    }
    # STRICT GATE: audit all 4 streams before opening any labels!
    audits = {}
    rows_map = {}
    res_map = {}
    for k, d in streams_cfg.items():
        ec = (d / "exit-code").read_text().strip()
        if ec != "0":
            raise ValueError(f"{k} exit-code={ec}")
        audits[k] = audit(d / "run", 100)
        rows = [json.loads(l) for l in (d / "run/predictions.jsonl").read_text().splitlines()]
        raw = [json.loads(l) for l in (d / "run/raw_calls.jsonl").read_text().splitlines() if l.strip()]
        rows_map[k] = rows
        res_map[k] = {
            "calls": len(raw),
            "in_tok": sum(x["response"]["prompt_tokens"] for x in raw if "response" in x),
            "out_tok": sum(x["response"]["completion_tokens"] for x in raw if "response" in x),
            "lat_s": round(sum(x["response"]["latency_seconds"] for x in raw if "response" in x), 1),
        }

    # Gate passed -> load gold labels
    sqa_src = {
        str(json.loads(l)["id"]): chr(97 + int(json.loads(l)["answer"]))
        for l in Path("/data/cp-experiments/tf-ttcl-hygon-20261124/project/data/multimodal/scienceqa_modelscope_train/scienceqa_img_train_canonical.jsonl").read_text().splitlines()
        if l.strip()
    }
    mv_tbl = pq.read_table("/data/cp-experiments/mm-ttcl-mathvista-20261210/source/data/testmini-00000-of-00001-725687bf7a18d64b.parquet", columns=["pid", "choices", "answer"]).to_pylist()
    mv_src = {str(r["pid"]): chr(97 + r["choices"].index(r["answer"])) for r in mv_tbl if r.get("choices") and r.get("answer") in r["choices"]}

    sys.path.insert(0, "/data/cp-experiments/tf-ttcl-hygon-20261124/textvqa_rescore_project_280c1a7")
    from m4c_evaluators import TextVQAAccuracyEvaluator
    tv_ev = TextVQAAccuracyEvaluator()
    tv_tbl = pq.read_table("/data/cp-experiments/mm-ttcl-assets-20261210/textvqa-train-shard/data/train-00000-of-00020.parquet", columns=["question_id", "answers"]).to_pylist()
    tv_src = {str(r["question_id"]): list(r["answers"]) for r in tv_tbl}

    def score_list(rows, ds):
        out = {arm: [] for arm in ("greedy", "vote_no_rewrite", "tf_ttcl_mm_direct")}
        for r in rows:
            sid = str(r["sample_id"])
            for arm in out:
                if ds == "tv":
                    sc = tv_ev.eval_pred_list([{"pred_answer": r["arms"][arm]["final_answer"], "gt_answers": tv_src[sid]}])
                elif ds == "sqa":
                    sc = 1.0 if r["arms"][arm]["answer"] == sqa_src[sid] else 0.0
                else:
                    sc = 1.0 if r["arms"][arm]["answer"] == mv_src[sid] else 0.0
                out[arm].append(sc)
        return out

    tv_vo = score_list(rows_map["textvqa_visonly"], "tv")
    tv_sc = score_list(rows_map["textvqa_sc10"], "tv")
    sqa_sc = score_list(rows_map["scienceqa_sc10"], "sqa")
    mv_sc = score_list(rows_map["mathvista_mc_sc10"], "mv")

    pooled_greedy = tv_sc["greedy"] + sqa_sc["greedy"] + mv_sc["greedy"]
    pooled_sc5 = tv_sc["vote_no_rewrite"] + sqa_sc["vote_no_rewrite"] + mv_sc["vote_no_rewrite"]
    pooled_sc10 = tv_sc["tf_ttcl_mm_direct"] + sqa_sc["tf_ttcl_mm_direct"] + mv_sc["tf_ttcl_mm_direct"]
    pooled_adapt = tv_vo["tf_ttcl_mm_direct"] + sqa_sc["tf_ttcl_mm_direct"] + mv_sc["tf_ttcl_mm_direct"]

    rep = {
        "textvqa": {
            "greedy": round(sum(tv_sc["greedy"]), 2),
            "sc5": round(sum(tv_sc["vote_no_rewrite"]), 2),
            "sc10": round(sum(tv_sc["tf_ttcl_mm_direct"]), 2),
            "visonly": round(sum(tv_vo["tf_ttcl_mm_direct"]), 2),
            "visonly_vs_sc10": compare(tv_vo["tf_ttcl_mm_direct"], tv_sc["tf_ttcl_mm_direct"]),
            "visonly_vs_sc5": compare(tv_vo["tf_ttcl_mm_direct"], tv_sc["vote_no_rewrite"]),
            "visonly_vs_greedy": compare(tv_vo["tf_ttcl_mm_direct"], tv_sc["greedy"]),
        },
        "scienceqa": {
            "greedy": round(sum(sqa_sc["greedy"]), 2),
            "sc5": round(sum(sqa_sc["vote_no_rewrite"]), 2),
            "sc10": round(sum(sqa_sc["tf_ttcl_mm_direct"]), 2),
            "sc10_vs_sc5": compare(sqa_sc["tf_ttcl_mm_direct"], sqa_sc["vote_no_rewrite"]),
            "sc10_vs_greedy": compare(sqa_sc["tf_ttcl_mm_direct"], sqa_sc["greedy"]),
        },
        "mathvista_mc": {
            "greedy": round(sum(mv_sc["greedy"]), 2),
            "sc5": round(sum(mv_sc["vote_no_rewrite"]), 2),
            "sc10": round(sum(mv_sc["tf_ttcl_mm_direct"]), 2),
            "sc10_vs_sc5": compare(mv_sc["tf_ttcl_mm_direct"], mv_sc["vote_no_rewrite"]),
            "sc10_vs_greedy": compare(mv_sc["tf_ttcl_mm_direct"], mv_sc["greedy"]),
        },
        "pooled_300": {
            "greedy": round(100.0 * sum(pooled_greedy) / 300.0, 2),
            "sc5": round(100.0 * sum(pooled_sc5) / 300.0, 2),
            "sc10": round(100.0 * sum(pooled_sc10) / 300.0, 2),
            "modality_adaptive": round(100.0 * sum(pooled_adapt) / 300.0, 2),
            "adapt_vs_greedy": compare(pooled_adapt, pooled_greedy),
            "adapt_vs_sc5": compare(pooled_adapt, pooled_sc5),
            "adapt_vs_sc10": compare(pooled_adapt, pooled_sc10),
            "sc10_vs_greedy": compare(pooled_sc10, pooled_greedy),
            "sc10_vs_sc5": compare(pooled_sc10, pooled_sc5),
        },
        "resources": res_map,
        "audits": {k: {fk: audits[k].get(fk) for fk in ("injection_gated_confident", "pool10_runs", "pool10_switched", "pool10_enhanced_image")} for k in audits},
    }
    out_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(rep, ensure_ascii=False, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", type=Path, required=True)
    p.add_argument("--mv-stream", default="mathvista_mc_sc10_2048")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    score_heldout300(a.results_root, a.mv_stream, a.out)


if __name__ == "__main__":
    main()
