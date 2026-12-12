#!/usr/bin/env python3
"""Offline paired scoring for v7/v7.1 across all 3 heldout100 benchmarks (N=300) + SC@10 ablation."""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq


def sign_p(imp: int, wor: int) -> float:
    n = imp + wor
    if n == 0:
        return 1.0
    k = min(imp, wor)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def boot_ci(x: list[float], y: list[float], n_boot: int = 10000, seed: int = 20261212) -> tuple[float, float]:
    diffs = [u - v for u, v in zip(x, y)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def contrast(x: list[float], y: list[float]) -> dict:
    diffs = [u - v for u, v in zip(x, y)]
    imp = sum(d > 1e-12 for d in diffs)
    wor = sum(d < -1e-12 for d in diffs)
    unc = len(diffs) - imp - wor
    lo, hi = boot_ci(x, y)
    return {
        "delta_pp": round(sum(diffs) / len(diffs) * 100, 2),
        "imp": imp,
        "wor": wor,
        "unc": unc,
        "p": round(sign_p(imp, wor), 4),
        "ci95_pp": [round(lo * 100, 2), round(hi * 100, 2)],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--v7-results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    ev = a.v7_results
    ec_path = ev / "exit-code"
    print("EV_EXIT:", ec_path.read_text().strip() if ec_path.exists() else "RUNNING")
    for name in ("mathvista_mc_v7_full", "mathvista_mc_v7_sc10", "scienceqa_img_v7_full", "textvqa_v7_full"):
        ec = (ev / name / "exit-code").read_text().strip() if (ev / name / "exit-code").exists() else "RUN"
        cnt = len((ev / name / "run/predictions.jsonl").read_text().splitlines()) if (ev / name / "run/predictions.jsonl").exists() else 0
        print(f"  {name}: exit={ec} preds={cnt}/100")
    if not ec_path.exists() or ec_path.read_text().strip() != "0":
        sys.exit(0)

    sqa_src = {
        str(json.loads(l)["id"]): chr(97 + int(json.loads(l)["answer"]))
        for l in Path("/data/cp-experiments/tf-ttcl-hygon-20261124/project/data/multimodal/scienceqa_modelscope_train/scienceqa_img_train_canonical.jsonl").read_text().splitlines()
    }
    mv_tbl = pq.read_table("/data/cp-experiments/mm-ttcl-mathvista-20261210/source/data/testmini-00000-of-00001-725687bf7a18d64b.parquet").to_pylist()
    mv_src = {str(r["pid"]): chr(97 + r["choices"].index(r["answer"])) for r in mv_tbl if r.get("choices") and r.get("answer") in r["choices"]}

    sys.path.insert(0, "/data/cp-experiments/tf-ttcl-hygon-20261124/textvqa_rescore_project_280c1a7")
    from m4c_evaluators import TextVQAAccuracyEvaluator

    tv_ev = TextVQAAccuracyEvaluator()
    tv_tbl = pq.read_table("/data/cp-experiments/mm-ttcl-assets-20261210/textvqa-train-shard/data/train-00000-of-00020.parquet").to_pylist()
    tv_src = {str(r["question_id"]): list(r["answers"]) for r in tv_tbl}

    def score_rows(rows: list[dict], ds: str) -> dict[str, list[float]]:
        out = {arm: [] for arm in ("greedy", "vote_no_rewrite", "select_no_memory", "tf_ttcl_mm_direct")}
        for r in rows:
            sid = str(r["sample_id"])
            for arm in out:
                if ds == "mv":
                    sc = 1.0 if r["arms"][arm]["answer"] == mv_src[sid] else 0.0
                elif ds == "sqa":
                    sc = 1.0 if r["arms"][arm]["answer"] == sqa_src[sid] else 0.0
                else:
                    sc = tv_ev.eval_pred_list([{"pred_answer": r["arms"][arm]["final_answer"], "gt_answers": tv_src[sid]}])
                out[arm].append(sc)
        return out

    v5_roots = {
        "mv": Path("/data/cp-experiments/mm-ttcl-v5-heldout100-mathvista-mc-v2-20261212/results"),
        "sqa": Path("/data/cp-experiments/mm-ttcl-v5-heldout100-scienceqa-20261212/results"),
        "tv": Path("/data/cp-experiments/mm-ttcl-v5-heldout100-textvqa-20261212/results"),
    }
    ds_prefix = {"mv": "mathvista_mc", "sqa": "scienceqa_img", "tv": "textvqa"}

    pooled = {k: [] for k in ("greedy", "vote", "nomem_v7", "baseline", "no_acg", "acg_lite", "v7_full")}
    tot_res = {"calls": 0, "in_tok": 0, "out_tok": 0, "lat": 0.0}
    report = {"per_dataset": {}, "ablation": {}, "pooled_300": {}}

    for ds, stream_name in [("tv", "textvqa_v7_full"), ("sqa", "scienceqa_img_v7_full"), ("mv", "mathvista_mc_v7_full")]:
        pref = ds_prefix[ds]
        v7_rows = [json.loads(l) for l in (ev / stream_name / "run/predictions.jsonl").read_text().splitlines()]
        v7_raw = [json.loads(l) for l in (ev / stream_name / "run/raw_calls.jsonl").read_text().splitlines() if l.strip()]
        v7_aud = json.loads((ev / stream_name / "audit.json").read_text())
        v7_sc = score_rows(v7_rows, ds)

        base_rows = [json.loads(l) for l in (v5_roots[ds] / f"{pref}_baseline/run/predictions.jsonl").read_text().splitlines()]
        noacg_rows = [json.loads(l) for l in (v5_roots[ds] / f"{pref}_no_acg/run/predictions.jsonl").read_text().splitlines()]
        lite_rows = [json.loads(l) for l in (v5_roots[ds] / f"{pref}_acg_lite/run/predictions.jsonl").read_text().splitlines()]
        base_sc = score_rows(base_rows, ds)
        noacg_sc = score_rows(noacg_rows, ds)
        lite_sc = score_rows(lite_rows, ds)
        assert [r["sample_id"] for r in v7_rows] == [r["sample_id"] for r in base_rows]

        itok = sum(x["response"]["prompt_tokens"] for x in v7_raw if "response" in x)
        otok = sum(x["response"]["completion_tokens"] for x in v7_raw if "response" in x)
        lat = sum(x["response"]["latency_seconds"] for x in v7_raw if "response" in x)
        tot_res["calls"] += len(v7_raw)
        tot_res["in_tok"] += itok
        tot_res["out_tok"] += otok
        tot_res["lat"] += lat

        switches = []
        for i, r in enumerate(v7_rows):
            p10 = r["rule_memory"].get("pool10")
            if p10 and p10.get("switched"):
                switches.append({
                    "idx": i, "id": r["sample_id"],
                    "nomem": round(v7_sc["select_no_memory"][i], 2),
                    "v7": round(v7_sc["tf_ttcl_mm_direct"][i], 2),
                    "enh": p10["enhanced_image_used"],
                    "rules": p10["rules_conditioned"],
                    "sup": p10["pool10_support"],
                })

        ds_info = {
            "means_pct": {
                "greedy": round(sum(base_sc["greedy"]), 2),
                "vote_base": round(sum(base_sc["vote_no_rewrite"]), 2),
                "nomem_v7": round(sum(v7_sc["select_no_memory"]), 2),
                "baseline": round(sum(base_sc["tf_ttcl_mm_direct"]), 2),
                "no_acg": round(sum(noacg_sc["tf_ttcl_mm_direct"]), 2),
                "acg_lite": round(sum(lite_sc["tf_ttcl_mm_direct"]), 2),
                "v7_full": round(sum(v7_sc["tf_ttcl_mm_direct"]), 2),
            },
            "vs_baseline": contrast(v7_sc["tf_ttcl_mm_direct"], base_sc["tf_ttcl_mm_direct"]),
            "vs_no_acg": contrast(v7_sc["tf_ttcl_mm_direct"], noacg_sc["tf_ttcl_mm_direct"]),
            "vs_acg_lite": contrast(v7_sc["tf_ttcl_mm_direct"], lite_sc["tf_ttcl_mm_direct"]),
            "vs_greedy": contrast(v7_sc["tf_ttcl_mm_direct"], base_sc["greedy"]),
            "vs_vote_base": contrast(v7_sc["tf_ttcl_mm_direct"], base_sc["vote_no_rewrite"]),
            "vs_nomem_v7": contrast(v7_sc["tf_ttcl_mm_direct"], v7_sc["select_no_memory"]),
            "resources": {"calls": len(v7_raw), "in_tok": itok, "out_tok": otok, "lat": round(lat, 1)},
            "audit": {k: v7_aud.get(k) for k in ("injection_gated_confident", "pool10_runs", "pool10_switched", "pool10_enhanced_image", "injected", "rule_count")},
            "switches": switches,
        }
        report["per_dataset"][pref] = ds_info
        for k, vals in [
            ("greedy", base_sc["greedy"]),
            ("vote", base_sc["vote_no_rewrite"]),
            ("nomem_v7", v7_sc["select_no_memory"]),
            ("baseline", base_sc["tf_ttcl_mm_direct"]),
            ("no_acg", noacg_sc["tf_ttcl_mm_direct"]),
            ("acg_lite", lite_sc["tf_ttcl_mm_direct"]),
            ("v7_full", v7_sc["tf_ttcl_mm_direct"]),
        ]:
            pooled[k].extend(vals)

    sc_rows = [json.loads(l) for l in (ev / "mathvista_mc_v7_sc10/run/predictions.jsonl").read_text().splitlines()]
    sc_raw = [json.loads(l) for l in (ev / "mathvista_mc_v7_sc10/run/raw_calls.jsonl").read_text().splitlines() if l.strip()]
    sc_aud = json.loads((ev / "mathvista_mc_v7_sc10/audit.json").read_text())
    sc_sc = score_rows(sc_rows, "mv")
    mv_v7_rows = [json.loads(l) for l in (ev / "mathvista_mc_v7_full/run/predictions.jsonl").read_text().splitlines()]
    mv_v7_sc = score_rows(mv_v7_rows, "mv")
    report["ablation"]["mathvista_mc_v7_sc10"] = {
        "vote_pct": round(sum(sc_sc["select_no_memory"]), 2),
        "v7_sc10_pct": round(sum(sc_sc["tf_ttcl_mm_direct"]), 2),
        "v7_full_pct": round(sum(mv_v7_sc["tf_ttcl_mm_direct"]), 2),
        "sc10_vs_vote": contrast(sc_sc["tf_ttcl_mm_direct"], sc_sc["select_no_memory"]),
        "v7_full_vs_sc10": contrast(mv_v7_sc["tf_ttcl_mm_direct"], sc_sc["tf_ttcl_mm_direct"]),
        "calls": len(sc_raw),
        "in_tok": sum(x["response"]["prompt_tokens"] for x in sc_raw if "response" in x),
        "audit": {k: sc_aud.get(k) for k in ("injection_gated_confident", "pool10_runs", "pool10_switched")},
    }

    report["pooled_300"] = {
        "means_pct": {k: round(sum(v) / 300 * 100, 2) for k, v in pooled.items()},
        "v7_vs_baseline": contrast(pooled["v7_full"], pooled["baseline"]),
        "v7_vs_no_acg": contrast(pooled["v7_full"], pooled["no_acg"]),
        "v7_vs_acg_lite": contrast(pooled["v7_full"], pooled["acg_lite"]),
        "v7_vs_greedy": contrast(pooled["v7_full"], pooled["greedy"]),
        "v7_vs_vote_base": contrast(pooled["v7_full"], pooled["vote"]),
        "v7_vs_nomem_v7": contrast(pooled["v7_full"], pooled["nomem_v7"]),
        "resources": {**tot_res, "lat": round(tot_res["lat"], 1)},
    }
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
