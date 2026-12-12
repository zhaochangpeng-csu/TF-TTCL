#!/usr/bin/env python3
"""Offline paired scoring with exact two-sided sign/McNemar test and paired bootstrap 95% CI for heldout100."""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_rule_v4_paired50 import _load_stream, _score_dataset, MODEL_PAIR_FIELDS
from core.multimodal.rule_memory import load_frozen_threshold
from scripts.score_dev400 import sha


def exact_two_sided_sign_p(improved: int, worsened: int) -> float:
    n = improved + worsened
    if n == 0:
        return 1.0
    k = min(improved, worsened)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(x: list[float], y: list[float], n_boot: int = 10000, seed: int = 20261212) -> tuple[float, float]:
    diffs = [u - v for u, v in zip(x, y)]
    n = len(diffs)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def contrast(x: list[float], y: list[float]) -> dict:
    diffs = [u - v for u, v in zip(x, y)]
    imp = sum(d > 1e-12 for d in diffs)
    wor = sum(d < -1e-12 for d in diffs)
    unc = sum(abs(d) <= 1e-12 for d in diffs)
    lo, hi = paired_bootstrap_ci(x, y)
    return {
        "mean_delta": sum(diffs) / len(diffs),
        "improved": imp,
        "worsened": wor,
        "unchanged": unc,
        "exact_sign_p": exact_two_sided_sign_p(imp, wor),
        "bootstrap_95ci": [round(lo, 4), round(hi, 4)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["scienceqa_img", "textvqa", "mathvista_mc"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mmf", type=Path, default=None)
    parser.add_argument("--official", type=Path, default=None)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if (args.root / "exit-code").read_text(encoding="utf-8").strip() != "0":
        raise ValueError("Evaluation did not exit cleanly")

    split_manifest = json.loads((args.splits / "manifest.json").read_text(encoding="utf-8"))
    dev, ev = split_manifest["splits"]["calibration"], split_manifest["splits"]["evaluation"]
    if split_manifest.get("labels_read") is True or split_manifest.get("answer_values_extracted") is True:
        raise ValueError("Split manifest indicates label leakage")
    if dev["count"] != 50 or ev["count"] != args.count:
        raise ValueError("Unexpected split counts")
    for field in ("ids", "image_sha256"):
        if set(dev[field]) & set(ev[field]):
            raise ValueError(f"Split overlap on {field}")

    tags = ("baseline", "no_acg", "acg_lite", "acg_full")
    manifests, rows_map, audits = {}, {}, {}
    for tag in tags:
        name = f"{args.dataset}_{tag}"
        m, rows, rep = _load_stream(args.root / name, args.dataset, args.count, is_baseline=(tag == "baseline"))
        if (
            m["labels_read"] is not False
            or m["ordered_ids"] != ev["ids"]
            or [x[0] for x in m["image_hashes"]] != ev["image_sha256"]
            or m["input_sha256"] != ev["inference_sha256"]
        ):
            raise ValueError(f"Evaluation input mismatch: {name}")
        if tag != "baseline":
            for field in MODEL_PAIR_FIELDS:
                if m.get(field) != manifests["baseline"].get(field):
                    raise ValueError(f"Paired model mismatch on {field}: {name}")
            tf = args.root / "thresholds" / f"{name}.json"
            th = load_frozen_threshold(tf)
            if sha(tf) != m["rule_threshold_sha256"] or th.value != m["rule_threshold"] or dict(th.identity) != m["rule_threshold_identity"]:
                raise ValueError(f"Frozen threshold mismatch: {name}")
            th.require_disjoint([f"{args.dataset}:" + x for x in ev["ids"]])
            if set(th.development_ids) != {f"{args.dataset}:" + x for x in dev["ids"]}:
                raise ValueError(f"Threshold dev split mismatch: {name}")
        manifests[tag] = m
        rows_map[tag] = rows
        audits[tag] = rep

    values = _score_dataset(args.dataset, split_manifest, rows_map, args.splits, args.source, args.mmf, args.official)
    means = {k: {arm: sum(v) / args.count for arm, v in arms.items()} for k, arms in values.items()}

    stats = {}
    for tag in tags:
        name = f"{args.dataset}_{tag}"
        raw = [json.loads(s) for s in (args.root / name / "run/raw_calls.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
        responses = [x["response"] for x in raw if "response" in x]
        written = dict(collections.Counter(r["kind"] for row in rows_map[tag] for r in row["written_rules"]))
        stats[tag] = {
            "actual_calls": len(raw),
            "failed_calls": len(raw) - len(responses),
            "input_tokens": sum(x["prompt_tokens"] for x in responses),
            "output_tokens": sum(x["completion_tokens"] for x in responses),
            "call_latency_seconds": sum(x["latency_seconds"] for x in responses),
            "written_rules": written,
        }

    base_greedy = values["baseline"]["greedy"]
    base_vote = values["baseline"]["vote_no_rewrite"]
    base_full = values["baseline"]["tf_ttcl_mm_direct"]
    no_acg_full = values["no_acg"]["tf_ttcl_mm_direct"]

    result = {
        "status": "heldout100_paired_after_label_free_audits",
        "dataset": args.dataset,
        "n": args.count,
        "mean_score": means,
        "paired_vs_greedy": {t: contrast(values[t]["tf_ttcl_mm_direct"], base_greedy) for t in tags},
        "paired_vs_vote": {t: contrast(values[t]["tf_ttcl_mm_direct"], base_vote) for t in tags},
        "paired_vs_baseline": {t: contrast(values[t]["tf_ttcl_mm_direct"], base_full) for t in tags if t != "baseline"},
        "paired_vs_no_acg": {t: contrast(values[t]["tf_ttcl_mm_direct"], no_acg_full) for t in ("acg_lite", "acg_full")},
        "resource_statistics": stats,
        "audits": audits,
    }
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    summary = {k: v for k, v in result.items() if k != "audits"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
