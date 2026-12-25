#!/usr/bin/env python3
"""GPT P2-Module-1: Multimodal Verification Visual-Evidence Ablation.

Given a completed archived `auto_rec/predictions.jsonl` (with strictly causal `written_rules`
and logged candidate retrieval records), evaluates the frozen VLM verifier (`T=0`, deterministic
`sample_id|rule_id` seed, JSON schema) under FOUR strictly matched visibility conditions on the
EXACT SAME `(current_query, current_image, candidate_rule)` pairs (plus strictly causal
lowest-cosine synthetic decoy pairs for base-rate-invariant FPR / Youden's J):
  1. text_only_curr_img:  rule text + current image + current question (NO historical image or trace)
  2. hist_img_no_trace:   rule text + current image + TRUE historical image (NO historical trajectory)
  3. full_evi_verify:     rule text + current image + TRUE historical image + historical trajectory
  4. mismatched_hist_img: rule text + current image + WRONG mismatched historical image from another item

Strict label isolation (`labels_read=False`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.prompts import format_question
from core.multimodal.rule_memory import RuleEntry
from core.multimodal.rule_runner import VERIFIER_SCHEMA, VERIFIER_SYSTEM_V2
from core.multimodal.schema import SamplingConfig
from scripts.run_mm_direct import load_samples

MODES = ("text_only_curr_img", "hist_img_no_trace", "full_evi_verify", "mismatched_hist_img")


def stable_verif_seed(sample_id: str, rule_id: str) -> int:
    return int.from_bytes(hashlib.sha256(f"verif|{sample_id}|{rule_id}".encode()).digest()[:4], "big") & 0x7FFFFFFF


def run_verify_mode(
    backend: OpenAIVLMClient,
    mode: str,
    sample_id: str,
    q_text: str,
    curr_img: str,
    rule: RuleEntry,
    mismatched_rule: RuleEntry | None,
) -> dict[str, Any]:
    kind_desc = (
        "positive (general strategy to apply)"
        if rule.kind == "positive"
        else "negative (reasoning mistake/pitfall to avoid)"
    )
    text = f"Current question: {q_text}\nRule kind: {kind_desc}\nHistorical rule: {rule.text}"
    images = [curr_img]
    used_hist_img = None

    if mode == "text_only_curr_img":
        text += "\nImage 1 is the CURRENT problem image."
    elif mode == "hist_img_no_trace":
        if rule.image_path and Path(rule.image_path).is_file():
            text += (
                "\nImage 1 is the CURRENT problem image. "
                "Image 2 is the historical problem image from a DIFFERENT past problem "
                "(use it only to check whether the historical rule is visually grounded and coherent, "
                "NOT to require matching entities, text, numbers, or labels)."
            )
            images.append(rule.image_path)
            used_hist_img = rule.image_path
    elif mode == "full_evi_verify":
        if rule.image_path and Path(rule.image_path).is_file():
            text += (
                "\nImage 1 is the CURRENT problem image. "
                "Image 2 and the following trajectory are historical evidence from a DIFFERENT past problem "
                "(use them only to verify that the rule is grounded and coherent, "
                "NOT to require matching entities, text, numbers, or vertex labels):\n"
                + (rule.trajectory or "")
            )
            images.append(rule.image_path)
            used_hist_img = rule.image_path
    elif mode == "mismatched_hist_img":
        mm = mismatched_rule
        if mm and mm.image_path and Path(mm.image_path).is_file():
            text += (
                "\nImage 1 is the CURRENT problem image. "
                "Image 2 and the following trajectory are historical evidence from a DIFFERENT past problem "
                "(use them only to verify that the rule is grounded and coherent, "
                "NOT to require matching entities, text, numbers, or vertex labels):\n"
                + (mm.trajectory or "")
            )
            images.append(mm.image_path)
            used_hist_img = mm.image_path
    else:
        raise ValueError(f"Unknown verifier mode: {mode}")

    resp = backend.generate(
        VERIFIER_SYSTEM_V2,
        text,
        images,
        SamplingConfig(
            temperature=0.0,
            max_tokens=160,
            seed=stable_verif_seed(sample_id, rule.rule_id),
            output_schema=VERIFIER_SCHEMA,
        ),
    )
    applicable: bool | None = None
    reason = ""
    try:
        v = json.loads(resp.content)
        if isinstance(v.get("applicable"), bool):
            applicable = v["applicable"]
            reason = str(v.get("reason", ""))
    except (ValueError, TypeError):
        applicable = None
    return {
        "applicable": applicable,
        "reason": reason[:240],
        "n_images": len(images),
        "hist_image_used": used_hist_img,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Multimodal verification visual-evidence ablation (GPT P2-M1).")
    p.add_argument("--archived-predictions", type=Path, required=True)
    p.add_argument("--inference", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--url", required=True)
    p.add_argument("--vlm-name", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-matched", type=int, default=60)
    p.add_argument("--max-decoys", type=int, default=60)
    a = p.parse_args()

    samples = load_samples(a.inference, a.images, a.dataset, a.count)
    samples_by_id = {s.sample_id: s for s in samples}
    arch_rows = [json.loads(l) for l in a.archived_predictions.read_text(encoding="utf-8").splitlines() if l.strip()]

    backend = OpenAIVLMClient(a.url, a.vlm_name)
    if a.vlm_name not in [x.id for x in backend.client.models.list().data]:
        raise ValueError("Expected frozen VLM not served: " + a.vlm_name)

    # Walk strictly in online order to gather:
    #  - matched candidate pairs that reached verification in the archived stream
    #  - decoy candidate pairs (lowest-cosine strictly causal historical rules)
    causal_rules: list[RuleEntry] = []
    matched_items: list[dict[str, Any]] = []
    decoy_items: list[dict[str, Any]] = []

    for idx, row in enumerate(arch_rows):
        sid = str(row["sample_id"])
        sample = samples_by_id[sid]
        rules_by_id = {r.rule_id: r for r in causal_rules}
        recs = (row.get("rule_memory") or {}).get("records") or []

        # Collect verified matched candidates (those with actual historical image)
        verified_recs = [r for r in recs if isinstance(r.get("verification"), bool) and r["rule_id"] in rules_by_id]
        for rec in verified_recs:
            rule = rules_by_id[rec["rule_id"]]
            if not rule.image_path:
                continue
            # Pick a mismatched rule: lowest similarity causal rule with a different image_hash
            other_recs = sorted(
                [x for x in recs if x["rule_id"] in rules_by_id and rules_by_id[x["rule_id"]].image_hash != rule.image_hash and rules_by_id[x["rule_id"]].image_path],
                key=lambda x: (float(x["similarity"]), x["rule_id"]),
            )
            mm_rule = rules_by_id[other_recs[0]["rule_id"]] if other_recs else None
            if mm_rule is None:
                cands = [r for r in causal_rules if r.image_hash != rule.image_hash and r.image_path]
                mm_rule = cands[0] if cands else None
            if mm_rule is None:
                continue
            matched_items.append({
                "pair_type": "matched",
                "sample_index": idx,
                "sample_id": sid,
                "similarity": float(rec["similarity"]),
                "archived_verification": rec["verification"],
                "archived_injected": bool(rec.get("injected")),
                "rule": rule,
                "mismatched_rule": mm_rule,
            })

        # Collect 1 lowest-cosine decoy per disagreeing item with >= 4 causal rules
        if recs and len(causal_rules) >= 4:
            sorted_low = sorted(
                [x for x in recs if x["rule_id"] in rules_by_id and rules_by_id[x["rule_id"]].image_path],
                key=lambda x: (float(x["similarity"]), x["rule_id"]),
            )
            if len(sorted_low) >= 2:
                d_rule = rules_by_id[sorted_low[0]["rule_id"]]
                # Mismatched visual evidence for decoy: highest-cosine rule (different image)
                mm_cands = [rules_by_id[x["rule_id"]] for x in reversed(sorted_low) if rules_by_id[x["rule_id"]].image_hash != d_rule.image_hash]
                if mm_cands:
                    decoy_items.append({
                        "pair_type": "decoy",
                        "sample_index": idx,
                        "sample_id": sid,
                        "similarity": float(sorted_low[0]["similarity"]),
                        "archived_verification": sorted_low[0].get("verification"),
                        "archived_injected": False,
                        "rule": d_rule,
                        "mismatched_rule": mm_cands[0],
                    })

        for wr in row.get("written_rules") or []:
            causal_rules.append(RuleEntry.from_dict(wr))

    def evenly_select(items: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        if len(items) <= cap:
            return items
        step = len(items) / cap
        return [items[int(i * step)] for i in range(cap)]

    selected = evenly_select(matched_items, a.max_matched) + evenly_select(decoy_items, a.max_decoys)
    a.output.mkdir(parents=True, exist_ok=True)
    out_file = a.output / "verifier_ablation.jsonl"
    existing_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    if out_file.is_file():
        for ln in out_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                existing_by_key[(obj["pair_type"], str(obj["sample_id"]), str(obj["rule_id"]))] = obj

    summary = {m: {"matched_n": 0, "matched_acc": 0, "decoy_n": 0, "decoy_acc": 0} for m in MODES}
    for i, item in enumerate(selected):
        key = (item["pair_type"], str(item["sample_id"]), str(item["rule"].rule_id))
        if key in existing_by_key:
            res_by_mode = existing_by_key[key]["modes"]
            for mode in MODES:
                res = res_by_mode[mode]
                if res["applicable"] is not None:
                    if item["pair_type"] == "matched":
                        summary[mode]["matched_n"] += 1
                        summary[mode]["matched_acc"] += int(res["applicable"])
                    else:
                        summary[mode]["decoy_n"] += 1
                        summary[mode]["decoy_acc"] += int(res["applicable"])
            continue
        sample = samples_by_id[item["sample_id"]]
        q_text = format_question(sample.question, sample.choices, sample.metadata)
        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {
                mode: ex.submit(
                    run_verify_mode,
                    backend, mode, item["sample_id"], q_text, sample.image_paths[0], item["rule"], item["mismatched_rule"]
                )
                for mode in MODES
            }
            res_by_mode = {mode: futs[mode].result() for mode in MODES}
        for mode in MODES:
            res = res_by_mode[mode]
            if res["applicable"] is not None:
                if item["pair_type"] == "matched":
                    summary[mode]["matched_n"] += 1
                    summary[mode]["matched_acc"] += int(res["applicable"])
                else:
                    summary[mode]["decoy_n"] += 1
                    summary[mode]["decoy_acc"] += int(res["applicable"])

        row_out = {
            "pair_index": i,
            "pair_type": item["pair_type"],
            "sample_index": item["sample_index"],
            "sample_id": item["sample_id"],
            "rule_id": item["rule"].rule_id,
            "rule_kind": item["rule"].kind,
            "rule_text": item["rule"].text,
            "similarity": round(item["similarity"], 6),
            "archived_verification": item["archived_verification"],
            "archived_injected": item["archived_injected"],
            "mismatched_rule_id": item["mismatched_rule"].rule_id,
            "modes": res_by_mode,
            "labels_read": False,
        }
        with out_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        if (i + 1) % 20 == 0 or (i + 1) == len(selected):
            print(json.dumps({"done": i + 1, "total": len(selected)}), flush=True)

    # Compute TPR, FPR, and Youden's J per mode
    metrics = {}
    for m, s in summary.items():
        tpr = s["matched_acc"] / s["matched_n"] if s["matched_n"] else 0.0
        fpr = s["decoy_acc"] / s["decoy_n"] if s["decoy_n"] else 0.0
        metrics[m] = {
            **s,
            "tpr_match": round(tpr, 4),
            "fpr_decoy": round(fpr, 4),
            "youden_j": round(tpr - fpr, 4),
        }
    manifest = {
        "status": "completed",
        "dataset": a.dataset,
        "model": a.vlm_name,
        "n_pairs": len(selected),
        "metrics": metrics,
        "labels_read": False,
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
