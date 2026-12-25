#!/usr/bin/env python3
"""Run zero-label Synthetic Decoy Calibration (SDC) over completed cal50 artifacts.

Given a completed unlabeled `cal50` directory (containing `predictions.jsonl` and
`rules.sqlite`), this script:
  1. Reuses all already-logged matched verification records `(similarity, vlm_applicable)`
     from `predictions.jsonl` (zero duplicated calls).
  2. Constructs strictly causal (j < t) cross-cluster synthetic decoy pairs by pairing
     each query that has >= 4 historical rules with its lowest-cosine historical rule(s).
  3. Queries the frozen VLM verifier with the exact `method_transfer_v2` prompt + evidence
     to measure `fpr_decoy`, `tpr_match`, base-rate-invariant `youden_j`, and `theta_sdc`.
  4. Saves `sdc_stats.json` (and optional `sdc_threshold.json` compatible with `FrozenThreshold`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.prompts import format_question
from core.multimodal.rule_memory import KINDS, RuleEntry
from core.multimodal.rule_runner import VERIFIER_SCHEMA, VERIFIER_SYSTEM_V2
from core.multimodal.schema import SamplingConfig
from core.multimodal.sdc import compute_sdc_stats, select_sdc_policy
from scripts.run_mm_direct import load_samples


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    denom = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if denom == 0.0:
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / denom))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_rules_sqlite(db_path: Path) -> list[RuleEntry]:
    if not db_path.is_file():
        return []
    rules: list[RuleEntry] = []
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute("PRAGMA query_only=ON")
        for kind in KINDS:
            try:
                rows = conn.execute(f"SELECT payload FROM {kind} ORDER BY sample_index, rule_id").fetchall()
            except sqlite3.OperationalError:
                continue
            for (payload,) in rows:
                rules.append(RuleEntry.from_dict(json.loads(payload)))
    return rules


def run_sdc_for_cal_dir(
    cal_dir: Path,
    inference_path: Path,
    images_dir: Path,
    dataset: str,
    count: int,
    backend: OpenAIVLMClient,
    rule_embedder,
    *,
    max_decoys: int = 60,
    seed: int = 20261225,
) -> dict[str, Any]:
    pred_path = cal_dir / "predictions.jsonl"
    db_path = cal_dir / "rules.sqlite"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Missing calibration predictions: {pred_path}")

    samples = load_samples(inference_path, images_dir, dataset, count)
    rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 1. Extract all existing matched verification records from cal50
    match_records: list[tuple[float, bool]] = []
    for r in rows:
        rm = r.get("rule_memory") or {}
        for rec in rm.get("records") or []:
            va = rec.get("verification")
            if not isinstance(va, bool):
                va = rec.get("vlm_applicable")
            if isinstance(va, bool):
                match_records.append((float(rec["similarity"]), va))

    # 2. Load causal rule pool from rules.sqlite
    rules: list[RuleEntry] = _load_rules_sqlite(db_path)
    if not rules or not match_records:
        stats = compute_sdc_stats(match_records, [])
        return {
            "cal_dir": str(cal_dir),
            "dataset": dataset,
            "model": backend.model_name,
            "labels_read": False,
            "stats": stats.__dict__,
            "decoy_calls": [],
        }

    # 3. Construct strictly causal lowest-cosine synthetic decoy pairs (zero labels!)
    # For each query idx where >= 3 causal rules (sample_index < idx) exist, pick the lowest-cosine rule(s).
    decoy_candidates: list[tuple[int, float, RuleEntry]] = []
    for idx, sample in enumerate(samples):
        causal_rules = [r for r in rules if r.sample_index < idx]
        if len(causal_rules) < 3:
            continue
        q_text = format_question(sample.question, sample.choices, sample.metadata)
        q_vec = rule_embedder.query(q_text, "image_text", sample.image_paths[0])
        scored = sorted(((_cosine(q_vec, r.vector), r) for r in causal_rules), key=lambda x: (x[0], x[1].rule_id))
        # Take up to 2 lowest-similarity rules (bottom quartile) as synthetic mismatched decoys
        take = 2 if len(scored) >= 6 else 1
        for sim, rule in scored[:take]:
            decoy_candidates.append((idx, sim, rule))

    # Evenly subsample up to max_decoys deterministically
    if len(decoy_candidates) > max_decoys:
        step = len(decoy_candidates) / max_decoys
        decoy_candidates = [decoy_candidates[int(i * step)] for i in range(max_decoys)]

    decoy_records: list[tuple[float, bool]] = []
    decoy_calls: list[dict[str, Any]] = []
    for ordinal, (idx, sim, rule) in enumerate(decoy_candidates):
        sample = samples[idx]
        q_text = format_question(sample.question, sample.choices, sample.metadata)
        kind_desc = (
            "positive (general strategy to apply)"
            if rule.kind == "positive"
            else "negative (reasoning mistake/pitfall to avoid)"
        )
        text = f"Current question: {q_text}\nRule kind: {kind_desc}\nHistorical rule: {rule.text}"
        images = [sample.image_paths[0]]
        if rule.image_path is not None and Path(rule.image_path).is_file():
            text += (
                "\nImage 1 is the CURRENT problem image. "
                "Image 2 and the following trajectory are historical evidence from a DIFFERENT past problem "
                "(use them only to verify that the rule is grounded and coherent, "
                "NOT to require matching entities, text, numbers, or vertex labels):\n"
                + (rule.trajectory or "")
            )
            images.append(rule.image_path)

        resp = backend.generate(
            VERIFIER_SYSTEM_V2,
            text,
            images,
            SamplingConfig(
                temperature=0.0,
                max_tokens=160,
                seed=seed + ordinal,
                output_schema=VERIFIER_SCHEMA,
            ),
        )
        applicable: bool | None = None
        reason = ""
        try:
            verdict = json.loads(resp.content)
            if isinstance(verdict.get("applicable"), bool):
                applicable = verdict["applicable"]
                reason = str(verdict.get("reason", ""))
        except (ValueError, TypeError):
            applicable = None
        if applicable is not None:
            decoy_records.append((sim, applicable))
        decoy_calls.append(
            {
                "sample_index": idx,
                "sample_id": sample.sample_id,
                "rule_id": rule.rule_id,
                "rule_sample_index": rule.sample_index,
                "similarity": round(sim, 6),
                "applicable": applicable,
                "reason": reason[:200],
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
            }
        )

    # Also write an SDC FrozenThreshold JSON compatible with run_rule_memory.py
    stats = compute_sdc_stats(match_records, decoy_records)
    return {
        "cal_dir": str(cal_dir),
        "dataset": dataset,
        "model": backend.model_name,
        "labels_read": False,
        "stats": stats.__dict__,
        "decoy_calls": decoy_calls,
    }


def write_sdc_frozen_threshold(
    out_path: Path,
    theta_sdc: float,
    samples_ids: Sequence[str],
    cal_dir: Path,
    stats_dict: dict[str, Any],
) -> str:
    payload = {
        "threshold": round(float(theta_sdc), 6),
        "query_mode": "image_text",
        "calibration_ids": list(samples_ids),
        "provenance_sha256": hashlib.sha256(
            json.dumps(
                {"cal_dir": str(cal_dir), "ids": list(samples_ids), "sdc": stats_dict},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest(),
        "labels_read": False,
        "sdc_stats": stats_dict,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return _sha256_file(out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Run zero-label Synthetic Decoy Calibration (SDC) on cal50.")
    p.add_argument("--cal-unan", type=Path, required=True)
    p.add_argument("--cal-hard", type=Path, default=None)
    p.add_argument("--inference", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--url", required=True)
    p.add_argument("--vlm-name", required=True)
    p.add_argument("--rule-model", type=Path, required=True)
    p.add_argument("--official-code", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-decoys", type=int, default=60)
    a = p.parse_args()

    backend = OpenAIVLMClient(a.url, a.vlm_name)
    if a.vlm_name not in [x.id for x in backend.client.models.list().data]:
        raise ValueError("Expected VLM not served: " + a.vlm_name)

    import torch
    from core.multimodal.rule_memory import Qwen3VLRuleEmbedder

    sys.path.insert(0, str(a.official_code))
    from src.models.qwen3_vl_embedding import Qwen3VLEmbedder

    original = Qwen3VLEmbedder(model_name_or_path=str(a.rule_model), torch_dtype=torch.bfloat16)
    rule_embedder = Qwen3VLRuleEmbedder(original)

    a.output_dir.mkdir(parents=True, exist_ok=True)
    samples = load_samples(a.inference, a.images, a.dataset, a.count)
    sample_ids = [s.sample_id for s in samples]

    unan_res = run_sdc_for_cal_dir(
        a.cal_unan, a.inference, a.images, a.dataset, a.count, backend, rule_embedder, max_decoys=a.max_decoys
    )
    (a.output_dir / "sdc_unan.json").write_text(json.dumps(unan_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    from core.multimodal.sdc import SDCStats

    u_th_path = a.output_dir / "sdc_threshold_unan.json"
    u_th_sha = write_sdc_frozen_threshold(u_th_path, unan_res["stats"]["theta_sdc"], sample_ids, a.cal_unan, unan_res["stats"])
    u_stats = SDCStats(**{**unan_res["stats"], "threshold_file": str(u_th_path), "threshold_sha256": u_th_sha})

    h_stats = None
    if a.cal_hard is not None and a.cal_hard.is_dir():
        hard_res = run_sdc_for_cal_dir(
            a.cal_hard, a.inference, a.images, a.dataset, a.count, backend, rule_embedder, max_decoys=a.max_decoys
        )
        (a.output_dir / "sdc_hard.json").write_text(json.dumps(hard_res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        h_th_path = a.output_dir / "sdc_threshold_hard.json"
        h_th_sha = write_sdc_frozen_threshold(h_th_path, hard_res["stats"]["theta_sdc"], sample_ids, a.cal_hard, hard_res["stats"])
        h_stats = SDCStats(**{**hard_res["stats"], "threshold_file": str(h_th_path), "threshold_sha256": h_th_sha})

    decision = select_sdc_policy(u_stats, h_stats)
    (a.output_dir / "sdc_policy.json").write_text(json.dumps(decision.__dict__, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"regime": decision.regime, "scope": decision.selected_write_scope, "reason": decision.reason}, ensure_ascii=False))


if __name__ == "__main__":
    main()
