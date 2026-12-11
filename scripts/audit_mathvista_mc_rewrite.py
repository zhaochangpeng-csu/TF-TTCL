#!/usr/bin/env python3
"""Audit a completed label-free MathVista multiple-choice rewrite stream."""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_mathvista_mc import audit_closed

REWRITE_MODES = ("text", "image", "both")


def audit_rewrite_stream(directory: Path, count: int = 20, expected_mode: str | None = None) -> dict:
    closed_audit = audit_closed(directory, count)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    mode = manifest.get("rewrite_mode")
    if mode not in REWRITE_MODES:
        raise ValueError(f"Expected rewrite_mode in {REWRITE_MODES}, got {mode!r}")
    if expected_mode is not None and mode != expected_mode:
        raise ValueError(f"Rewrite mode mismatch: expected {expected_mode!r}, got {mode!r}")

    rows = [json.loads(line) for line in (directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != count:
        raise ValueError(f"Expected {count} prediction rows, got {len(rows)}")

    rewrites = []
    attempts = []
    ops_proposed: collections.Counter[str] = collections.Counter()
    ops_applied_changed_image: collections.Counter[str] = collections.Counter()
    changed_text_count = 0
    changed_image_count = 0

    for index, row in enumerate(rows):
        row_rewrites = row.get("rewrites")
        variants = row.get("variants")
        if not isinstance(row_rewrites, list) or len(row_rewrites) != 4:
            raise ValueError(f"Sample {index}: expected 4 rewrite records")
        if not isinstance(variants, list) or len(variants) != 4:
            raise ValueError(f"Sample {index}: expected 4 variant strings")
        if len(row.get("image_hashes", [])) != 1:
            raise ValueError(f"Sample {index}: rewrite audit requires single original image")
        orig_img_hash = row["image_hashes"][0]

        for j, rw in enumerate(row_rewrites):
            if rw.get("mode") != mode:
                raise ValueError(f"Sample {index} rewrite {j}: mode mismatch")
            if rw.get("original_question") != row["original_question"]:
                raise ValueError(f"Sample {index} rewrite {j}: original_question mismatch")
            if rw.get("original_image_hash") != orig_img_hash:
                raise ValueError(f"Sample {index} rewrite {j}: original_image_hash mismatch")
            if rw.get("joint_recombined_verified") is not False:
                raise ValueError(f"Sample {index} rewrite {j}: joint_recombined_verified must be False")
            rw_attempts = rw.get("attempts")
            if not isinstance(rw_attempts, list) or not 1 <= len(rw_attempts) <= 2:
                raise ValueError(f"Sample {index} rewrite {j}: invalid attempts count")
            for attempt in rw_attempts:
                for spec in attempt.get("operations") or []:
                    if isinstance(spec, dict) and isinstance(spec.get("op"), str):
                        ops_proposed[spec["op"]] += 1
                if attempt.get("error") is None and attempt.get("tutor") is not None:
                    if mode == "text":
                        if attempt.get("image_changed") is not None or attempt.get("image_validation") is not None:
                            raise ValueError(f"Sample {index} rewrite {j}: text mode recorded image fields")
                    elif mode == "image":
                        if attempt.get("text_changed") is not None or attempt.get("text_validation") is not None:
                            raise ValueError(f"Sample {index} rewrite {j}: image mode recorded text fields")
            if variants[j] != rw.get("question"):
                raise ValueError(f"Sample {index} rewrite {j}: variant text mismatch")

            if rw["question"] != row["original_question"]:
                changed_text_count += 1
            if rw["image_hash"] != orig_img_hash:
                changed_image_count += 1
                final_ops = rw_attempts[-1].get("operations") or []
                for spec in final_ops:
                    if isinstance(spec, dict) and isinstance(spec.get("op"), str):
                        ops_applied_changed_image[spec["op"]] += 1

            role_name = f"student_{j + 1}"
            for arm in ("select_no_memory", "tf_ttcl_mm_direct"):
                matched = [c for c in row["arms"][arm]["calls"] if c.get("role") == role_name]
                if len(matched) != 1:
                    raise ValueError(f"Sample {index} arm {arm}: expected single call for {role_name}")
                call = matched[0]
                if call.get("question_variant") != rw["question"]:
                    raise ValueError(f"Sample {index} arm {arm} {role_name}: question_variant mismatch")
                if call.get("image_hashes") != [rw["image_hash"]]:
                    raise ValueError(f"Sample {index} arm {arm} {role_name}: image_hashes mismatch")

            rewrites.append(rw)
            attempts.extend(rw_attempts)

    verdicts = {}
    for key in ("text_validation", "image_validation"):
        counts = collections.Counter(str(a[key]["unchanged"]) for a in attempts if a.get(key))
        verdicts[key] = dict(counts)

    raw_calls_path = directory / "raw_calls.jsonl"
    raw_calls = [json.loads(line) for line in raw_calls_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    responses = [c["response"] for c in raw_calls if "response" in c]
    written_rules = dict(collections.Counter(r["kind"] for row in rows for r in row["written_rules"]))

    return {
        **closed_audit,
        "rewrite_mode": mode,
        "rewrite_summary": {
            "rewrites": len(rewrites),
            "attempts": len(attempts),
            "fallback_reasons": dict(collections.Counter(rw["fallback"] for rw in rewrites)),
            "fallback_count": sum(1 for rw in rewrites if rw["fallback"] != "none"),
            "changed_text_count": changed_text_count,
            "changed_image_count": changed_image_count,
            "verification_results_per_attempt": verdicts,
            "operations_proposed": dict(ops_proposed),
            "operations_used_in_changed_images": dict(ops_applied_changed_image),
            "recombined_joint_validation_performed": False,
            "interpretation": "Frozen VLM judgments; not proof of semantic preservation.",
        },
        "stream_usage": {
            "actual_calls": len(raw_calls),
            "failed_calls": len(raw_calls) - len(responses),
            "input_tokens": sum(r["prompt_tokens"] for r in responses),
            "output_tokens": sum(r["completion_tokens"] for r in responses),
            "call_latency_seconds": sum(r["latency_seconds"] for r in responses),
            "written_rules": written_rules,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--expected-mode", choices=REWRITE_MODES, default=None)
    args = parser.parse_args()
    result = audit_rewrite_stream(args.directory, args.count, expected_mode=args.expected_mode)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
