#!/usr/bin/env python3
"""Audit one completed label-free competitive baseline stream for online causality and completeness."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.competitor_runners import COMPETITOR_METHODS


def audit_competitor(root: Path, count: int) -> dict:
    m = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if m.get("status") != "completed" or m.get("processed") != count or m.get("labels_read") is not False:
        raise ValueError("Incomplete or label-contaminated competitor stream")
    if m.get("competitor_method") not in COMPETITOR_METHODS:
        raise ValueError("Unknown competitor method in manifest")
    rows = [json.loads(s) for s in (root / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    if len(rows) != count:
        raise ValueError(f"Expected {count} predictions, got {len(rows)}")

    total_written = 0
    total_retrieved = 0
    total_calls = 0
    truncated = 0
    seen_cards = 0
    for i, row in enumerate(rows):
        if row.get("sample_index") != i or row.get("sample_id") != m["ordered_ids"][i]:
            raise ValueError(f"Ordering mismatch at index {i}")
        if row.get("labels_read") is not False:
            raise ValueError(f"labels_read not False at index {i}")
        if row.get("memory_size_before") != seen_cards:
            raise ValueError(f"Memory size mismatch at index {i}: {row.get('memory_size_before')} != {seen_cards}")
        for r in row.get("retrieved_cards", []):
            if int(r["sample_index"]) >= i:
                raise ValueError(f"Causal leak at index {i}: retrieved sample_index {r['sample_index']}")
            total_retrieved += 1
        for c in row.get("calls", []):
            total_calls += 1
            if c.get("purpose") == "candidate" and c.get("response", {}).get("finish_reason") != "stop":
                truncated += 1
        written = row.get("written_cards", [])
        for w in written:
            if int(w["sample_index"]) != i:
                raise ValueError(f"Written card sample_index mismatch at {i}")
        seen_cards += len(written)
        total_written += len(written)

    if truncated > 0:
        raise ValueError(f"Detected {truncated} truncated candidate calls")

    return {
        "method": m["competitor_method"],
        "samples": count,
        "labels_read": False,
        "total_calls": total_calls,
        "total_retrieved": total_retrieved,
        "total_written": total_written,
        "truncated_candidates": truncated,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--count", type=int, required=True)
    a = p.parse_args()
    print(json.dumps(audit_competitor(a.root, a.count), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
