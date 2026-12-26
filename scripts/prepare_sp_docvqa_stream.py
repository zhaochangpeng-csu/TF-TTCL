#!/usr/bin/env python3
"""Prepare fresh cross-document SP-DocVQA streams (smoke20 & dev100) with zero label leakage.

Constructs strictly document-isolated streams from standard SP-DocVQA (`lmms-lab/DocVQA`
validation split, 5,349 rows / 938 unique UCSF documents), completely disjoint from the
previously viewed 80-item DocVQA-2026 validation subset.

Strict Design Invariants:
  1. Selection & ordering inspect ONLY unlabeled metadata (`questionId`, `question`,
     `ucsf_document_id`, `ucsf_document_page_no`, `docId`, `question_types`, image SHA-256).
     The `answers` column is NEVER inspected during selection or ordering; it is projected
     separately at the end strictly into segregated `gold_offline/*.jsonl`.
  2. Strict Cross-Document Isolation: at most ONE question per unique `ucsf_document_id`
     and unique image SHA-256 across the ENTIRE split set (`smoke20`, `dev100`, and reserved
     holdout pool), plus exclusion of any image SHA-256 from historical `docvqa2026` dirs.
  3. Natural Easy + Hard Retention: zero difficulty or model-based filtering. Within each
     unlabeled `question_types` block (`form`, `table/list`, `layout`, `free_text`),
     documents are ordered deterministically by SHA-256 of `ucsf_document_id` and assigned
     to `smoke20` (5/block = 20 docs), `dev100` (25/block = 100 docs), and `holdout_reserved`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from PIL import Image

BLOCKS = ("form", "table/list", "layout", "free_text")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_excluded_image_hashes(exclude_roots: list[Path]) -> set[str]:
    hashes: set[str] = set()
    for root in exclude_roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                hashes.add(sha256_file(p))
    return hashes


def primary_block(question_types: Any) -> str | None:
    if isinstance(question_types, str):
        qts = [question_types]
    elif isinstance(question_types, (list, tuple)):
        qts = [str(x) for x in question_types]
    else:
        qts = []
    # Deterministic priority order preferring rarer structured document types first
    for blk in BLOCKS:
        if blk in qts:
            return blk
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare fresh cross-document SP-DocVQA smoke20 & dev100 streams.")
    p.add_argument("--raw-dir", type=Path, required=True, help="Directory containing validation-*.parquet")
    p.add_argument("--out-dir", type=Path, required=True, help="Output root directory")
    p.add_argument("--exclude-dir", type=Path, action="append", default=[], help="Historical DocVQA dirs to exclude by image SHA-256")
    p.add_argument("--smoke-per-block", type=int, default=5)
    p.add_argument("--dev-per-block", type=int, default=25)
    a = p.parse_args()

    parquets = sorted(a.raw_dir.rglob("validation-*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No validation-*.parquet found under {a.raw_dir}")

    excluded_hashes = collect_excluded_image_hashes(a.exclude_dir)
    print(f"Loaded {len(excluded_hashes)} excluded historical image hashes.")

    # Phase 1: Project ONLY unlabeled metadata columns (NEVER touch 'answers'!)
    unlabeled_cols = ["questionId", "question", "question_types", "docId", "ucsf_document_id", "ucsf_document_page_no"]
    candidates_by_doc: dict[str, dict[str, Any]] = {}
    for pq_idx, pq_path in enumerate(parquets):
        tbl = pq.read_table(pq_path, columns=unlabeled_cols)
        rows = tbl.to_pylist()
        for row_idx, r in enumerate(rows):
            did = str(r.get("ucsf_document_id") or "").strip()
            qid = str(r.get("questionId") or "").strip()
            q = " ".join(str(r.get("question") or "").split())
            blk = primary_block(r.get("question_types"))
            if not did or not qid or not q or blk is None:
                continue
            # Deterministic 1 question per unique ucsf_document_id (earliest stable hash)
            q_rank = hashlib.sha256(f"sp_docvqa_q|{did}|{qid}".encode()).hexdigest()
            prev = candidates_by_doc.get(did)
            if prev is None or q_rank < prev["_q_rank"]:
                candidates_by_doc[did] = {
                    "_pq_idx": pq_idx,
                    "_row_idx": row_idx,
                    "_q_rank": q_rank,
                    "_doc_rank": hashlib.sha256(f"sp_docvqa_doc|{did}".encode()).hexdigest(),
                    "sample_id": f"spdocvqa_{qid}",
                    "question_id": qid,
                    "question": q,
                    "doc_id": did,
                    "doc_int_id": str(r.get("docId") or ""),
                    "page_no": str(r.get("ucsf_document_page_no") or ""),
                    "question_types": list(r.get("question_types") or []),
                    "block": blk,
                }

    # Group unique documents by unlabeled block, deterministically sorted by _doc_rank
    by_block: dict[str, list[dict[str, Any]]] = {b: [] for b in BLOCKS}
    for rec in candidates_by_doc.values():
        by_block[rec["block"]].append(rec)
    for b in BLOCKS:
        by_block[b].sort(key=lambda x: x["_doc_rank"])
        print(f"Block {b:12s}: {len(by_block[b]):4d} unique documents available")

    # Select candidate pool (with small buffer for image-hash deduplication)
    need_per_block = a.smoke_per_block + a.dev_per_block + 15
    selected_targets: dict[tuple[int, int], dict[str, Any]] = {}
    ordered_pool: dict[str, list[dict[str, Any]]] = {}
    for b in BLOCKS:
        pool_b = by_block[b][:need_per_block]
        if len(pool_b) < a.smoke_per_block + a.dev_per_block:
            raise RuntimeError(f"Insufficient unique docs in block {b}: {len(pool_b)}")
        ordered_pool[b] = pool_b
        for rec in pool_b:
            selected_targets[(rec["_pq_idx"], rec["_row_idx"])] = rec

    # Phase 2: Materialize ONLY the selected images (for SHA-256 deduplication) and
    # write answers ONLY into segregated gold_offline/ without ever printing or inspecting them.
    img_bytes_map: dict[str, bytes] = {}
    gold_map: dict[str, list[str]] = {}
    for pq_idx, pq_path in enumerate(parquets):
        needed_rows = sorted(ridx for (pidx, ridx) in selected_targets if pidx == pq_idx)
        if not needed_rows:
            continue
        tbl = pq.read_table(pq_path, columns=["questionId", "image", "answers"])
        sub = tbl.take(needed_rows).to_pylist()
        for ridx, r in zip(needed_rows, sub):
            rec = selected_targets[(pq_idx, ridx)]
            assert str(r["questionId"]) == rec["question_id"]
            img_obj = r["image"]
            raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) and img_obj.get("bytes") else None
            if raw_bytes is None:
                continue
            # Convert/verify clean RGB PNG bytes deterministically
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            img_bytes_map[rec["sample_id"]] = (png_bytes, sha256_bytes(raw_bytes))
            ans_list = r["answers"]
            if isinstance(ans_list, str):
                ans_list = [ans_list]
            gold_map[rec["sample_id"]] = [str(x) for x in (ans_list or [])]

    a.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = a.out_dir / "images"
    gold_dir = a.out_dir / "gold_offline"
    img_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)

    seen_img_hashes: set[str] = set(excluded_hashes)
    seen_doc_ids: set[str] = set()
    smoke_items: list[dict[str, Any]] = []
    dev_items: list[dict[str, Any]] = []

    for b in BLOCKS:
        clean_b: list[dict[str, Any]] = []
        for rec in ordered_pool[b]:
            sid = rec["sample_id"]
            if sid not in img_bytes_map:
                continue
            png_b, raw_h = img_bytes_map[sid]
            h = sha256_bytes(png_b)
            if h in seen_img_hashes or raw_h in seen_img_hashes or rec["doc_id"] in seen_doc_ids:
                continue
            seen_img_hashes.add(h)
            seen_img_hashes.add(raw_h)
            seen_doc_ids.add(rec["doc_id"])
            rec["image_sha256"] = h
            clean_b.append(rec)
            if len(clean_b) >= a.smoke_per_block + a.dev_per_block:
                break
        if len(clean_b) < a.smoke_per_block + a.dev_per_block:
            raise RuntimeError(f"After hash dedup, block {b} has only {len(clean_b)} docs")
        smoke_items.extend(clean_b[: a.smoke_per_block])
        dev_items.extend(clean_b[a.smoke_per_block : a.smoke_per_block + a.dev_per_block])

    def write_split(name: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        inf_path = a.out_dir / f"{name}_inference.jsonl"
        g_path = gold_dir / f"{name}_gold.jsonl"
        with inf_path.open("w", encoding="utf-8") as fi, g_path.open("w", encoding="utf-8") as fg:
            for idx, rec in enumerate(items):
                sid = rec["sample_id"]
                img_rel = f"images/{sid}.png"
                img_full = a.out_dir / img_rel
                img_full.write_bytes(img_bytes_map[sid][0])
                inf_row = {
                    "sample_index": idx,
                    "sample_id": sid,
                    "dataset": "sp_docvqa",
                    "question": rec["question"],
                    "choices": [],
                    "image_paths": [img_rel],
                    "image_sha256": rec["image_sha256"],
                    "doc_id": rec["doc_id"],
                    "doc_int_id": rec["doc_int_id"],
                    "page_no": rec["page_no"],
                    "question_types": rec["question_types"],
                    "block": rec["block"],
                }
                fi.write(json.dumps(inf_row, ensure_ascii=False) + "\n")
                fg.write(json.dumps({
                    "sample_id": sid,
                    "doc_id": rec["doc_id"],
                    "block": rec["block"],
                    "answers": gold_map[sid],
                }, ensure_ascii=False) + "\n")
        return {
            "count": len(items),
            "unique_docs": len({x["doc_id"] for x in items}),
            "unique_images": len({x["image_sha256"] for x in items}),
            "block_counts": dict(Counter(x["block"] for x in items)),
            "inference_file": inf_path.name,
            "inference_sha256": sha256_file(inf_path),
            "gold_file": f"gold_offline/{g_path.name}",
            "gold_sha256": sha256_file(g_path),
        }

    manifest = {
        "benchmark": "SP-DocVQA (lmms-lab/DocVQA validation)",
        "grouping_rule": "Constructed recurring-operation stream grouped by unlabeled `question_types` priority (form, table/list, layout, free_text); 1 question per unique `ucsf_document_id`, zero image SHA-256 overlap across splits or historical docvqa2026 directories, zero label inspection during selection.",
        "blocks": list(BLOCKS),
        "excluded_historical_image_hashes": len(excluded_hashes),
        "splits": {
            "smoke20": write_split("smoke20", smoke_items),
            "dev100": write_split("dev100", dev_items),
        },
        "reserved_holdout_unique_docs": len(candidates_by_doc) - len(seen_doc_ids),
        "labels_inspected_during_selection": False,
    }
    manifest_path = a.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
