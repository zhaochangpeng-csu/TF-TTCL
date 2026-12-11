#!/usr/bin/env python3
"""Prepare disjoint 50+50 MathVista MC calibration/evaluation splits without reading answers."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_mathvista_freeform_smoke import COLUMNS, SOURCE_SHA, sha
from scripts.run_mm_direct import reject_labels


def prepare_splits(
    source: Path,
    exclusions: list[Path],
    output: Path,
    per_split: int = 50,
    expected_sha: str = SOURCE_SHA,
) -> dict:
    import pyarrow.parquet as pq
    from PIL import Image

    if output.exists():
        raise FileExistsError(output)
    if not 1 <= per_split <= 200:
        raise ValueError("Invalid per_split count")
    if sha(source) != expected_sha:
        raise ValueError("Source checksum mismatch")

    prior_ids: set[str] = set()
    prior_images: set[str] = set()
    prior_manifests: list[str] = []
    for folder in exclusions:
        manifest_path = folder / "manifest.json"
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw = (folder / "inference.jsonl").read_bytes()
        if (
            old.get("labels_read") is not False
            or old.get("source_sha256") != expected_sha
            or hashlib.sha256(raw).hexdigest() != old.get("inference_sha256")
        ):
            raise ValueError(f"Invalid prior exclusion manifest: {folder}")
        for line in raw.splitlines():
            if line.strip():
                reject_labels(json.loads(line))
        prior_ids.update(str(x) for x in old["ordered_ids"])
        prior_images.update(old["image_sha256"])
        prior_manifests.append(sha(manifest_path))

    total_needed = 2 * per_split
    selected = []
    seen_images: set[str] = set()
    seen_ids: set[str] = set()

    # Strictly project non-label columns only; answer column is never read.
    for batch in pq.ParquetFile(source).iter_batches(batch_size=32, columns=list(COLUMNS)):
        for row in batch.to_pylist():
            choices = row["choices"]
            pid = str(row["pid"]) if row["pid"] else ""
            if (
                row["question_type"] != "multi_choice"
                or not isinstance(choices, list)
                or not 2 <= len(choices) <= 5
                or not pid
                or pid in prior_ids
                or pid in seen_ids
            ):
                continue
            if (
                any(not isinstance(x, str) or not x.strip() for x in choices)
                or len({x.strip().lower() for x in choices}) != len(choices)
            ):
                continue
            question = row["question"]
            blob = (row["decoded_image"] or {}).get("bytes")
            if not isinstance(question, str) or not question.strip() or not isinstance(blob, bytes) or not blob:
                raise ValueError("Invalid MathVista MC input row")
            digest = hashlib.sha256(blob).hexdigest()
            if digest in prior_images or digest in seen_images:
                continue
            with Image.open(io.BytesIO(blob)) as img:
                fmt = img.format
                img.verify()
            ext = {"JPEG": "jpg", "MPO": "jpg", "PNG": "png", "WEBP": "webp"}.get(fmt)
            if ext is None:
                raise ValueError(f"Unsupported image format: {fmt}")
            selected.append((pid, question, choices, blob, digest, ext))
            seen_ids.add(pid)
            seen_images.add(digest)
            if len(selected) == total_needed:
                break
        if len(selected) == total_needed:
            break

    if len(selected) != total_needed:
        raise ValueError(f"Need {total_needed} unique eligible MC items, found {len(selected)}")

    splits_meta = {}
    output.mkdir(parents=True)
    for name, chunk in (("calibration", selected[:per_split]), ("evaluation", selected[per_split:])):
        sdir = output / name
        (sdir / "images").mkdir(parents=True)
        rows = []
        for pid, question, choices, blob, digest, ext in chunk:
            fname = f"{digest}.{ext}"
            (sdir / "images" / fname).write_bytes(blob)
            item = {
                "id": pid,
                "image": fname,
                "question": question,
                "choices": choices,
                "question_type": "multi_choice",
            }
            reject_labels(item)
            rows.append(item)
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        (sdir / "inference.jsonl").write_bytes(payload)
        splits_meta[name] = {
            "count": len(rows),
            "ids": [r["id"] for r in rows],
            "image_sha256": [x[4] for x in chunk],
            "inference_sha256": hashlib.sha256(payload).hexdigest(),
        }

    cal, ev = splits_meta["calibration"], splits_meta["evaluation"]
    if set(cal["ids"]) & set(ev["ids"]) or set(cal["image_sha256"]) & set(ev["image_sha256"]):
        raise ValueError("Calibration and evaluation overlap")

    manifest = {
        "dataset": "evalscope/MathVista",
        "split": "testmini",
        "subset": f"{per_split}+{per_split} disjoint multiple-choice questions with 2-5 options",
        "source_sha256": expected_sha,
        "source_columns_read": list(COLUMNS),
        "selection": "source order, multi_choice with 2-5 unique nonempty options; disjoint across prior inputs, calibration, and evaluation by ID and image SHA-256",
        "exclusion_manifest_sha256": prior_manifests,
        "excluded_prior_ids": len(prior_ids),
        "excluded_prior_images": len(prior_images),
        "labels_read": False,
        "answer_values_extracted": False,
        "splits": splits_meta,
        "limitations": (
            "Exploratory 2-5 option MathVista testmini splits; testmini answers were previously loaded into memory "
            "by an earlier open-ended offline scorer, so these splits are not untouched held-out test sets."
        ),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-split", type=int, default=50)
    args = parser.parse_args()
    m = prepare_splits(args.source, args.exclude, args.output, per_split=args.per_split)
    print(
        json.dumps(
            {
                "status": "prepared",
                "labels_read": False,
                "answer_values_extracted": False,
                "per_split": args.per_split,
                "excluded_prior_ids": m["excluded_prior_ids"],
                "excluded_prior_images": m["excluded_prior_images"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
