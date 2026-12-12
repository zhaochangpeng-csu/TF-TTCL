#!/usr/bin/env python3
"""Prepare completely disjoint n=100 held-out evaluation splits (label-free) for ScienceQA, TextVQA, and MathVista MC."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_mathvista_freeform_smoke import COLUMNS as MV_COLUMNS, SOURCE_SHA as MV_SOURCE_SHA
from scripts.run_mm_direct import reject_labels


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _copy_calibration(prior_split_root: Path, output: Path) -> dict:
    old_m = json.loads((prior_split_root / "manifest.json").read_text(encoding="utf-8"))
    cal_dst = output / "calibration"
    shutil.copytree(prior_split_root / "calibration", cal_dst)
    return old_m


def prepare_scienceqa(source: Path, images_dir: Path, prior_split_root: Path, extra_exclude: list[Path], output: Path, count: int, seed: int):
    import pyarrow as pa
    import pyarrow.json as paj
    from PIL import Image

    if output.exists():
        raise FileExistsError(output)
    old_m = json.loads((prior_split_root / "manifest.json").read_text(encoding="utf-8"))
    raw_source_sha = sha_bytes(source.read_bytes())
    if raw_source_sha != old_m["source_sha256"]:
        raise ValueError("ScienceQA source SHA mismatch")

    excluded_ids = set(old_m["splits"]["calibration"]["ids"]) | set(old_m["splits"]["evaluation"]["ids"])
    excluded_hashes = set(old_m["splits"]["calibration"]["image_sha256"]) | set(old_m["splits"]["evaluation"]["image_sha256"])
    for inf in extra_exclude:
        for line in inf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            reject_labels(row)
            excluded_ids.add(str(row["id"]))
            if row.get("image"):
                im_p = images_dir / Path(str(row["image"])).name
                if im_p.is_file():
                    excluded_hashes.add(sha_bytes(im_p.read_bytes()))

    schema = pa.schema([("id", pa.string()), ("question", pa.string()), ("image", pa.string()),
                        ("choices", pa.list_(pa.string())), ("question_type", pa.string())])
    rows = paj.read_json(source, parse_options=paj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore")).to_pylist()
    random.Random(seed).shuffle(rows)
    chosen, seen_ids, seen_hashes = [], set(), set()
    for row in rows:
        reject_labels(row)
        qid, q, name = str(row["id"]), row["question"], Path(str(row["image"])).name
        if not qid or qid in excluded_ids or qid in seen_ids or not q or not name or not row["choices"]:
            continue
        im_p = images_dir / name
        if not im_p.is_file():
            continue
        content = im_p.read_bytes()
        dig = sha_bytes(content)
        if dig in excluded_hashes or dig in seen_hashes:
            continue
        with Image.open(im_p) as im:
            im.verify()
        seen_ids.add(qid); seen_hashes.add(dig)
        chosen.append(({"id": qid, "question": q, "image": name, "choices": row["choices"], "question_type": row["question_type"] or "multi_choice"}, content, dig))
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(f"Only found {len(chosen)} disjoint ScienceQA samples (needed {count})")

    output.mkdir(parents=True, exist_ok=False)
    _copy_calibration(prior_split_root, output)
    ev_dir = output / "evaluation"
    ev_imgs = ev_dir / "images"
    ev_imgs.mkdir(parents=True)
    out_rows = []
    for row, content, _ in chosen:
        reject_labels(row)
        (ev_imgs / row["image"]).write_bytes(content)
        out_rows.append(row)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows).encode("utf-8")
    (ev_dir / "inference.jsonl").write_bytes(payload)

    manifest = {
        "source_dataset": "ScienceQA image train canonical (heldout100)",
        "source": str(source),
        "source_sha256": raw_source_sha,
        "answer_values_extracted": False,
        "labels_read": False,
        "seed": seed,
        "prior_split_root": str(prior_split_root),
        "excluded_id_count": len(excluded_ids),
        "excluded_image_hash_count": len(excluded_hashes),
        "splits": {
            "calibration": old_m["splits"]["calibration"],
            "evaluation": {
                "count": len(out_rows),
                "ids": [x[0]["id"] for x in chosen],
                "image_sha256": [x[2] for x in chosen],
                "inference_sha256": sha_bytes(payload),
            },
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": "scienceqa_img", "eval_count": count, "excluded_ids": len(excluded_ids)}))


def prepare_textvqa(parquet_path: Path, prior_split_root: Path, output: Path, count: int, seed: int):
    import pyarrow.parquet as pq
    from PIL import Image

    if output.exists():
        raise FileExistsError(output)
    old_m = json.loads((prior_split_root / "manifest.json").read_text(encoding="utf-8"))
    excluded_ids = set(old_m["splits"]["calibration"]["ids"]) | set(old_m["splits"]["evaluation"]["ids"])
    excluded_img_ids = set(old_m["splits"]["calibration"]["image_ids"]) | set(old_m["splits"]["evaluation"]["image_ids"])
    excluded_hashes = set(old_m["splits"]["calibration"]["image_sha256"]) | set(old_m["splits"]["evaluation"]["image_sha256"])

    for item in old_m.get("excluded_inference", []):
        p = Path(item["path"])
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                excluded_ids.add(str(r["id"]))
                excluded_img_ids.add(str(r.get("image_id") or Path(str(r["image"])).stem))
    for item in old_m.get("excluded_id_manifests", []):
        p = Path(item["path"])
        if p.is_file():
            obj = json.loads(p.read_text(encoding="utf-8"))
            excluded_ids.update(str(x) for x in obj["question_ids"])
            excluded_img_ids.update(str(x) for x in obj["image_ids"])
    for root_str in old_m.get("excluded_image_roots", []):
        rp = Path(root_str)
        if rp.is_dir():
            for f in rp.iterdir():
                if f.is_file():
                    excluded_hashes.add(sha_bytes(f.read_bytes()))

    source = pq.ParquetFile(parquet_path)
    meta = source.read(columns=["question_id", "image_id", "question", "set_name"]).to_pylist()
    random.Random(seed).shuffle(meta)
    candidates, seen_ids, seen_imgs = [], set(), set()
    for row in meta:
        qid, iid, q = str(row["question_id"]), str(row["image_id"]), row["question"]
        if row["set_name"] != "train" or qid in excluded_ids or iid in excluded_img_ids or qid in seen_ids or iid in seen_imgs:
            continue
        if not qid or not iid or Path(iid).name != iid or not isinstance(q, str) or not q.strip():
            continue
        seen_ids.add(qid); seen_imgs.add(iid)
        candidates.append({"id": qid, "image_id": iid, "question": q})
        if len(candidates) >= count + 30:
            break

    wanted = {x["id"]: x for x in candidates}
    payload = {}
    for g in range(source.num_row_groups):
        for row in source.read_row_group(g, columns=["question_id", "image_id", "image"]).to_pylist():
            qid = str(row["question_id"])
            if qid in wanted:
                data = row["image"]["bytes"]
                if isinstance(data, bytes) and data:
                    payload[qid] = data

    chosen, used_hashes = [], set()
    for x in candidates:
        data = payload.get(x["id"])
        if not data:
            continue
        dig = sha_bytes(data)
        if dig in excluded_hashes or dig in used_hashes:
            continue
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            im.verify()
        ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(fmt)
        if not ext:
            continue
        used_hashes.add(dig)
        chosen.append((x, data, dig, ext))
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(f"Only found {len(chosen)} disjoint TextVQA samples (needed {count})")

    output.mkdir(parents=True, exist_ok=False)
    _copy_calibration(prior_split_root, output)
    ev_dir = output / "evaluation"
    ev_imgs = ev_dir / "images"
    ev_imgs.mkdir(parents=True)
    out_rows = []
    for x, data, _, ext in chosen:
        fname = x["image_id"] + ext
        (ev_imgs / fname).write_bytes(data)
        rec = {"id": x["id"], "image_id": x["image_id"], "question": x["question"], "image": fname}
        reject_labels(rec)
        out_rows.append(rec)
    raw_inf = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows).encode("utf-8")
    (ev_dir / "inference.jsonl").write_bytes(raw_inf)

    manifest = {
        "source_dataset": "lmms-lab/textvqa (heldout100)",
        "source_split": "train",
        "source_parquet": str(parquet_path),
        "expected_source_sha256": old_m["expected_source_sha256"],
        "labels_read": False,
        "answer_values_extracted": False,
        "seed": seed,
        "prior_split_root": str(prior_split_root),
        "excluded_id_count": len(excluded_ids),
        "excluded_image_hash_count": len(excluded_hashes),
        "splits": {
            "calibration": old_m["splits"]["calibration"],
            "evaluation": {
                "count": len(out_rows),
                "ids": [x[0]["id"] for x in chosen],
                "image_ids": [x[0]["image_id"] for x in chosen],
                "image_sha256": [x[2] for x in chosen],
                "inference_sha256": sha_bytes(raw_inf),
            },
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": "textvqa", "eval_count": count, "excluded_ids": len(excluded_ids)}))


def prepare_mathvista_mc(parquet_path: Path, prior_split_root: Path, prior_dirs: list[Path], output: Path, count: int):
    import pyarrow.parquet as pq
    from PIL import Image

    if output.exists():
        raise FileExistsError(output)
    if sha_bytes(parquet_path.read_bytes()) != MV_SOURCE_SHA:
        raise ValueError("MathVista source SHA mismatch")
    old_m = json.loads((prior_split_root / "manifest.json").read_text(encoding="utf-8"))
    excluded_ids = set(old_m["splits"]["calibration"]["ids"]) | set(old_m["splits"]["evaluation"]["ids"])
    excluded_hashes = set(old_m["splits"]["calibration"]["image_sha256"]) | set(old_m["splits"]["evaluation"]["image_sha256"])
    for d in prior_dirs:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        excluded_ids.update(str(x) for x in m.get("ordered_ids", []))
        excluded_hashes.update(m.get("image_sha256", []))

    chosen, seen_ids, seen_hashes = [], set(), set()
    for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=32, columns=list(MV_COLUMNS)):
        for row in batch.to_pylist():
            choices = row["choices"]
            pid = str(row["pid"]) if row["pid"] else ""
            if (
                row["question_type"] != "multi_choice"
                or not isinstance(choices, list)
                or not 2 <= len(choices) <= 5
                or not pid
                or pid in excluded_ids
                or pid in seen_ids
            ):
                continue
            if any(not isinstance(x, str) or not x.strip() for x in choices) or len({x.strip().lower() for x in choices}) != len(choices):
                continue
            q = row["question"]
            blob = (row["decoded_image"] or {}).get("bytes")
            if not isinstance(q, str) or not q.strip() or not isinstance(blob, bytes) or not blob:
                continue
            dig = sha_bytes(blob)
            if dig in excluded_hashes or dig in seen_hashes:
                continue
            with Image.open(io.BytesIO(blob)) as im:
                fmt = im.format
                im.verify()
            ext = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}.get(fmt, ".png")
            seen_ids.add(pid); seen_hashes.add(dig)
            fname = f"mathvista_mc_{pid}{ext}"
            rec = {
                "id": pid,
                "question": q,
                "choices": list(choices),
                "image": fname,
                "question_type": "multi_choice",
                "answer_type": row["answer_type"],
            }
            reject_labels(rec)
            chosen.append((rec, blob, dig))
            if len(chosen) == count:
                break
        if len(chosen) == count:
            break
    if len(chosen) != count:
        raise ValueError(f"Only found {len(chosen)} disjoint MathVista MC samples (needed {count})")

    output.mkdir(parents=True, exist_ok=False)
    _copy_calibration(prior_split_root, output)
    ev_dir = output / "evaluation"
    ev_imgs = ev_dir / "images"
    ev_imgs.mkdir(parents=True)
    out_rows = []
    for rec, blob, _ in chosen:
        (ev_imgs / rec["image"]).write_bytes(blob)
        out_rows.append(rec)
    raw_inf = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows).encode("utf-8")
    (ev_dir / "inference.jsonl").write_bytes(raw_inf)

    manifest = {
        "source_dataset": "evalscope/MathVista testmini MC (heldout100)",
        "source_sha256": MV_SOURCE_SHA,
        "labels_read": False,
        "answer_values_extracted": False,
        "prior_split_root": str(prior_split_root),
        "excluded_id_count": len(excluded_ids),
        "excluded_image_hash_count": len(excluded_hashes),
        "splits": {
            "calibration": old_m["splits"]["calibration"],
            "evaluation": {
                "count": len(out_rows),
                "ids": [x[0]["id"] for x in chosen],
                "image_sha256": [x[2] for x in chosen],
                "inference_sha256": sha_bytes(raw_inf),
            },
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset": "mathvista_mc", "eval_count": count, "excluded_ids": len(excluded_ids)}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["scienceqa_img", "textvqa", "mathvista_mc"], required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--images", type=Path, default=None)
    p.add_argument("--prior-split-root", type=Path, required=True)
    p.add_argument("--exclude", type=Path, action="append", default=[])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261212)
    a = p.parse_args()
    if a.dataset == "scienceqa_img":
        prepare_scienceqa(a.source, a.images, a.prior_split_root, a.exclude, a.output, a.count, a.seed)
    elif a.dataset == "textvqa":
        prepare_textvqa(a.source, a.prior_split_root, a.output, a.count, a.seed)
    else:
        prepare_mathvista_mc(a.source, a.prior_split_root, a.exclude, a.output, a.count)


if __name__ == "__main__":
    main()
