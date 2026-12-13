#!/usr/bin/env python3
"""Prepare label-free domain-recurrent / skill-clustered continual learning splits (cal50 + eval100 + shuffled100)."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.json as paj
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_mm_direct import reject_labels


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_exclusions(paths: list[Path], img_root: Path | None = None) -> tuple[set[str], set[str]]:
    excluded_ids: set[str] = set()
    excluded_hashes: set[str] = set()
    visited: set[Path] = set()
    queue: list[Path] = list(paths)

    while queue:
        p = queue.pop(0)
        try:
            rp = p.resolve()
        except OSError:
            rp = p
        if rp in visited or not p.exists():
            continue
        visited.add(rp)

        if p.is_dir():
            m = p / "manifest.json"
            if m.is_file():
                queue.append(m)
            for sub in ("input/inference.jsonl", "calibration/inference.jsonl", "evaluation/inference.jsonl"):
                fp = p / sub
                if fp.is_file():
                    queue.append(fp)
            continue

        if p.name == "manifest.json":
            m = json.loads(p.read_text(encoding="utf-8"))
            excluded_ids.update(str(x) for x in m.get("excluded_ids", []))
            for sp in (m.get("splits") or {}).values():
                excluded_ids.update(str(x) for x in sp.get("ids", []))
                excluded_hashes.update(str(x) for x in sp.get("image_sha256", []))
            prior_root = m.get("prior_split_root")
            if prior_root:
                queue.append(Path(prior_root))
            for item in m.get("excluded_inference", []):
                ip = Path(item["path"]) if isinstance(item, dict) else Path(item)
                queue.append(ip)
        elif p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if "sample_id" in row:
                    excluded_ids.add(str(row["sample_id"]))
                elif "id" in row:
                    excluded_ids.add(str(row["id"]))
                for h in row.get("image_hashes", []) or []:
                    excluded_hashes.add(str(h))
                img_field = row.get("image")
                if img_field:
                    cand_paths = [p.parent / "images" / Path(str(img_field)).name]
                    if img_root is not None:
                        cand_paths.append(img_root / Path(str(img_field)).name)
                    for cp in cand_paths:
                        if cp.is_file():
                            excluded_hashes.add(sha256_bytes(cp.read_bytes()))
                            break

    return excluded_ids, excluded_hashes


def prepare_mathvista_continual(source: Path, out: Path, exclude_paths: list[Path], seed: int) -> None:
    if out.exists():
        raise FileExistsError(out)
    excluded_ids, excluded_hashes = load_exclusions(exclude_paths)
    # Read ONLY label-free columns from Parquet; never read the 'answer' column.
    cols = ["pid", "question", "decoded_image", "choices", "question_type", "answer_type", "metadata"]
    rows = pq.read_table(source, columns=cols).to_pylist()

    domain_order = (
        "geometry problem solving",
        "figure question answering",
        "visual question answering",
        "textbook question answering",
    )
    buckets: dict[str, list[dict]] = {d: [] for d in domain_order}
    seen_ids: set[str] = set()
    seen_img: set[str] = set()
    for r in rows:
        pid = str(r["pid"])
        if pid in excluded_ids or pid in seen_ids or r.get("question_type") != "multi_choice":
            continue
        raw_choices = r.get("choices") or []
        choices = [str(c).strip() for c in raw_choices]
        if not (2 <= len(choices) <= 5) or any(not c for c in choices) or len(set(choices)) != len(choices):
            continue
        raw_img = r.get("decoded_image")
        img_bytes = raw_img["bytes"] if isinstance(raw_img, dict) and raw_img.get("bytes") else None
        if not img_bytes:
            continue
        img_hash = sha256_bytes(img_bytes)
        if img_hash in excluded_hashes or img_hash in seen_img:
            continue
        with Image.open(io.BytesIO(img_bytes)) as im:
            im.verify()

        meta = r.get("metadata") or {}
        src = str(meta.get("source") or "")
        task = str(meta.get("task") or "")
        if task not in buckets:
            continue

        seen_ids.add(pid)
        seen_img.add(img_hash)
        buckets[task].append({
            "id": pid,
            "question": str(r["question"]),
            "choices": choices,
            "image_bytes": img_bytes,
            "image_sha256": img_hash,
            "domain": task,
            "source_name": src,
            "answer_type": str(r.get("answer_type") or "text"),
        })

    cal_counts = (13, 13, 12, 12)
    eval_n = 25
    rng = random.Random(seed)
    cal_items, eval_items = [], []
    for dom, cn in zip(domain_order, cal_counts):
        items = list(buckets[dom])
        if len(items) < cn + eval_n:
            raise ValueError(f"Domain {dom} has only {len(items)} disjoint items (need {cn + eval_n})")
        rng.shuffle(items)
        cal_items.extend(items[:cn])
        eval_items.extend(items[cn : cn + eval_n])

    _write_continual_splits(
        out, "mathvista_mc", cal_items, eval_items,
        excluded_ids, excluded_hashes, domain_order, seed,
        bucket_counts={d: len(buckets[d]) for d in domain_order},
    )


def prepare_scienceqa_continual(
    source: Path,
    img_root: Path,
    out: Path,
    exclude_paths: list[Path],
    seed: int,
    eval_per_domain: int = 25,
    reuse_calibration: Path | None = None,
) -> None:
    if out.exists():
        raise FileExistsError(out)
    excluded_ids, excluded_hashes = load_exclusions(exclude_paths, img_root=img_root)
    target_skills = (
        "Compare magnitudes of magnetic forces",
        "Compare concentrations of solutions",
        "Identify magnets that attract or repel",
        "Read a map: cardinal directions",
    )
    # Read ONLY label-free columns using pyarrow explicit schema; never touch 'answer'.
    schema = pa.schema([
        ("id", pa.string()),
        ("question", pa.string()),
        ("image", pa.string()),
        ("choices", pa.list_(pa.string())),
        ("question_type", pa.string()),
        ("topic", pa.string()),
        ("skill", pa.string()),
    ])
    rows = paj.read_json(
        source,
        parse_options=paj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore"),
    ).to_pylist()
    random.Random(seed).shuffle(rows)

    buckets: dict[str, list[dict]] = {s: [] for s in target_skills}
    seen_ids: set[str] = set()
    seen_img: set[str] = set()
    for r in rows:
        reject_labels(r)
        sid = str(r["id"])
        if not sid or sid in excluded_ids or sid in seen_ids:
            continue
        sk = str(r.get("skill") or "")
        if sk not in buckets:
            continue
        choices = [str(c).strip() for c in (r.get("choices") or [])]
        if not (2 <= len(choices) <= 5) or any(not c for c in choices):
            continue
        img_rel = r.get("image")
        if not img_rel:
            continue
        img_path = img_root / Path(str(img_rel)).name
        if not img_path.is_file():
            continue
        img_bytes = img_path.read_bytes()
        img_hash = sha256_bytes(img_bytes)
        if img_hash in excluded_hashes or img_hash in seen_img:
            continue
        with Image.open(img_path) as im:
            im.verify()

        seen_ids.add(sid)
        seen_img.add(img_hash)
        buckets[sk].append({
            "id": sid,
            "question": str(r["question"]),
            "choices": choices,
            "image_bytes": img_bytes,
            "image_sha256": img_hash,
            "domain": sk,
            "source_name": str(r.get("topic") or ""),
            "answer_type": "text",
        })

    cal_items, eval_items = [], []
    if reuse_calibration is not None:
        cal_manifest = json.loads((reuse_calibration / "manifest.json").read_text(encoding="utf-8"))
        cal_meta = cal_manifest["splits"]["calibration"]
        cal_rows = [json.loads(l) for l in (reuse_calibration / "calibration/inference.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for row, dom in zip(cal_rows, cal_meta["domains"]):
            reject_labels(row)
            img_b = (reuse_calibration / "calibration/images" / Path(row["image"]).name).read_bytes()
            cal_items.append({
                "id": str(row["id"]),
                "question": str(row["question"]),
                "choices": list(row["choices"]),
                "image_bytes": img_b,
                "image_sha256": sha256_bytes(img_b),
                "domain": dom,
                "source_name": "",
                "answer_type": str(row.get("answer_type") or "text"),
            })
        for sk in target_skills:
            items = buckets[sk]
            if len(items) < eval_per_domain:
                raise ValueError(f"Skill {sk} has only {len(items)} disjoint items (need {eval_per_domain})")
            eval_items.extend(items[:eval_per_domain])
    else:
        cal_counts = (13, 13, 12, 12)
        for sk, cn in zip(target_skills, cal_counts):
            items = buckets[sk]
            if len(items) < cn + eval_per_domain:
                raise ValueError(f"Skill {sk} has only {len(items)} disjoint items (need {cn + eval_per_domain})")
            cal_items.extend(items[:cn])
            eval_items.extend(items[cn : cn + eval_per_domain])

    _write_continual_splits(
        out, "scienceqa_img", cal_items, eval_items,
        excluded_ids, excluded_hashes, target_skills, seed,
        bucket_counts={s: len(buckets[s]) for s in target_skills},
        cal_already_excluded=(reuse_calibration is not None),
    )


def _write_continual_splits(
    out: Path,
    dataset: str,
    cal_items: list[dict],
    eval_items: list[dict],
    excluded_ids: set[str],
    excluded_hashes: set[str],
    domain_order: tuple[str, ...],
    seed: int,
    bucket_counts: dict[str, int],
    cal_already_excluded: bool = False,
) -> None:
    shuffled_eval = list(eval_items)
    random.Random(seed).shuffle(shuffled_eval)

    out.mkdir(parents=True, exist_ok=False)
    splits_meta = {}
    for split_name, items in (
        ("calibration", cal_items),
        ("evaluation", eval_items),
        ("evaluation_shuffled", shuffled_eval),
    ):
        sp_dir = out / split_name
        img_dir = sp_dir / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        ids, hashes, domains = [], [], []
        for item in items:
            ext = ".jpg" if item["image_bytes"][:3] == b"\xff\xd8\xff" else ".png"
            fname = f"{dataset}_{item['id']}{ext}"
            (img_dir / fname).write_bytes(item["image_bytes"])
            row = {
                "id": item["id"],
                "question": item["question"],
                "choices": item["choices"],
                "image": fname,
                "question_type": "multi_choice",
                "answer_type": item["answer_type"],
            }
            reject_labels(row)
            lines.append(json.dumps(row, ensure_ascii=False))
            ids.append(item["id"])
            hashes.append(item["image_sha256"])
            domains.append(item["domain"])
        raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        (sp_dir / "inference.jsonl").write_bytes(raw_bytes)
        splits_meta[split_name] = {
            "count": len(items),
            "ids": ids,
            "image_sha256": hashes,
            "domains": domains,
            "inference_sha256": sha256_bytes(raw_bytes),
        }

    # Verify strict disjointness between calibration and evaluation
    cal_id_set = set(splits_meta["calibration"]["ids"])
    ev_id_set = set(splits_meta["evaluation"]["ids"])
    cal_h_set = set(splits_meta["calibration"]["image_sha256"])
    ev_h_set = set(splits_meta["evaluation"]["image_sha256"])
    assert not (cal_id_set & ev_id_set), "Calibration/evaluation ID overlap!"
    assert not (cal_h_set & ev_h_set), "Calibration/evaluation image hash overlap!"
    check_ids = ev_id_set if cal_already_excluded else (cal_id_set | ev_id_set)
    check_h = ev_h_set if cal_already_excluded else (cal_h_set | ev_h_set)
    assert not (check_ids & excluded_ids), "Excluded ID overlap!"
    assert not (check_h & excluded_hashes), "Excluded image hash overlap!"

    manifest = {
        "dataset": dataset,
        "protocol": "domain_recurrent_continual_v1",
        "seed": seed,
        "domain_order": list(domain_order),
        "available_disjoint_counts": bucket_counts,
        "labels_read": False,
        "answer_values_extracted": False,
        "excluded_id_count": len(excluded_ids),
        "excluded_image_hash_count": len(excluded_hashes),
        "splits": splits_meta,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "dataset": dataset,
        "out": str(out),
        "cal_count": len(cal_items),
        "eval_count": len(eval_items),
        "excluded_ids": len(excluded_ids),
        "excluded_hashes": len(excluded_hashes),
        "available_disjoint_counts": bucket_counts,
        "cal_domain_counts": {d: splits_meta["calibration"]["domains"].count(d) for d in domain_order},
        "eval_domain_counts": {d: splits_meta["evaluation"]["domains"].count(d) for d in domain_order},
    }, ensure_ascii=False, indent=2))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["mathvista_mc", "scienceqa_img"], required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--img-root", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--exclude", type=Path, nargs="*", default=[])
    p.add_argument("--seed", type=int, default=20261212)
    p.add_argument("--eval-per-domain", type=int, default=25)
    p.add_argument("--reuse-calibration", type=Path, default=None)
    a = p.parse_args()
    if a.dataset == "mathvista_mc":
        prepare_mathvista_continual(a.source, a.out, a.exclude, a.seed)
    else:
        if a.img_root is None:
            raise ValueError("--img-root is required for scienceqa_img")
        prepare_scienceqa_continual(
            a.source, a.img_root, a.out, a.exclude, a.seed,
            eval_per_domain=a.eval_per_domain, reuse_calibration=a.reuse_calibration,
        )


if __name__ == "__main__":
    main()
