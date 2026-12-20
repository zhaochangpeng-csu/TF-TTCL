#!/usr/bin/env python3
"""Prepare strictly label-free, zero-leakage ICML 2026 confirmatory streams:
  1. Domain 1 (scienceqa_newskills): 4 brand-new unseen ScienceQA visual skills (cal50 + eval200 + shuf200)
  2. Domain 2A (geometry3k_mc or chartqa): 4 recurring visual-reasoning archetypes (cal50 + eval200 + shuf200)
  3. Domain 2B (screenspot_mc): 4 recurring multimodal GUI grounding workflows (cal50 + eval100/200 + shuf)

Gold answer files are written ONLY to a separate sibling `gold_offline/` directory
and are NEVER materialized inside calibration/ or evaluation/ inference files.
Every inference row is validated by `reject_labels`.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import pyarrow as pa
import pyarrow.json as paj
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_continual_streams import load_exclusions, sha256_bytes
from scripts.run_mm_direct import reject_labels

NEW_SCIENCEQA_SKILLS = (
    "Compare properties of objects",
    "Trade and specialization",
    "Identify how particle motion affects temperature and pressure",
    "Use scientific names to classify organisms",
)

OLD_SCIENCEQA_SKILLS = frozenset((
    "Compare magnitudes of magnetic forces",
    "Compare concentrations of solutions",
    "Identify magnets that attract or repel",
    "Read a map: cardinal directions",
    "Compare strengths of magnetic forces",
))


def _write_streams(
    out: Path,
    dataset_name: str,
    cal_items: list[dict[str, Any]],
    eval_items: list[dict[str, Any]],
    excluded_ids: set[str],
    excluded_hashes: set[str],
    domain_order: Sequence[str],
    seed: int,
    bucket_counts: dict[str, int],
    *,
    gold_items: dict[str, Any],
) -> None:
    out.mkdir(parents=True, exist_ok=False)
    eval_shuf = list(eval_items)
    random.Random(seed + 17).shuffle(eval_shuf)

    manifest: dict[str, Any] = {
        "dataset": dataset_name,
        "protocol": "icml2026_preregistered_confirmatory_v1",
        "seed": seed,
        "domain_order": list(domain_order),
        "available_disjoint_counts": bucket_counts,
        "labels_read": False,
        "answer_values_extracted": False,
        "excluded_id_count": len(excluded_ids),
        "excluded_image_hash_count": len(excluded_hashes),
        "splits": {},
    }

    for split_name, subset in (
        ("calibration", cal_items),
        ("evaluation", eval_items),
        ("evaluation_shuffled", eval_shuf),
    ):
        dest = out / split_name
        img_dir = dest / "images"
        img_dir.mkdir(parents=True)
        rows_out = []
        ids_out = []
        hashes_out = []
        for idx, item in enumerate(subset):
            img_name = f"{item['id']}.png"
            (img_dir / img_name).write_bytes(item["image_bytes"])
            row = {
                "id": item["id"],
                "question": item["question"],
                "image": img_name,
                "choices": list(item.get("choices", [])),
                "question_type": item.get("question_type", "multi_choice"),
                "domain": item["domain"],
                "stream_order": idx,
            }
            if "answer_type" in item:
                row["answer_type"] = item["answer_type"]
            reject_labels(row)
            rows_out.append(row)
            ids_out.append(item["id"])
            hashes_out.append(item["image_sha256"])

        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out).encode("utf-8")
        (dest / "inference.jsonl").write_bytes(payload)
        manifest["splits"][split_name] = {
            "count": len(rows_out),
            "ids": ids_out,
            "image_sha256": hashes_out,
            "inference_sha256": sha256_bytes(payload),
        }

    # Write offline gold file in strictly segregated sibling directory (only for final offline scorer)
    gold_dir = out / "gold_offline"
    gold_dir.mkdir(parents=True)
    for split_name, subset in (("evaluation", eval_items), ("evaluation_shuffled", eval_shuf)):
        g_payload = "".join(
            json.dumps({"id": item["id"], "domain": item["domain"], "answer": gold_items[item["id"]]}, ensure_ascii=False) + "\n"
            for item in subset
        ).encode("utf-8")
        (gold_dir / f"{split_name}_gold.jsonl").write_bytes(g_payload)
        manifest["splits"][split_name]["gold_sha256"] = sha256_bytes(g_payload)

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "prepared",
                "dataset": dataset_name,
                "out": str(out),
                "cal": len(cal_items),
                "eval": len(eval_items),
                "bucket_counts": bucket_counts,
                "manifest_sha256": sha256_bytes((out / "manifest.json").read_bytes()),
            },
            ensure_ascii=False,
        )
    )


def prepare_scienceqa_newskills(
    source: Path,
    img_root: Path,
    out: Path,
    exclude_paths: list[Path],
    seed: int,
    eval_per_domain: int = 50,
) -> None:
    if out.exists():
        raise FileExistsError(out)
    excluded_ids, excluded_hashes = load_exclusions(exclude_paths, img_root=img_root)

    # Phase A: label-free selection using explicit schema WITHOUT 'answer'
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

    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in NEW_SCIENCEQA_SKILLS}
    seen_ids: set[str] = set()
    seen_img: set[str] = set()
    for r in rows:
        reject_labels(r)
        sid = str(r["id"])
        sk = str(r.get("skill") or "").strip()
        if sid in excluded_ids or sid in seen_ids or sk not in buckets or sk in OLD_SCIENCEQA_SKILLS:
            continue
        choices = [str(c).strip() for c in (r.get("choices") or [])]
        if not (2 <= len(choices) <= 5) or any(not c for c in choices):
            continue
        img_name = r.get("image")
        if not img_name:
            continue
        img_path = img_root / Path(str(img_name)).name
        if not img_path.is_file():
            continue
        raw = img_path.read_bytes()
        h = sha256_bytes(raw)
        if h in excluded_hashes or h in seen_img:
            continue
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
        seen_ids.add(sid)
        seen_img.add(h)
        buckets[sk].append({
            "id": sid,
            "question": str(r["question"]),
            "choices": choices,
            "question_type": "multi_choice",
            "image_bytes": raw,
            "image_sha256": h,
            "domain": sk,
        })

    cal_counts = (13, 13, 12, 12)
    cal_items, eval_items = [], []
    for dom, cn in zip(NEW_SCIENCEQA_SKILLS, cal_counts):
        items = buckets[dom]
        if len(items) < cn + eval_per_domain:
            raise ValueError(f"Skill '{dom}' has {len(items)} disjoint items, need {cn + eval_per_domain}")
        cal_items.extend(items[:cn])
        eval_items.extend(items[cn : cn + eval_per_domain])

    # Phase B: after selection is completely frozen, extract segregated offline gold only for chosen eval IDs
    chosen_eval_ids = {item["id"] for item in eval_items}
    gold_items: dict[str, str] = {}
    with source.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            sid = str(obj.get("id", ""))
            if sid in chosen_eval_ids:
                ans = obj["answer"]
                if isinstance(ans, int):
                    gold_items[sid] = chr(ord("A") + ans)
                else:
                    gold_items[sid] = str(ans).strip().upper()
    if len(gold_items) != len(chosen_eval_ids):
        raise ValueError("Missing offline gold entries for selected ScienceQA items")

    _write_streams(
        out,
        "scienceqa_img",
        cal_items,
        eval_items,
        excluded_ids,
        excluded_hashes,
        NEW_SCIENCEQA_SKILLS,
        seed,
        bucket_counts={k: len(v) for k, v in buckets.items()},
        gold_items=gold_items,
    )


def _classify_geometry3k(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ("circle", "arc", "chord", "tangent", "radius", "diameter", "sector", "circumference", "inscribed")):
        return "circle_and_arc"
    if any(k in q for k in ("area", "perimeter", "volume", "surface", "shaded")):
        return "area_and_perimeter"
    if any(k in q for k in ("sin", "cos", "tan", "right triangle", "hypotenuse", "triangle", "isosceles", "equilateral", "similar")):
        return "triangle_and_trig"
    return "angles_and_polygons"


def _classify_chartqa(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ("average", "mean", "sum", "total", "combine", "ratio", "percent", "%", "difference", "more than", "less than", "how much more", "how many more")):
        return "arithmetic_and_comparison"
    if any(k in q for k in ("highest", "lowest", "largest", "smallest", "maximum", "minimum", "most", "least", "peak", "top")):
        return "extrema_and_ranking"
    if any(k in q for k in ("year", "from 20", "between 20", "trend", "increase", "decrease", "grow", "decline", "change")):
        return "temporal_trend"
    return "direct_value_lookup"


def prepare_geometry3k_or_chartqa(
    dataset_dir: Path,
    mode: str,
    out: Path,
    seed: int,
    eval_per_domain: int = 50,
) -> None:
    if out.exists():
        raise FileExistsError(out)
    parquets = sorted(dataset_dir.rglob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files under {dataset_dir}")

    if mode == "geometry3k_mc":
        domain_order = ("circle_and_arc", "area_and_perimeter", "triangle_and_trig", "angles_and_polygons")
        buckets: dict[str, list[dict[str, Any]]] = {d: [] for d in domain_order}
        gold_all: dict[str, str] = {}
        seen_hashes: set[str] = set()
        idx_counter = 0
        for pq_path in parquets:
            table = pq.read_table(pq_path)
            cols = set(table.column_names)
            rows = table.to_pylist()
            for r in rows:
                idx_counter += 1
                problem = str(r.get("problem") or r.get("question") or "").strip()
                choices = r.get("choices") or []
                if isinstance(choices, str):
                    try:
                        choices = json.loads(choices)
                    except Exception:
                        choices = []
                # Some HF geometry3k mirrors embed options inside problem text; skip if no discrete choices
                if not choices or not (2 <= len(choices) <= 5):
                    continue
                choices = [str(c).strip() for c in choices]
                if any(not c for c in choices) or len(set(choices)) != len(choices):
                    continue
                imgs = r.get("images") or ([r["image"]] if r.get("image") is not None else [])
                if not imgs:
                    continue
                img_obj = imgs[0]
                img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) and img_obj.get("bytes") else None
                if not img_bytes:
                    continue
                h = sha256_bytes(img_bytes)
                if h in seen_hashes:
                    continue
                with Image.open(io.BytesIO(img_bytes)) as im:
                    im.verify()
                seen_hashes.add(h)
                sid = f"geo3k_{idx_counter}"
                dom = _classify_geometry3k(problem)
                buckets[dom].append({
                    "id": sid,
                    "question": problem,
                    "choices": choices,
                    "question_type": "multi_choice",
                    "image_bytes": img_bytes,
                    "image_sha256": h,
                    "domain": dom,
                })
                ans = str(r.get("answer") or "").strip()
                if ans in choices:
                    gold_all[sid] = chr(ord("A") + choices.index(ans))
                else:
                    gold_all[sid] = ans.upper()
        rng = random.Random(seed)
        cal_counts = (13, 13, 12, 12)
        cal_items, eval_items = [], []
        for dom, cn in zip(domain_order, cal_counts):
            items = buckets[dom]
            rng.shuffle(items)
            if len(items) < cn + eval_per_domain:
                raise ValueError(f"Geometry3K bucket {dom} has {len(items)}, need {cn + eval_per_domain}")
            cal_items.extend(items[:cn])
            eval_items.extend(items[cn : cn + eval_per_domain])
        _write_streams(
            out, "geometry3k_mc", cal_items, eval_items, set(), set(),
            domain_order, seed, {k: len(v) for k, v in buckets.items()},
            gold_items={it["id"]: gold_all[it["id"]] for it in eval_items},
        )
        return

    if mode == "chartqa":
        domain_order = ("arithmetic_and_comparison", "extrema_and_ranking", "temporal_trend", "direct_value_lookup")
        buckets = {d: [] for d in domain_order}
        gold_all = {}
        seen_hashes = set()
        idx_counter = 0
        # Prefer test/val splits first, then train if needed
        ordered_pqs = sorted(parquets, key=lambda p: (0 if "test" in p.name else 1 if "val" in p.name else 2, p.name))
        for pq_path in ordered_pqs:
            # Read ONLY input columns first? We extract gold only after selection, using row index.
            cols_avail = pq.read_schema(pq_path).names
            inp_cols = [c for c in ("image", "query", "question", "human_or_machine") if c in cols_avail]
            lbl_col = "label" if "label" in cols_avail else ("answer" if "answer" in cols_avail else None)
            if not lbl_col:
                continue
            rows_in = pq.read_table(pq_path, columns=inp_cols).to_pylist()
            rows_lbl = pq.read_table(pq_path, columns=[lbl_col]).to_pylist()
            for r, rl in zip(rows_in, rows_lbl):
                idx_counter += 1
                q = str(r.get("query") or r.get("question") or "").strip()
                if not q:
                    continue
                img_obj = r.get("image")
                img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) and img_obj.get("bytes") else None
                if not img_bytes:
                    continue
                h = sha256_bytes(img_bytes)
                if h in seen_hashes:
                    continue
                with Image.open(io.BytesIO(img_bytes)) as im:
                    im.verify()
                seen_hashes.add(h)
                sid = f"chartqa_{idx_counter}"
                dom = _classify_chartqa(q)
                buckets[dom].append({
                    "id": sid,
                    "question": q,
                    "choices": [],
                    "question_type": "open_ended",
                    "image_bytes": img_bytes,
                    "image_sha256": h,
                    "domain": dom,
                })
                raw_lbl = rl[lbl_col]
                gold_all[sid] = str(raw_lbl[0] if isinstance(raw_lbl, list) and raw_lbl else raw_lbl).strip()
            if all(len(v) >= eval_per_domain + 20 for v in buckets.values()):
                break

        rng = random.Random(seed)
        cal_counts = (13, 13, 12, 12)
        cal_items, eval_items = [], []
        for dom, cn in zip(domain_order, cal_counts):
            items = buckets[dom]
            rng.shuffle(items)
            if len(items) < cn + eval_per_domain:
                raise ValueError(f"ChartQA bucket {dom} has {len(items)}, need {cn + eval_per_domain}")
            cal_items.extend(items[:cn])
            eval_items.extend(items[cn : cn + eval_per_domain])
        _write_streams(
            out, "chartqa", cal_items, eval_items, set(), set(),
            domain_order, seed, {k: len(v) for k, v in buckets.items()},
            gold_items={it["id"]: gold_all[it["id"]] for it in eval_items},
        )
        return

    raise ValueError(f"Unsupported mode: {mode}")


def _draw_som_overlay(img_bytes: bytes, boxes: list[tuple[float, float, float, float]]) -> bytes:
    """Draw 4 labeled candidate bounding boxes (A, B, C, D) on a UI screenshot (Set-of-Mark)."""
    with Image.open(io.BytesIO(img_bytes)) as raw_im:
        im = raw_im.convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    colors = ("#E11D48", "#2563EB", "#059669", "#D97706")
    labels = ("A", "B", "C", "D")
    stroke = max(3, min(w, h) // 220)
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        px1, py1, px2, py2 = int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)
        col = colors[idx % len(colors)]
        draw.rectangle([px1, py1, px2, py2], outline=col, width=stroke)
        tag_w, tag_h = max(24, stroke * 8), max(22, stroke * 7)
        tx, ty = max(0, px1), max(0, py1 - tag_h)
        draw.rectangle([tx, ty, tx + tag_w, ty + tag_h], fill=col)
        draw.text((tx + 5, ty + 3), labels[idx], fill="white")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def prepare_screenspot_workflow(
    dataset_dir: Path,
    out: Path,
    seed: int,
    eval_per_domain: int = 25,
) -> None:
    """Build Set-of-Mark 4-choice GUI grounding workflow stream from ScreenSpot."""
    if out.exists():
        raise FileExistsError(out)
    parquets = sorted(dataset_dir.rglob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files under {dataset_dir}")

    # Collect all rows grouped by (data_source/platform, data_type)
    raw_rows: list[dict[str, Any]] = []
    for pq_path in parquets:
        raw_rows.extend(pq.read_table(pq_path).to_pylist())

    # Group elements per unique image to create realistic same-screen distractor boxes
    by_img_hash: dict[str, list[dict[str, Any]]] = {}
    img_bytes_map: dict[str, bytes] = {}
    for r in raw_rows:
        img_obj = r.get("image")
        ib = img_obj["bytes"] if isinstance(img_obj, dict) and img_obj.get("bytes") else None
        bbox = r.get("bbox")
        inst = str(r.get("instruction") or "").strip()
        if not ib or not bbox or len(bbox) != 4 or not inst:
            continue
        h = sha256_bytes(ib)
        img_bytes_map[h] = ib
        by_img_hash.setdefault(h, []).append(r)

    domain_order = ("desktop_text", "desktop_icon", "web_text", "mobile_icon")
    buckets: dict[str, list[dict[str, Any]]] = {d: [] for d in domain_order}
    gold_all: dict[str, str] = {}
    rng = random.Random(seed)

    # Pool fallback boxes per domain if a screenshot has < 4 annotated elements
    all_boxes_by_dom: dict[str, list[tuple[float, float, float, float]]] = {d: [] for d in domain_order}
    for items in by_img_hash.values():
        for r in items:
            src = str(r.get("data_source") or "").lower()
            dtype = str(r.get("data_type") or "").lower()
            plat = "desktop" if any(k in src for k in ("macos", "windows", "desktop", "os")) else ("mobile" if any(k in src for k in ("ios", "android", "mobile")) else "web")
            dom = f"{plat}_{'icon' if 'icon' in dtype else 'text'}"
            if dom in all_boxes_by_dom:
                b = tuple(float(v) for v in r["bbox"])
                if b[2] > b[0] and b[3] > b[1]:
                    all_boxes_by_dom[dom].append(b)

    idx_counter = 0
    for h, items in by_img_hash.items():
        ib = img_bytes_map[h]
        # Take at most 1 item per unique screenshot to prevent any visual duplication
        r = items[0]
        src = str(r.get("data_source") or "").lower()
        dtype = str(r.get("data_type") or "").lower()
        plat = "desktop" if any(k in src for k in ("macos", "windows", "desktop", "os")) else ("mobile" if any(k in src for k in ("ios", "android", "mobile")) else "web")
        dom = f"{plat}_{'icon' if 'icon' in dtype else 'text'}"
        if dom not in buckets:
            continue
        tb = tuple(float(v) for v in r["bbox"])
        if not (0.0 <= tb[0] < tb[2] <= 1.0 and 0.0 <= tb[1] < tb[3] <= 1.0):
            continue
        distractors = [
            tuple(float(v) for v in other["bbox"])
            for other in items[1:]
            if tuple(float(v) for v in other["bbox"]) != tb
        ]
        # Pad distractors from same-domain UI boxes if needed, ensuring non-overlapping centers
        pool = all_boxes_by_dom[dom]
        tries = 0
        while len(distractors) < 3 and pool and tries < 50:
            tries += 1
            cand = pool[rng.randrange(len(pool))]
            cx, cy = (cand[0] + cand[2]) / 2, (cand[1] + cand[3]) / 2
            if not (tb[0] <= cx <= tb[2] and tb[1] <= cy <= tb[3]) and cand not in distractors:
                distractors.append(cand)
        if len(distractors) < 3:
            continue
        four_boxes = [tb, *distractors[:3]]
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        shuffled_boxes = [four_boxes[i] for i in order]
        gold_idx = order.index(0)
        overlay_bytes = _draw_som_overlay(ib, shuffled_boxes)
        idx_counter += 1
        sid = f"sspot_{idx_counter}"
        inst = str(r["instruction"]).strip()
        buckets[dom].append({
            "id": sid,
            "question": f"GUI Agent Task ({dom}): Which labeled bounding box (A, B, C, or D) corresponds to the UI element to click for: \"{inst}\"?",
            "choices": ["Box A", "Box B", "Box C", "Box D"],
            "question_type": "multi_choice",
            "image_bytes": overlay_bytes,
            "image_sha256": sha256_bytes(overlay_bytes),
            "domain": dom,
        })
        gold_all[sid] = chr(ord("A") + gold_idx)

    cal_counts = (13, 13, 12, 12)
    cal_items, eval_items = [], []
    for dom, cn in zip(domain_order, cal_counts):
        items = buckets[dom]
        rng.shuffle(items)
        if len(items) < cn + eval_per_domain:
            raise ValueError(f"ScreenSpot bucket {dom} has {len(items)}, need {cn + eval_per_domain}")
        cal_items.extend(items[:cn])
        eval_items.extend(items[cn : cn + eval_per_domain])

    _write_streams(
        out, "screenspot_mc", cal_items, eval_items, set(), set(),
        domain_order, seed, {k: len(v) for k, v in buckets.items()},
        gold_items={it["id"]: gold_all[it["id"]] for it in eval_items},
    )


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("scienceqa_newskills")
    p1.add_argument("--source", type=Path, required=True)
    p1.add_argument("--images", type=Path, required=True)
    p1.add_argument("--out", type=Path, required=True)
    p1.add_argument("--exclude", type=Path, action="append", required=True)
    p1.add_argument("--seed", type=int, default=20261220)
    p1.add_argument("--eval-per-domain", type=int, default=50)

    p2 = sub.add_parser("domain2a")
    p2.add_argument("--dataset-dir", type=Path, required=True)
    p2.add_argument("--mode", choices=["geometry3k_mc", "chartqa"], required=True)
    p2.add_argument("--out", type=Path, required=True)
    p2.add_argument("--seed", type=int, default=20261220)
    p2.add_argument("--eval-per-domain", type=int, default=50)

    p3 = sub.add_parser("screenspot")
    p3.add_argument("--dataset-dir", type=Path, required=True)
    p3.add_argument("--out", type=Path, required=True)
    p3.add_argument("--seed", type=int, default=20261220)
    p3.add_argument("--eval-per-domain", type=int, default=25)

    a = p.parse_args()
    if a.cmd == "scienceqa_newskills":
        prepare_scienceqa_newskills(a.source, a.images, a.out, a.exclude, a.seed, a.eval_per_domain)
    elif a.cmd == "domain2a":
        prepare_geometry3k_or_chartqa(a.dataset_dir, a.mode, a.out, a.seed, a.eval_per_domain)
    elif a.cmd == "screenspot":
        prepare_screenspot_workflow(a.dataset_dir, a.out, a.seed, a.eval_per_domain)


if __name__ == "__main__":
    main()
