#!/usr/bin/env python3
"""Offline paired scoring for MathVista MC 50-item Tutor rewrite comparison vs baseline."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.tf_ttcl_direct_runner import ARMS, raw_final_answer
from scripts.audit_mathvista_mc import audit_closed
from scripts.audit_mathvista_mc_rewrite import REWRITE_MODES, audit_rewrite_stream
from scripts.prepare_mathvista_freeform_smoke import SOURCE_SHA, sha
from scripts.run_mm_direct import reject_labels
from scripts.score_mathvista_pair20 import OFFICIAL_REVISION, OFFICIAL_SHA, load_official_integer_functions

SHARED_CONFIG_FIELDS = (
    "dataset",
    "input_sha256",
    "model",
    "model_revision",
    "embedding_revision",
    "prompt_sha256",
    "context_limit",
    "seed",
    "candidate_max_tokens",
    "require_complete_candidates",
    "tutor_max_tokens",
    "rule_max_tokens",
    "rule_top_k_each",
    "teacher_temperature",
    "student_temperature",
    "student_top_p",
    "embedding_device",
    "embedding_dtype",
    "labels_read",
)


def _load_and_gate(
    root: Path,
    baseline: Path,
    data: Path,
    count: int = 50,
    modes: tuple[str, ...] = REWRITE_MODES,
    allow_partial_modes: bool = False,
    allow_seed_mismatch: bool = False,
):
    if not modes or any(m not in REWRITE_MODES for m in modes) or len(set(modes)) != len(modes):
        raise ValueError(f"Invalid rewrite modes selection: {modes!r}")
    if not allow_partial_modes:
        if tuple(modes) != REWRITE_MODES:
            raise ValueError("Partial mode scoring requires allow_partial_modes=True")
        if (root / "exit-code").read_text(encoding="utf-8").strip() != "0":
            raise ValueError("Rewrite experiment is not successfully completed")
    if (baseline / "exit-code").read_text(encoding="utf-8").strip() != "0":
        raise ValueError("Baseline experiment is not successfully completed")

    skipped_modes = {}
    for omitted in REWRITE_MODES:
        if omitted in modes:
            continue
        stream_dir = root / f"mathvista_mc_{omitted}"
        rc_path = stream_dir / "exit-code"
        m_path = stream_dir / "run/manifest.json"
        m_data = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else {}
        skipped_modes[omitted] = {
            "exit_code": rc_path.read_text(encoding="utf-8").strip() if rc_path.exists() else None,
            "status": m_data.get("status"),
            "processed": m_data.get("processed"),
            "scored": False,
        }

    data_manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    raw = (data / "inference.jsonl").read_bytes()
    if (
        data_manifest.get("count") != count
        or data_manifest.get("labels_read") is not False
        or hashlib.sha256(raw).hexdigest() != data_manifest.get("inference_sha256")
    ):
        raise ValueError("Input manifest provenance mismatch")
    inputs = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(inputs) != count:
        raise ValueError("Unexpected inference row count")
    for row in inputs:
        reject_labels(row)

    base_run = baseline / "run"
    base_audit = audit_closed(base_run, count)
    base_manifest = json.loads((base_run / "manifest.json").read_text(encoding="utf-8"))
    if base_manifest.get("rewrite_mode") != "baseline" or base_manifest.get("labels_read") is not False:
        raise ValueError("Invalid baseline manifest")
    if (
        base_manifest.get("input_sha256") != data_manifest["inference_sha256"]
        or base_manifest.get("ordered_ids") != data_manifest["ordered_ids"]
        or [x[0] for x in base_manifest.get("image_hashes", [])] != data_manifest["image_sha256"]
    ):
        raise ValueError("Baseline input provenance mismatch")

    audits = {"baseline": base_audit}
    manifests = {"baseline": base_manifest}
    rows_by_mode = {
        "baseline": [
            json.loads(line)
            for line in (base_run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    }
    rewrite_code_shas = set()

    for mode in modes:
        stream_dir = root / f"mathvista_mc_{mode}"
        if (stream_dir / "exit-code").read_text(encoding="utf-8").strip() != "0":
            raise ValueError(f"Stream mathvista_mc_{mode} did not exit cleanly")
        run_dir = stream_dir / "run"
        audits[mode] = audit_rewrite_stream(run_dir, count, expected_mode=mode)
        m = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        for field in SHARED_CONFIG_FIELDS:
            if field == "seed" and allow_seed_mismatch:
                continue
            if m.get(field) != base_manifest.get(field):
                raise ValueError(f"Config mismatch on {field} for mode {mode}")
        if m.get("ordered_ids") != base_manifest["ordered_ids"] or m.get("image_hashes") != base_manifest["image_hashes"]:
            raise ValueError(f"Sample pairing mismatch for mode {mode}")
        rewrite_code_shas.add(m.get("code_sha256"))
        manifests[mode] = m
        rows_by_mode[mode] = [
            json.loads(line)
            for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    if len(rewrite_code_shas) != 1:
        raise ValueError("Rewrite streams do not share identical code_sha256")

    return data_manifest, inputs, manifests, audits, rows_by_mode, skipped_modes


def _baseline_usage(baseline: Path, rows: list[dict]) -> dict:
    calls = [
        json.loads(line)
        for line in (baseline / "run/raw_calls.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    responses = [c["response"] for c in calls if "response" in c]
    return {
        "actual_calls": len(calls),
        "failed_calls": len(calls) - len(responses),
        "input_tokens": sum(r["prompt_tokens"] for r in responses),
        "output_tokens": sum(r["completion_tokens"] for r in responses),
        "call_latency_seconds": sum(r["latency_seconds"] for r in responses),
        "written_rules": dict(collections.Counter(r["kind"] for row in rows for r in row["written_rules"])),
    }


def evaluate(
    root: Path,
    baseline: Path,
    data: Path,
    source: Path,
    official: Path,
    count: int = 50,
    modes: tuple[str, ...] = REWRITE_MODES,
    allow_partial_modes: bool = False,
    allow_seed_mismatch: bool = False,
) -> dict:
    # Complete all label-free audits and pairing checks before reading any target data.
    data_manifest, inputs, manifests, audits, rows_by_mode, skipped_modes = _load_and_gate(
        root,
        baseline,
        data,
        count=count,
        modes=modes,
        allow_partial_modes=allow_partial_modes,
        allow_seed_mismatch=allow_seed_mismatch,
    )
    if data_manifest.get("source_sha256") != SOURCE_SHA or sha(source) != SOURCE_SHA:
        raise ValueError("Source parquet checksum mismatch")
    normalize, equal = load_official_integer_functions(official)

    import pyarrow.parquet as pq

    labels = pq.read_table(
        source,
        columns=["pid", "answer"],
        filters=[("pid", "in", data_manifest["ordered_ids"])],
    ).to_pylist()
    targets = {str(x["pid"]): x["answer"] for x in labels}
    if len(targets) != len(labels) or set(targets) != set(data_manifest["ordered_ids"]):
        raise ValueError("Targets do not match ordered input IDs")

    evaluated_modes = ("baseline",) + tuple(modes)
    values: dict[str, dict[str, list[int]]] = {m: {a: [] for a in ARMS} for m in evaluated_modes}
    unparsed: dict[str, dict[str, int]] = {m: {a: 0 for a in ARMS} for m in evaluated_modes}
    per_sample: list[dict] = []

    for idx, inp in enumerate(inputs):
        sid = inp["id"]
        target = targets[sid]
        if not isinstance(target, str):
            raise ValueError(f"Unexpected target type for sample {sid}")
        allowed = [chr(65 + i) for i in range(len(inp["choices"]))]
        sample_entry = {"sample_id": sid, "modes": {}}
        for mode in evaluated_modes:
            row = rows_by_mode[mode][idx]
            if row["sample_id"] != sid or row["choices"] != inp["choices"]:
                raise ValueError(f"Sample mismatch at index {idx} in mode {mode}")
            sample_entry["modes"][mode] = {}
            for arm in ARMS:
                full = row["arms"][arm]["final_answer"]
                letter = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", raw_final_answer(full)).strip().upper()
                # Strict option matching without fuzzy fallback.
                prediction = normalize(letter, inp["choices"], "multi_choice", "text", None) if letter in allowed else None
                if prediction is None:
                    unparsed[mode][arm] += 1
                correct = bool(equal(prediction, target)) if prediction is not None else False
                values[mode][arm].append(int(correct))
                sample_entry["modes"][mode][arm] = {
                    "extracted_option": letter,
                    "normalized": prediction,
                    "correct": correct,
                }
        per_sample.append(sample_entry)

    mean_accuracy = {m: {a: sum(values[m][a]) / count for a in ARMS} for m in evaluated_modes}
    correct_counts = {m: {a: sum(values[m][a]) for a in ARMS} for m in evaluated_modes}
    paired_vs_baseline = {}
    for mode in modes:
        paired_vs_baseline[mode] = {}
        for arm in ARMS:
            cur = values[mode][arm]
            base = values["baseline"][arm]
            paired_vs_baseline[mode][arm] = {
                "delta": (sum(cur) - sum(base)) / count,
                "improved_vs_baseline": sum(x > y for x, y in zip(cur, base)),
                "worse_vs_baseline": sum(x < y for x, y in zip(cur, base)),
                "same_vs_baseline": sum(x == y for x, y in zip(cur, base)),
            }

    full_vs_greedy = {}
    for mode in evaluated_modes:
        cur = values[mode]["tf_ttcl_mm_direct"]
        gr = values[mode]["greedy"]
        full_vs_greedy[mode] = {
            "delta": (sum(cur) - sum(gr)) / count,
            "improved_vs_greedy": sum(x > y for x, y in zip(cur, gr)),
            "worse_vs_greedy": sum(x < y for x, y in zip(cur, gr)),
            "same_vs_greedy": sum(x == y for x, y in zip(cur, gr)),
        }

    usage = {"baseline": _baseline_usage(baseline, rows_by_mode["baseline"])}
    rewrite_summaries = {}
    for mode in modes:
        usage[mode] = audits[mode]["stream_usage"]
        rewrite_summaries[mode] = audits[mode]["rewrite_summary"]

    return {
        "status": "exploratory_paired_after_label_free_audit",
        "samples": count,
        "evaluated_rewrite_modes": list(modes),
        "skipped_modes": skipped_modes,
        "mean_accuracy": mean_accuracy,
        "correct_counts": correct_counts,
        "paired_vs_baseline": paired_vs_baseline,
        "full_vs_greedy_within_stream": full_vs_greedy,
        "unparsed": unparsed,
        "usage": usage,
        "rewrite_summaries": rewrite_summaries,
        "seeds": {m: manifests[m]["seed"] for m in evaluated_modes},
        "code_sha256": {m: manifests[m]["code_sha256"] for m in evaluated_modes},
        "official_revision": OFFICIAL_REVISION,
        "official_scoring_source_sha256": OFFICIAL_SHA,
        "protocol": "Boxed option letter mapped by official normalization; malformed option counted wrong without fuzzy matching.",
        "limitations": (
            "Exploratory 2-5 option MathVista testmini subset; testmini answers were previously loaded into memory "
            "by an earlier scorer. Official GPT extractor not used. Frozen VLM semantic validation does not "
            "guarantee semantic preservation; recombined text+image fallbacks are not jointly re-verified."
        ),
        "audits": audits,
        "per_sample": per_sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "baseline", "data", "source", "official", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--modes", nargs="+", choices=REWRITE_MODES, default=list(REWRITE_MODES))
    parser.add_argument("--allow-partial-modes", action="store_true")
    parser.add_argument("--allow-seed-mismatch", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(
        args.root,
        args.baseline,
        args.data,
        args.source,
        args.official,
        count=args.count,
        modes=tuple(args.modes),
        allow_partial_modes=args.allow_partial_modes,
        allow_seed_mismatch=args.allow_seed_mismatch,
    )
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    summary = {k: v for k, v in result.items() if k not in ("per_sample", "audits")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
