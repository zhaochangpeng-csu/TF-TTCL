#!/usr/bin/env python3
"""Unified offline paired scorer for Improvement 3 (ACG-MM-TTCL) across ScienceQA, TextVQA, and MathVista MC."""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer, normalize_answer
from core.multimodal.rule_memory import load_frozen_threshold
from core.multimodal.tf_ttcl_direct_runner import ARMS, raw_final_answer
from scripts.audit_mathvista_mc import audit_closed, validate_selection
from scripts.audit_mm_smoke import audit as audit_direct
from scripts.audit_rule_memory import audit as audit_rules
from scripts.prepare_mathvista_freeform_smoke import SOURCE_SHA as MV_SOURCE_SHA
from scripts.score_dev400 import MMF_SHA256, load_mmf, sha
from scripts.score_mathvista_pair20 import OFFICIAL_REVISION, OFFICIAL_SHA, load_official_integer_functions

MODEL_PAIR_FIELDS = (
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
    "teacher_temperature",
    "student_temperature",
    "student_top_p",
    "embedding_device",
    "embedding_dtype",
    "labels_read",
)


def _load_stream(stream_dir: Path, dataset: str, count: int, is_baseline: bool):
    if (stream_dir / "exit-code").read_text(encoding="utf-8").strip() != "0":
        raise ValueError(f"Unsuccessful stream: {stream_dir}")
    run = stream_dir / "run"
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    rows = [json.loads(s) for s in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    if is_baseline:
        audit_rep = audit_closed(run, count) if dataset == "mathvista_mc" else audit_direct(run, count)
    else:
        audit_rep = audit_rules(run, count)
        if dataset == "mathvista_mc":
            for row in rows:
                for arm in ("vote_no_rewrite", "select_no_memory", "tf_ttcl_mm_direct"):
                    validate_selection(row["arms"][arm], row["choices"])
    return manifest, rows, audit_rep


def gate(v4_root: Path, baseline_dir: Path, splits: Path, dataset: str, stream_names: list[str], count: int = 50):
    if (v4_root / "exit-code").read_text(encoding="utf-8").strip() != "0":
        raise ValueError("v4 evaluation did not exit cleanly")
    split_manifest = json.loads((splits / "manifest.json").read_text(encoding="utf-8"))
    dev = split_manifest["splits"]["calibration"]
    ev = split_manifest["splits"]["evaluation"]
    if split_manifest.get("labels_read") is True or split_manifest.get("answer_values_extracted") is True:
        raise ValueError("Split manifest indicates label leakage")
    if dev["count"] != count or ev["count"] != count:
        raise ValueError("Unexpected split counts")
    for field in ("ids", "image_sha256"):
        if set(dev[field]) & set(ev[field]):
            raise ValueError(f"Split overlap on {field}")

    base_m, base_rows, base_audit = _load_stream(baseline_dir, dataset, count, is_baseline=True)
    manifests = {"baseline": base_m}
    rows_map = {"baseline": base_rows}
    audits = {"baseline": base_audit}

    for name in stream_names:
        m, rows, rep = _load_stream(v4_root / name, dataset, count, is_baseline=False)
        if (
            m["labels_read"] is not False
            or m["ordered_ids"] != ev["ids"]
            or [x[0] for x in m["image_hashes"]] != ev["image_sha256"]
            or m["input_sha256"] != ev["inference_sha256"]
        ):
            raise ValueError(f"Evaluation input mismatch: {name}")
        for field in MODEL_PAIR_FIELDS:
            if m.get(field) != base_m.get(field):
                raise ValueError(f"Paired model/input mismatch on {field}: {name}")
        tf = v4_root / "thresholds" / f"{name}.json"
        th = load_frozen_threshold(tf)
        if sha(tf) != m["rule_threshold_sha256"] or th.value != m["rule_threshold"] or dict(th.identity) != m["rule_threshold_identity"]:
            raise ValueError(f"Frozen threshold mismatch: {name}")
        th.require_disjoint([f"{dataset}:" + x for x in ev["ids"]])
        if set(th.development_ids) != {f"{dataset}:" + x for x in dev["ids"]}:
            raise ValueError(f"Threshold dev split mismatch: {name}")
        manifests[name] = m
        rows_map[name] = rows
        audits[name] = rep

    return split_manifest, manifests, rows_map, audits


def _score_dataset(dataset: str, split_manifest: dict, rows_map: dict, splits: Path, source: Path, mmf: Path | None, official: Path | None):
    desired = set(split_manifest["splits"]["evaluation"]["ids"])
    values = {k: {arm: [] for arm in ARMS} for k in rows_map}

    if dataset == "scienceqa_img":
        if sha(source) != split_manifest["source_sha256"]:
            raise ValueError("ScienceQA source hash mismatch")
        import pyarrow as pa
        import pyarrow.json as paj

        schema = pa.schema([("id", pa.string()), ("answer", pa.int64())])
        table = paj.read_json(source, parse_options=paj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore"))
        truth = {str(x["id"]): chr(97 + x["answer"]) for x in table.to_pylist() if str(x["id"]) in desired}
        if set(truth) != desired:
            raise ValueError("Missing ScienceQA targets")
        for key, stream_rows in rows_map.items():
            for row in stream_rows:
                for arm in ARMS:
                    full = row["arms"][arm]["final_answer"]
                    ans = raw_final_answer(full) or extract_final_answer(full)
                    ans = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", ans)
                    values[key][arm].append(float(normalize_answer(ans, "scienceqa_img") == truth[row["sample_id"]]))
    elif dataset == "textvqa":
        if sha(source) != split_manifest["expected_source_sha256"]:
            raise ValueError("TextVQA source hash mismatch")
        if mmf is None:
            raise ValueError("TextVQA requires --mmf")
        import pyarrow.parquet as pq

        table = pq.read_table(source, columns=["question_id", "answers"])
        truth = {str(r["question_id"]): r["answers"] for r in table.to_pylist() if str(r["question_id"]) in desired}
        if set(truth) != desired:
            raise ValueError("Missing TextVQA targets")
        evaluator = load_mmf(mmf)
        for key, stream_rows in rows_map.items():
            for row in stream_rows:
                for arm in ARMS:
                    full = row["arms"][arm]["final_answer"]
                    ans = raw_final_answer(full) or extract_final_answer(full)
                    ans = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", ans)
                    values[key][arm].append(float(evaluator.eval_pred_list([{"pred_answer": ans, "gt_answers": truth[row["sample_id"]]}])))
    elif dataset == "mathvista_mc":
        if sha(source) != MV_SOURCE_SHA:
            raise ValueError("MathVista source hash mismatch")
        if official is None:
            raise ValueError("MathVista requires --official")
        normalize, equal = load_official_integer_functions(official)
        import pyarrow.parquet as pq

        eval_ids = split_manifest["splits"]["evaluation"]["ids"]
        labels = pq.read_table(source, columns=["pid", "answer"], filters=[("pid", "in", eval_ids)]).to_pylist()
        targets = {str(x["pid"]): x["answer"] for x in labels}
        if set(targets) != desired:
            raise ValueError("Missing MathVista targets")
        inputs = [json.loads(line) for line in (splits / "evaluation/inference.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        for idx, inp in enumerate(inputs):
            sid = inp["id"]
            allowed = [chr(65 + i) for i in range(len(inp["choices"]))]
            for key, stream_rows in rows_map.items():
                row = stream_rows[idx]
                for arm in ARMS:
                    full = row["arms"][arm]["final_answer"]
                    letter = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", raw_final_answer(full)).strip().upper()
                    pred = normalize(letter, inp["choices"], "multi_choice", "text", None) if letter in allowed else None
                    values[key][arm].append(float(bool(equal(pred, targets[sid])) if pred is not None else False))
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["scienceqa_img", "textvqa", "mathvista_mc"], required=True)
    parser.add_argument("--v4-root", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--mmf", type=Path, default=None)
    parser.add_argument("--official", type=Path, default=None)
    parser.add_argument("--streams", nargs="+", required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    split_manifest, manifests, rows_map, audits = gate(args.v4_root, args.baseline_dir, args.splits, args.dataset, args.streams, count=args.count)
    values = _score_dataset(args.dataset, split_manifest, rows_map, args.splits, args.source, args.mmf, args.official)

    stats = {}
    for key, stream_rows in rows_map.items():
        raw_path = (args.baseline_dir if key == "baseline" else args.v4_root / key) / "run/raw_calls.jsonl"
        raw = [json.loads(s) for s in raw_path.read_text(encoding="utf-8").splitlines() if s.strip()]
        responses = [x["response"] for x in raw if "response" in x]
        written = dict(collections.Counter(r["kind"] for row in stream_rows for r in row["written_rules"]))
        stats[key] = {
            "actual_calls": len(raw),
            "failed_calls": len(raw) - len(responses),
            "input_tokens": sum(x["prompt_tokens"] for x in responses),
            "output_tokens": sum(x["completion_tokens"] for x in responses),
            "call_latency_seconds": sum(x["latency_seconds"] for x in responses),
            "written_rules": written,
        }

    means = {k: {arm: sum(v) / args.count for arm, v in arms.items()} for k, arms in values.items()}

    def contrast(x, y):
        diffs = [u - v for u, v in zip(x, y)]
        return {
            "mean_delta": sum(diffs) / len(diffs),
            "improved": sum(d > 1e-12 for d in diffs),
            "worsened": sum(d < -1e-12 for d in diffs),
            "unchanged": sum(abs(d) <= 1e-12 for d in diffs),
        }

    base_greedy = values["baseline"]["greedy"]
    base_vote = values["baseline"]["vote_no_rewrite"]
    base_full = values["baseline"]["tf_ttcl_mm_direct"]

    result = {
        "status": "exploratory_v4_paired_after_label_free_audits",
        "dataset": args.dataset,
        "n": args.count,
        "configs": {
            k: {
                "rewrite_mode": manifests[k].get("rewrite_mode"),
                "open_partition": manifests[k].get("open_partition"),
                "rule_store": manifests[k].get("rule_store"),
                "rule_query_mode": manifests[k].get("rule_query_mode"),
                "rule_threshold": manifests[k].get("rule_threshold"),
                "rule_inject_gate": manifests[k].get("rule_inject_gate"),
                "rule_min_positive_support": manifests[k].get("rule_min_positive_support"),
            }
            for k in args.streams
        },
        "mean_score": means,
        "paired_vs_greedy": {k: contrast(values[k]["tf_ttcl_mm_direct"], base_greedy) for k in args.streams},
        "paired_vs_vote": {k: contrast(values[k]["tf_ttcl_mm_direct"], base_vote) for k in args.streams},
        "paired_vs_baseline": {k: contrast(values[k]["tf_ttcl_mm_direct"], base_full) for k in args.streams},
        "paired_vs_own_nomem": {k: contrast(values[k]["tf_ttcl_mm_direct"], values[k]["select_no_memory"]) for k in args.streams},
        "resource_statistics": stats,
        "audits": audits,
    }
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    summary = {k: v for k, v in result.items() if k != "audits"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
