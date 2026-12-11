#!/usr/bin/env python3
"""Offline paired scoring for ScienceQA Improvement 2 (decoupled evidence) vs v2, v1, and baseline."""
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
from scripts.audit_mm_smoke import audit as audit_direct
from scripts.audit_rule_memory import audit as audit_rules
from scripts.score_dev400 import sha
from scripts.score_rule_v2_scienceqa50 import SHARED_FIELDS

V3_STREAMS = (
    ("scienceqa_img_evidence_text_text_only", "scienceqa_img_evidence_text", "text_only"),
    ("scienceqa_img_evidence_image_text_text_only", "scienceqa_img_evidence_image_text", "text_only"),
    ("scienceqa_img_evidence_text_bounded_image", "scienceqa_img_evidence_text", "bounded_image"),
    ("scienceqa_img_evidence_image_text_bounded_image", "scienceqa_img_evidence_image_text", "bounded_image"),
)
V2_EVIDENCE_STREAMS = (
    "scienceqa_img_evidence_text",
    "scienceqa_img_evidence_image_text",
)


def gate(v3_root: Path, v2_root: Path, v1_root: Path, splits: Path, count: int = 50):
    if (v3_root / "exit-code").read_text(encoding="utf-8").strip() != "0":
        raise ValueError("v3 evaluation did not exit cleanly")
    manifest = json.loads((splits / "manifest.json").read_text(encoding="utf-8"))
    dev = manifest["splits"]["calibration"]
    ev = manifest["splits"]["evaluation"]
    if manifest.get("answer_values_extracted") is not False or dev["count"] != count or ev["count"] != count:
        raise ValueError("Invalid split manifest")
    for field in ("ids", "image_sha256"):
        if set(dev[field]) & set(ev[field]):
            raise ValueError(f"Development and evaluation overlap on {field}")

    audits = {}
    rows = {}
    manifests = {}

    base_dir = v1_root / "scienceqa_img_baseline"
    if (base_dir / "exit-code").read_text(encoding="utf-8").strip() != "0":
        raise ValueError("Baseline stream unsuccessful")
    base_run = base_dir / "run"
    audits["baseline"] = audit_direct(base_run, count)
    base_m = json.loads((base_run / "manifest.json").read_text(encoding="utf-8"))
    manifests["baseline"] = base_m
    rows["baseline"] = [json.loads(s) for s in (base_run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]

    for name in V2_EVIDENCE_STREAMS:
        for tag, parent in (("v1", v1_root), ("v2", v2_root)):
            key = f"{tag}:{name}"
            p = parent / name
            if (p / "exit-code").read_text(encoding="utf-8").strip() != "0":
                raise ValueError(f"Unsuccessful stream: {key}")
            run = p / "run"
            audits[key] = audit_rules(run, count)
            m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            if (
                m["labels_read"] is not False
                or m["ordered_ids"] != ev["ids"]
                or [x[0] for x in m["image_hashes"]] != ev["image_sha256"]
                or m["input_sha256"] != ev["inference_sha256"]
            ):
                raise ValueError(f"Evaluation input mismatch: {key}")
            for field in SHARED_FIELDS:
                if m.get(field) != base_m.get(field):
                    raise ValueError(f"Paired setting mismatch on {field}: {key}")
            manifests[key] = m
            rows[key] = [json.loads(s) for s in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]

    for name, _, expected_inj in V3_STREAMS:
        key = f"v3:{name}"
        p = v3_root / name
        if (p / "exit-code").read_text(encoding="utf-8").strip() != "0":
            raise ValueError(f"Unsuccessful stream: {key}")
        run = p / "run"
        audits[key] = audit_rules(run, count)
        m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        if (
            m["labels_read"] is not False
            or m["ordered_ids"] != ev["ids"]
            or [x[0] for x in m["image_hashes"]] != ev["image_sha256"]
            or m["input_sha256"] != ev["inference_sha256"]
        ):
            raise ValueError(f"Evaluation input mismatch: {key}")
        for field in SHARED_FIELDS:
            if m.get(field) != base_m.get(field):
                raise ValueError(f"Paired setting mismatch on {field}: {key}")
        if (
            m.get("rule_style") != "contrastive_v2"
            or m.get("rule_max_injected_per_kind") != 1
            or m.get("rule_verifier_style") != "method_transfer_v2"
            or m.get("rule_evidence_injection") != expected_inj
        ):
            raise ValueError(f"Unexpected v3 configuration: {key}")
        tf = v3_root / "thresholds" / f"{name}.json"
        th = load_frozen_threshold(tf)
        if sha(tf) != m["rule_threshold_sha256"] or th.value != m["rule_threshold"] or dict(th.identity) != m["rule_threshold_identity"]:
            raise ValueError(f"Frozen threshold mismatch: {key}")
        th.require_disjoint(["scienceqa_img:" + x for x in ev["ids"]])
        if set(th.development_ids) != {"scienceqa_img:" + x for x in dev["ids"]}:
            raise ValueError(f"Threshold dev split mismatch: {key}")
        manifests[key] = m
        rows[key] = [json.loads(s) for s in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]

    return manifest, rows, audits, manifests


def evaluate(v3_root: Path, v2_root: Path, v1_root: Path, splits: Path, source: Path, count: int = 50) -> dict:
    manifest, rows, audits, manifests = gate(v3_root, v2_root, v1_root, splits, count=count)
    source_sha = sha(source)
    if source_sha != manifest["source_sha256"]:
        raise ValueError("Pinned ScienceQA source hash differs")

    import pyarrow as pa
    import pyarrow.json as paj

    schema = pa.schema([("id", pa.string()), ("answer", pa.int64())])
    table = paj.read_json(source, parse_options=paj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore"))
    desired = set(manifest["splits"]["evaluation"]["ids"])
    truth = {}
    for item in table.to_pylist():
        qid = str(item["id"])
        if qid in desired:
            if qid in truth:
                raise ValueError("Duplicate target ID")
            if type(item["answer"]) is not int or not 0 <= item["answer"] < 26:
                raise ValueError("Invalid ScienceQA target")
            truth[qid] = chr(97 + item["answer"])
    if set(truth) != desired:
        raise ValueError("Missing evaluation targets")

    values = {}
    stats = {}
    for key, stream_rows in rows.items():
        values[key] = {arm: [] for arm in ARMS}
        if key == "baseline":
            raw_path = v1_root / "scienceqa_img_baseline/run/raw_calls.jsonl"
        else:
            tag, name = key.split(":", 1)
            parent = {"v1": v1_root, "v2": v2_root, "v3": v3_root}[tag]
            raw_path = parent / name / "run/raw_calls.jsonl"
        raw = [json.loads(s) for s in raw_path.read_text(encoding="utf-8").splitlines() if s.strip()]
        responses = [x["response"] for x in raw if "response" in x]
        for row in stream_rows:
            for arm in ARMS:
                full = row["arms"][arm]["final_answer"]
                answer = raw_final_answer(full) or extract_final_answer(full)
                answer = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", answer)
                values[key][arm].append(int(normalize_answer(answer, "scienceqa_img") == truth[row["sample_id"]]))
        written = dict(collections.Counter(r["kind"] for row in stream_rows for r in row["written_rules"]))
        stats[key] = {
            "actual_calls": len(raw),
            "failed_calls": len(raw) - len(responses),
            "input_tokens": sum(x["prompt_tokens"] for x in responses),
            "output_tokens": sum(x["completion_tokens"] for x in responses),
            "call_latency_seconds": sum(x["latency_seconds"] for x in responses),
            "written_rules": written,
        }

    means = {k: {arm: sum(v) / count for arm, v in arms.items()} for k, arms in values.items()}
    counts = {k: {arm: sum(v) for arm, v in arms.items()} for k, arms in values.items()}

    def contrast(x, y):
        diffs = [u - v for u, v in zip(x, y)]
        return {
            "mean_delta": sum(diffs) / len(diffs),
            "improved": sum(d > 0 for d in diffs),
            "worsened": sum(d < 0 for d in diffs),
            "unchanged": sum(d == 0 for d in diffs),
        }

    base_full = values["baseline"]["tf_ttcl_mm_direct"]
    v3_vs_v2 = {
        name: contrast(values[f"v3:{name}"]["tf_ttcl_mm_direct"], values[f"v2:{base_ev}"]["tf_ttcl_mm_direct"])
        for name, base_ev, _ in V3_STREAMS
    }
    v3_vs_v1 = {
        name: contrast(values[f"v3:{name}"]["tf_ttcl_mm_direct"], values[f"v1:{base_ev}"]["tf_ttcl_mm_direct"])
        for name, base_ev, _ in V3_STREAMS
    }
    v3_vs_baseline = {
        name: contrast(values[f"v3:{name}"]["tf_ttcl_mm_direct"], base_full)
        for name, _, _ in V3_STREAMS
    }
    v3_thresholds = {name: manifests[f"v3:{name}"]["rule_threshold"] for name, _, _ in V3_STREAMS}

    return {
        "status": "exploratory_v3_paired_after_label_free_audits",
        "n": count,
        "v3_thresholds": v3_thresholds,
        "mean_score": means,
        "correct_counts": counts,
        "paired_v3_vs_v2": v3_vs_v2,
        "paired_v3_vs_v1": v3_vs_v1,
        "paired_v3_vs_baseline": v3_vs_baseline,
        "resource_statistics": stats,
        "audits": audits,
        "source_sha256": source_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("v3-root", "v2-root", "v1-root", "splits", "source", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(args.v3_root, args.v2_root, args.v1_root, args.splits, args.source)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    summary = {k: v for k, v in result.items() if k != "audits"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
