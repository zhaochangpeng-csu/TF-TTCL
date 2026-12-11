#!/usr/bin/env python3
"""Offline paired scoring for MathVista MC Improvement 1+2 (v3) vs v1 and direct baseline."""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.rule_memory import load_frozen_threshold
from core.multimodal.tf_ttcl_direct_runner import ARMS, raw_final_answer
from scripts.audit_mathvista_mc import audit_closed, validate_selection
from scripts.audit_rule_memory import audit as audit_rules
from scripts.prepare_mathvista_freeform_smoke import SOURCE_SHA, sha
from scripts.score_mathvista_pair20 import OFFICIAL_REVISION, OFFICIAL_SHA, load_official_integer_functions
from scripts.score_rule_mathvista_mc50 import FIELDS

RULE_STREAMS = (
    "mathvista_mc_text_text",
    "mathvista_mc_text_image_text",
    "mathvista_mc_evidence_text",
    "mathvista_mc_evidence_image_text",
)


def gate(v3_root: Path, v1_root: Path, splits: Path, count: int = 50):
    if (v3_root / "exit-code").read_text(encoding="utf-8").strip() != "0":
        raise ValueError("v3 evaluation did not exit cleanly")
    manifest = json.loads((splits / "manifest.json").read_text(encoding="utf-8"))
    dev = manifest["splits"]["calibration"]
    ev = manifest["splits"]["evaluation"]
    if (
        manifest.get("labels_read") is not False
        or manifest.get("answer_values_extracted") is not False
        or dev["count"] != count
        or ev["count"] != count
    ):
        raise ValueError("Invalid split manifest")
    for field in ("ids", "image_sha256"):
        if set(dev[field]) & set(ev[field]):
            raise ValueError(f"Development and evaluation overlap on {field}")

    inputs = [json.loads(line) for line in (splits / "evaluation/inference.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    audits, rows, manifests = {}, {}, {}
    base_dir = v1_root / "mathvista_mc_baseline"
    if (base_dir / "exit-code").read_text(encoding="utf-8").strip() != "0":
        raise ValueError("Baseline stream unsuccessful")
    base_run = base_dir / "run"
    audits["baseline"] = audit_closed(base_run, count)
    base_m = json.loads((base_run / "manifest.json").read_text(encoding="utf-8"))
    manifests["baseline"] = base_m
    rows["baseline"] = [json.loads(s) for s in (base_run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]

    for name in RULE_STREAMS:
        for tag, parent in (("v1", v1_root), ("v3", v3_root)):
            key = f"{tag}:{name}"
            p = parent / name
            if (p / "exit-code").read_text(encoding="utf-8").strip() != "0":
                raise ValueError(f"Unsuccessful stream: {key}")
            run = p / "run"
            rule_audit = audit_rules(run, count)
            stream_rows = [json.loads(s) for s in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
            for row in stream_rows:
                for arm in ("vote_no_rewrite", "select_no_memory", "tf_ttcl_mm_direct"):
                    validate_selection(row["arms"][arm], row["choices"])
            audits[key] = rule_audit
            m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
            if (
                m["labels_read"] is not False
                or m["ordered_ids"] != ev["ids"]
                or [x[0] for x in m["image_hashes"]] != ev["image_sha256"]
                or m["input_sha256"] != ev["inference_sha256"]
            ):
                raise ValueError(f"Evaluation input mismatch: {key}")
            for field in FIELDS:
                if m.get(field) != base_m.get(field):
                    raise ValueError(f"Paired setting mismatch on {field}: {key}")
            if tag == "v3":
                expected_inj = "text_only" if "_evidence_" in name else "full"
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
                th.require_disjoint(["mathvista_mc:" + x for x in ev["ids"]])
                if set(th.development_ids) != {"mathvista_mc:" + x for x in dev["ids"]}:
                    raise ValueError(f"Threshold dev split mismatch: {key}")
            manifests[key] = m
            rows[key] = stream_rows
    return manifest, inputs, rows, audits, manifests


def evaluate(v3_root: Path, v1_root: Path, splits: Path, source: Path, official: Path, count: int = 50) -> dict:
    manifest, inputs, rows, audits, manifests = gate(v3_root, v1_root, splits, count=count)
    source_sha = sha(source)
    if source_sha != SOURCE_SHA:
        raise ValueError("Pinned MathVista source hash differs")
    normalize, equal = load_official_integer_functions(official)

    import pyarrow.parquet as pq

    eval_ids = manifest["splits"]["evaluation"]["ids"]
    labels = pq.read_table(source, columns=["pid", "answer"], filters=[("pid", "in", eval_ids)]).to_pylist()
    targets = {str(x["pid"]): x["answer"] for x in labels}
    if len(targets) != len(labels) or set(targets) != set(eval_ids):
        raise ValueError("Missing evaluation targets")

    values = {k: {arm: [] for arm in ARMS} for k in rows}
    unparsed = {k: {arm: 0 for arm in ARMS} for k in rows}
    stats = {}

    for idx, inp in enumerate(inputs):
        sid = inp["id"]
        target = targets[sid]
        allowed = [chr(65 + i) for i in range(len(inp["choices"]))]
        for key, stream_rows in rows.items():
            row = stream_rows[idx]
            if row["sample_id"] != sid or row["choices"] != inp["choices"]:
                raise ValueError(f"Sample mismatch at {idx} in {key}")
            for arm in ARMS:
                full = row["arms"][arm]["final_answer"]
                letter = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", raw_final_answer(full)).strip().upper()
                prediction = normalize(letter, inp["choices"], "multi_choice", "text", None) if letter in allowed else None
                if prediction is None:
                    unparsed[key][arm] += 1
                correct = bool(equal(prediction, target)) if prediction is not None else False
                values[key][arm].append(int(correct))

    for key, stream_rows in rows.items():
        if key == "baseline":
            raw_path = v1_root / "mathvista_mc_baseline/run/raw_calls.jsonl"
        else:
            tag, name = key.split(":", 1)
            raw_path = (v3_root if tag == "v3" else v1_root) / name / "run/raw_calls.jsonl"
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
    v3_vs_v1 = {name: contrast(values[f"v3:{name}"]["tf_ttcl_mm_direct"], values[f"v1:{name}"]["tf_ttcl_mm_direct"]) for name in RULE_STREAMS}
    v3_vs_baseline = {name: contrast(values[f"v3:{name}"]["tf_ttcl_mm_direct"], base_full) for name in RULE_STREAMS}
    v3_thresholds = {name: manifests[f"v3:{name}"]["rule_threshold"] for name in RULE_STREAMS}

    return {
        "status": "exploratory_v3_paired_after_label_free_audits",
        "n": count,
        "v3_thresholds": v3_thresholds,
        "mean_score": means,
        "correct_counts": counts,
        "unparsed": unparsed,
        "paired_v3_vs_v1": v3_vs_v1,
        "paired_v3_vs_baseline": v3_vs_baseline,
        "resource_statistics": stats,
        "audits": audits,
        "source_sha256": source_sha,
        "official_revision": OFFICIAL_REVISION,
        "official_sha256": OFFICIAL_SHA,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("v3-root", "v1-root", "splits", "source", "official", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(args.v3_root, args.v1_root, args.splits, args.source, args.official)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    summary = {k: v for k, v in result.items() if k != "audits"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
