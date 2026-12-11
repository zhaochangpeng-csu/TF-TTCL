#!/usr/bin/env python3
"""Score MathVista MC 50-item rule-memory evaluation only after all seven label-free audits pass."""
from __future__ import annotations

import argparse
import collections
import hashlib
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
from scripts.run_mm_direct import reject_labels
from scripts.score_mathvista_pair20 import OFFICIAL_REVISION, OFFICIAL_SHA, load_official_integer_functions

NAMES = (
    "mathvista_mc_text_text",
    "mathvista_mc_text_image_text",
    "mathvista_mc_evidence_text",
    "mathvista_mc_evidence_image_text",
    "mathvista_mc_ablate_threshold",
    "mathvista_mc_ablate_verifier",
    "mathvista_mc_baseline",
)

FIELDS = (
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
    "rewrite_mode",
    "open_partition",
    "embedding_device",
    "embedding_dtype",
    "labels_read",
)


def gate(root: Path, splits: Path, count: int = 50):
    if (root / "exit-code").read_text(encoding="utf-8").strip() != "0":
        raise ValueError("Not all seven evaluation streams completed cleanly")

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

    raw_eval = (splits / "evaluation/inference.jsonl").read_bytes()
    if hashlib.sha256(raw_eval).hexdigest() != ev["inference_sha256"]:
        raise ValueError("Evaluation inference file hash mismatch")
    inputs = [json.loads(line) for line in raw_eval.splitlines() if line.strip()]
    if len(inputs) != count:
        raise ValueError("Unexpected evaluation input count")
    for row in inputs:
        reject_labels(row)

    results = {}
    audits = {}
    runs = {}
    for name in NAMES:
        p = root / name
        if (p / "exit-code").read_text(encoding="utf-8").strip() != "0":
            raise ValueError(f"Unsuccessful stream: {name}")
        run = p / "run"
        m = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        rows = [json.loads(s) for s in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
        if name == "mathvista_mc_baseline":
            audits[name] = audit_closed(run, count)
        else:
            rule_audit = audit_rules(run, count)
            # Also recompute closed-task clustering & PPL selection across all selection arms.
            reasons: dict[str, int] = {}
            for row in rows:
                for arm in ("vote_no_rewrite", "select_no_memory", "tf_ttcl_mm_direct"):
                    choice = validate_selection(row["arms"][arm], row["choices"])
                    reasons[choice.reason] = reasons.get(choice.reason, 0) + 1
            rule_audit["selection_reasons_across_arms"] = reasons
            audits[name] = rule_audit

        if (
            m.get("dataset") != "mathvista_mc"
            or m.get("labels_read") is not False
            or m.get("ordered_ids") != ev["ids"]
            or [x[0] for x in m.get("image_hashes", [])] != ev["image_sha256"]
            or m.get("input_sha256") != ev["inference_sha256"]
        ):
            raise ValueError(f"Evaluation input provenance mismatch: {name}")

        if name != "mathvista_mc_baseline":
            if m.get("rule_phase") != "evaluation":
                raise ValueError(f"Unexpected experiment phase: {name}")
            if name.startswith("mathvista_mc_ablate_"):
                tname = "mathvista_mc_text_image_text"
                expect_store = "text"
                expect_query = "image_text"
                flags = (name != "mathvista_mc_ablate_threshold", name != "mathvista_mc_ablate_verifier")
            else:
                tname = name
                expect_store = m["rule_store"]
                expect_query = m["rule_query_mode"]
                flags = (True, True)
                if name != f"mathvista_mc_{expect_store}_{expect_query}":
                    raise ValueError(f"Rule configuration does not match name: {name}")
            tf = root / "thresholds" / f"{tname}.json"
            threshold = load_frozen_threshold(tf)
            if (
                sha(tf) != m["rule_threshold_sha256"]
                or threshold.value != m["rule_threshold"]
                or dict(threshold.identity) != m["rule_threshold_identity"]
            ):
                raise ValueError(f"Frozen threshold or identity differs: {name}")
            threshold.require_disjoint(["mathvista_mc:" + x for x in ev["ids"]])
            if set(threshold.development_ids) != {"mathvista_mc:" + x for x in dev["ids"]}:
                raise ValueError(f"Threshold development split differs: {name}")
            if (
                m["rule_store"] != expect_store
                or m["rule_query_mode"] != expect_query
                or (m["rule_use_threshold"], m["rule_use_verifier"]) != flags
            ):
                raise ValueError(f"Incorrect ablation configuration: {name}")

        runs[name] = m
        results[name] = rows

    baseline = runs["mathvista_mc_baseline"]
    for name in NAMES:
        if name == "mathvista_mc_baseline":
            continue
        for key in FIELDS:
            if runs[name].get(key) != baseline.get(key):
                raise ValueError(f"Paired setting mismatch on {key}: {name}")

    reference = runs["mathvista_mc_text_image_text"]
    shared = (
        "code_sha256",
        "rule_embedding_revision",
        "rule_embedding_code_revision",
        "rule_embedding_dtype",
        "rule_query_instruction",
        "context_budget_margin",
    )
    for name in NAMES:
        if name == "mathvista_mc_baseline":
            continue
        for key in shared:
            if runs[name].get(key) != reference.get(key):
                raise ValueError(f"Rule-source or multimodal embedding mismatch on {key}: {name}")

    return manifest, inputs, results, audits, runs


def evaluate(root: Path, splits: Path, source: Path, official: Path, count: int = 50) -> dict:
    # No target answers are opened before all seven streams pass label-free audits and pairing gates.
    manifest, inputs, rows_by_stream, audits, runs = gate(root, splits, count=count)
    if manifest.get("source_sha256") != SOURCE_SHA or sha(source) != SOURCE_SHA:
        raise ValueError("Source parquet checksum mismatch")
    normalize, equal = load_official_integer_functions(official)

    import pyarrow.parquet as pq

    eval_ids = manifest["splits"]["evaluation"]["ids"]
    labels = pq.read_table(source, columns=["pid", "answer"], filters=[("pid", "in", eval_ids)]).to_pylist()
    targets = {str(x["pid"]): x["answer"] for x in labels}
    if len(targets) != len(labels) or set(targets) != set(eval_ids):
        raise ValueError("Targets do not match evaluation IDs")

    values = {name: {arm: [] for arm in ARMS} for name in NAMES}
    unparsed = {name: {arm: 0 for arm in ARMS} for name in NAMES}
    stats = {}
    per_sample = []

    for idx, inp in enumerate(inputs):
        sid = inp["id"]
        target = targets[sid]
        if not isinstance(target, str):
            raise ValueError(f"Unexpected target type for {sid}")
        allowed = [chr(65 + i) for i in range(len(inp["choices"]))]
        entry = {"sample_id": sid, "streams": {}}
        for name in NAMES:
            row = rows_by_stream[name][idx]
            if row["sample_id"] != sid or row["choices"] != inp["choices"]:
                raise ValueError(f"Sample mismatch at {idx} in {name}")
            entry["streams"][name] = {}
            for arm in ARMS:
                full = row["arms"][arm]["final_answer"]
                letter = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", raw_final_answer(full)).strip().upper()
                prediction = normalize(letter, inp["choices"], "multi_choice", "text", None) if letter in allowed else None
                if prediction is None:
                    unparsed[name][arm] += 1
                correct = bool(equal(prediction, target)) if prediction is not None else False
                values[name][arm].append(int(correct))
                entry["streams"][name][arm] = {
                    "extracted_option": letter,
                    "normalized": prediction,
                    "correct": correct,
                }
        per_sample.append(entry)

    for name in NAMES:
        raw = [
            json.loads(s)
            for s in (root / name / "run/raw_calls.jsonl").read_text(encoding="utf-8").splitlines()
            if s.strip()
        ]
        responses = [x["response"] for x in raw if "response" in x]
        written_rules = dict(collections.Counter(r["kind"] for row in rows_by_stream[name] for r in row["written_rules"]))
        stats[name] = {
            "actual_calls": len(raw),
            "failed_calls": len(raw) - len(responses),
            "input_tokens": sum(x["prompt_tokens"] for x in responses),
            "output_tokens": sum(x["completion_tokens"] for x in responses),
            "call_latency_seconds": sum(x["latency_seconds"] for x in responses),
            "written_rules": written_rules,
        }

    means = {name: {arm: sum(vals) / count for arm, vals in arms.items()} for name, arms in values.items()}
    correct_counts = {name: {arm: sum(vals) for arm, vals in arms.items()} for name, arms in values.items()}

    def contrast(x: list[int], y: list[int]) -> dict:
        diffs = [u - v for u, v in zip(x, y)]
        return {
            "mean_delta": sum(diffs) / len(diffs),
            "improved": sum(d > 0 for d in diffs),
            "worsened": sum(d < 0 for d in diffs),
            "unchanged": sum(d == 0 for d in diffs),
        }

    ref_base = values["mathvista_mc_baseline"]["tf_ttcl_mm_direct"]
    ref_ablation = values["mathvista_mc_text_image_text"]["tf_ttcl_mm_direct"]
    paired_vs_baseline = {
        name: contrast(values[name]["tf_ttcl_mm_direct"], ref_base)
        for name in NAMES
        if name != "mathvista_mc_baseline"
    }
    paired_ablation = {
        name: contrast(values[name]["tf_ttcl_mm_direct"], ref_ablation)
        for name in ("mathvista_mc_ablate_threshold", "mathvista_mc_ablate_verifier")
    }
    full_vs_greedy = {
        name: contrast(values[name]["tf_ttcl_mm_direct"], values[name]["greedy"])
        for name in NAMES
    }

    thresholds = {
        name: runs[name]["rule_threshold"]
        for name in NAMES
        if name != "mathvista_mc_baseline"
    }

    return {
        "status": "exploratory_after_all_seven_label_free_audits",
        "n": count,
        "thresholds": thresholds,
        "mean_score": means,
        "correct_counts": correct_counts,
        "paired_full_vs_direct_baseline": paired_vs_baseline,
        "paired_ablation_vs_text_image_text": paired_ablation,
        "full_vs_greedy_within_stream": full_vs_greedy,
        "unparsed": unparsed,
        "resource_statistics": stats,
        "audits": audits,
        "official_revision": OFFICIAL_REVISION,
        "official_scoring_source_sha256": OFFICIAL_SHA,
        "source_sha256": SOURCE_SHA,
        "protocol": "Boxed option letter mapped by official normalization; malformed option counted wrong without fuzzy matching.",
        "limitations": (
            "Exploratory 2-5 option MathVista testmini subset; testmini answers were previously loaded into memory "
            "by an earlier scorer. Official GPT extractor not used. Frozen thresholds fit VLM applicability judgments, "
            "not gold accuracy."
        ),
        "per_sample": per_sample,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "splits", "source", "official", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(args.root, args.splits, args.source, args.official, count=args.count)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    summary = {k: v for k, v in result.items() if k not in ("per_sample", "audits")}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
