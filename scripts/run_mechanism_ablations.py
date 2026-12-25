#!/usr/bin/env python3
"""Run lightweight mechanism ablations (Vanilla VLM, Prompt Only, Static Rules, Random Rules).

All four ablations share the exact same frozen VLM server, multimodal samples, seeds,
length-retry policy, and strict labels_read=False isolation as Auto-MM-TTCL:
  - vanilla_vlm:   1 greedy call, NO Teacher persona or CoT prompt (raw image + question + box format)
  - prompt_only:   Adaptive SC@10 (5 on unanimous, 10 on disagreement); view-2 adds a fixed generic visual checklist
  - static_rules:  Adaptive SC@10; view-2 adds fixed domain-level static positive/negative rules (no online updates)
  - random_rules:  Adaptive SC@10; view-2 injects uniformly random strictly-causal (j < t) historical rules
                   from a completed audited rules.sqlite (no semantic retrieval, no VLM verification)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import normalize_answer
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.image_ops import sha256_file
from core.multimodal.prompts import format_question
from core.multimodal.rule_runner import RuleMemoryRunner
from core.multimodal.schema import GenerationResponse, MultimodalSample, SamplingConfig
from core.multimodal.tf_ttcl_direct_runner import (
    BOXED_OPEN_DATASETS,
    CLOSED_DATASETS,
    STUDENT_SYSTEM,
    STUDENT_SYSTEM_CHARTQA,
    TEACHER_SYSTEM,
    TEACHER_SYSTEM_CHARTQA,
    boxed_final_answer,
    normalize_boxed_open_answer,
    raw_final_answer,
)
from core.multimodal.tf_ttcl_direct_selection import ScoredCandidate, select_closed
from scripts.run_mm_direct import load_samples

MODES = ("vanilla_vlm", "prompt_only", "static_rules", "random_rules")

VANILLA_SYSTEM_MC = "Answer the visual multiple-choice question. Put the single correct option letter inside \\boxed{}."
VANILLA_SYSTEM_CHARTQA = "Answer the chart question concisely. Put the exact short final answer inside \\boxed{}."

PROMPT_ONLY_SUFFIX = {
    "scienceqa_img": (
        "<VISUAL_CHECKLIST>\n"
        "Before choosing an option, carefully inspect every visual detail, label, count, arrow, or spatial "
        "relationship directly in the image, verify each candidate claim against the pixels, and avoid "
        "assumptions not directly supported by the diagram.\n"
        "</VISUAL_CHECKLIST>"
    ),
    "chartqa": (
        "<VISUAL_CHECKLIST>\n"
        "Before answering, read the exact chart title, axis labels, legend entries, and bar/line/slice values "
        "directly from the image, double-check every arithmetic step, and output ONLY the concise final "
        "number, percentage, or text label inside \\boxed{}.\n"
        "</VISUAL_CHECKLIST>"
    ),
    "screenspot_mc": (
        "<VISUAL_CHECKLIST>\n"
        "Before choosing an option, locate each Set-of-Mark letter tag on the screenshot, check the exact UI "
        "text, icon shape, and surrounding toolbar/menu context requested by the instruction, and verify the "
        "exact marker inside the target element.\n"
        "</VISUAL_CHECKLIST>"
    ),
    "visconv_mc": (
        "<VISUAL_CHECKLIST>\n"
        "Before choosing an option, carefully inspect every visual symbol, label, color, numeric value, "
        "and structural detail directly in the image, and verify all four options carefully.\n"
        "</VISUAL_CHECKLIST>"
    ),
}

STATIC_RULES_SUFFIX = {
    "scienceqa_img": (
        "<BEGIN_RULES>\nLEARNED RULES (static domain reference)\n"
        "[POSITIVE PATTERNS - What works well]\n"
        "- 适用条件：Comparing physical diagrams, magnetic forces, solution concentrations, or cardinal maps；"
        "规则：Count particles or compare magnet sizes and separation distances directly on the diagram, or "
        "locate both landmarks relative to the compass rose before comparing options.\n"
        "[NEGATIVE PATTERNS - What to avoid]\n"
        "- 适用条件：Visual science multiple-choice comparisons；"
        "规则：Avoid relying on memory or reversing closer/farther distance or north/south/east/west directions "
        "without checking the actual labels on the image.\n"
        "<END_RULES>"
    ),
    "chartqa": (
        "<BEGIN_RULES>\nLEARNED RULES (static domain reference)\n"
        "[POSITIVE PATTERNS - What works well]\n"
        "- 适用条件：Chart value lookup, extrema ranking, temporal trend, or arithmetic comparison；"
        "规则：Match the target category color in the legend to the exact bar/line/slice, verify the exact "
        "numeric label or y-axis scale, perform calculations explicitly, and place only the concise final "
        "answer inside \\boxed{}.\n"
        "[NEGATIVE PATTERNS - What to avoid]\n"
        "- 适用条件：Chart numerical and text extraction；"
        "规则：Avoid swapping adjacent bars or years, misreading percentage units, or writing full sentences "
        "inside \\boxed{}.\n"
        "<END_RULES>"
    ),
    "screenspot_mc": (
        "<BEGIN_RULES>\nLEARNED RULES (static domain reference)\n"
        "[POSITIVE PATTERNS - What works well]\n"
        "- 适用条件：Set-of-Mark GUI element grounding on desktop, web, or mobile screenshots；"
        "规则：Match the instruction's exact UI text or icon semantics to the bounding region containing the "
        "corresponding letter tag before choosing.\n"
        "[NEGATIVE PATTERNS - What to avoid]\n"
        "- 适用条件：GUI icon and button disambiguation；"
        "规则：Avoid selecting adjacent toolbar icons or header labels that do not match the requested action.\n"
        "<END_RULES>"
    ),
    "visconv_mc": (
        "<BEGIN_RULES>\nLEARNED RULES (static domain reference)\n"
        "[POSITIVE PATTERNS - What works well]\n"
        "- 适用条件：Visual chart, diagram, network, or panel comparison；"
        "规则：Inspect all visible symbols, colors, labels, and numeric values across all four options directly "
        "in the image before selecting.\n"
        "[NEGATIVE PATTERNS - What to avoid]\n"
        "- 适用条件：Visual multiple-choice inspection；"
        "规则：Avoid picking an option by a single superficial visual feature without verifying secondary details.\n"
        "<END_RULES>"
    ),
}


def load_causal_rules_sqlite(db_path: Path) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    with sqlite3.connect(str(db_path)) as conn:
        for kind in ("positive", "negative"):
            for (payload,) in conn.execute(f"SELECT payload FROM {kind} ORDER BY sample_index, rule_id"):
                obj = json.loads(payload)
                rules.append({
                    "rule_id": obj["rule_id"],
                    "kind": kind,
                    "sample_index": int(obj["sample_index"]),
                    "text": str(obj["text"]),
                })
    return rules


def format_random_rules(pos: dict[str, Any] | None, neg: dict[str, Any] | None) -> str:
    if not pos and not neg:
        return ""
    pos_txt = f"- {pos['text']}" if pos else "(none)"
    neg_txt = f"- {neg['text']}" if neg else "(none)"
    return (
        "<BEGIN_RULES>\nLEARNED RULES (randomly sampled causal history)\n"
        f"[POSITIVE PATTERNS - What works well]\n{pos_txt}\n"
        f"[NEGATIVE PATTERNS - What to avoid]\n{neg_txt}\n"
        "<END_RULES>"
    )


def call_candidate(
    backend: OpenAIVLMClient,
    role: str,
    sample: MultimodalSample,
    system: str,
    offset: int,
    index: int,
    sampled: bool,
    max_tokens: int,
    seed: int,
) -> tuple[ScoredCandidate, dict[str, Any]]:
    user = format_question(sample.question, sample.choices, sample.metadata)
    greedy_retry = os.environ.get("MM_TTCL_GREEDY_LENGTH_RETRY") == "1"
    max_retries = 4 if greedy_retry else (2 if sampled else 0)
    resp: GenerationResponse | None = None
    sampling_used: SamplingConfig | None = None
    for attempt in range(max_retries + 1):
        use_temp = 0.7 if (sampled or attempt > 0) else 0.0
        use_top_p = 0.9 if (sampled or attempt > 0) else None
        use_pp = (1.5 if attempt >= 2 else 1.0) if (greedy_retry and attempt > 0) else None
        sampling_used = SamplingConfig(
            temperature=use_temp,
            top_p=use_top_p,
            max_tokens=max_tokens,
            seed=seed + 100 * index + offset + (1_000_003 * attempt if attempt > 0 else 0),
            request_logprobs=True,
            presence_penalty=use_pp,
        )
        resp = backend.generate(system, user, sample.image_paths, sampling_used)
        if resp.finish_reason == "stop":
            break
        if not ((sampled or greedy_retry) and resp.finish_reason == "length" and attempt < max_retries):
            raise ValueError(f"Truncated candidate {role} on sample {index}: {resp.finish_reason}")
    assert resp is not None and sampling_used is not None
    raw_a = raw_final_answer(resp.content)
    plain_a = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", raw_a)
    if sample.dataset in BOXED_OPEN_DATASETS:
        ans = normalize_boxed_open_answer(plain_a) if raw_a else ""
    else:
        ans = normalize_answer(plain_a, sample.dataset, {**sample.metadata, "choices": sample.choices}) if raw_a else ""
        if sample.dataset in CLOSED_DATASETS and ans not in {chr(97 + i) for i in range(len(sample.choices))}:
            ans = ""
    if not ans:
        ans = f"__unparsed_{role}__"
    scored = ScoredCandidate.from_response(role, ans, resp)
    rec = {
        "role": role,
        "model": backend.model_name,
        "image_hashes": [sha256_file(p) for p in sample.image_paths],
        "sampling": asdict(sampling_used),
        "response": asdict(resp),
        "normalized_answer": ans,
        "ppl": scored.ppl,
    }
    return scored, rec


def usage_summary(calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "calls": len(calls),
        "prompt_tokens": sum(int(c["response"]["prompt_tokens"]) for c in calls),
        "completion_tokens": sum(int(c["response"]["completion_tokens"]) for c in calls),
        "latency_seconds": round(sum(float(c["response"]["latency_seconds"]) for c in calls), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run mechanism ablations (Vanilla, Prompt-Only, Static, Random Rules).")
    p.add_argument("--mode", choices=list(MODES), required=True)
    p.add_argument("--inference", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--vlm-name", required=True)
    p.add_argument("--dataset", choices=["scienceqa_img", "chartqa", "screenspot_mc", "visconv_mc"], required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--rules-sqlite", type=Path, default=None, help="Required for --mode random_rules")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    if a.mode == "random_rules" and (a.rules_sqlite is None or not a.rules_sqlite.is_file()):
        raise ValueError("--mode random_rules requires an existing --rules-sqlite")

    samples = load_samples(a.inference, a.images, a.dataset, a.count)
    backend = OpenAIVLMClient(a.url, a.vlm_name)
    if a.vlm_name not in [x.id for x in backend.client.models.list().data]:
        raise ValueError("Expected VLM not served: " + a.vlm_name)

    max_tokens = int(os.environ.get("MM_TTCL_CANDIDATE_MAX_TOKENS", "3072"))
    causal_pool = load_causal_rules_sqlite(a.rules_sqlite) if a.mode == "random_rules" else []

    a.output.mkdir(parents=True, exist_ok=True)
    pred_path = a.output / "predictions.jsonl"
    manifest_path = a.output / "manifest.json"

    done_rows = [json.loads(s) for s in pred_path.read_text().splitlines() if s.strip()] if pred_path.exists() else []
    start = len(done_rows)

    is_chart = a.dataset in BOXED_OPEN_DATASETS
    base_teacher = TEACHER_SYSTEM_CHARTQA if is_chart else TEACHER_SYSTEM
    base_student = STUDENT_SYSTEM_CHARTQA if is_chart else STUDENT_SYSTEM
    vanilla_sys = VANILLA_SYSTEM_CHARTQA if is_chart else VANILLA_SYSTEM_MC

    for idx in range(start, len(samples)):
        sample = samples[idx]
        sample.validate_images()
        injected_meta: list[dict[str, Any]] = []
        if a.mode == "vanilla_vlm":
            cand, call = call_candidate(backend, "teacher", sample, vanilla_sys, 0, idx, False, max_tokens, a.seed)
            calls = [call]
            final_ans = boxed_final_answer(cand.response.content) if raw_final_answer(cand.response.content) else ""
            ans = "" if cand.answer.startswith("__unparsed_") else cand.answer
            pool10_run = False
        else:
            t_cand, t_call = call_candidate(backend, "teacher", sample, base_teacher, 0, idx, False, max_tokens, a.seed)
            v1_cands = [t_cand]
            v1_calls = [t_call]
            for n in range(1, 5):
                sc, cl = call_candidate(backend, f"student_{n}", sample, base_student, n + 1, idx, True, max_tokens, a.seed)
                v1_cands.append(sc)
                v1_calls.append(cl)
            v1_sel = select_closed(v1_cands)
            if v1_sel.reason == "all_same_positive_rule":
                sel = v1_sel
                calls = v1_calls
                pool10_run = False
            else:
                pool10_run = True
                if a.mode == "prompt_only":
                    suffix = PROMPT_ONLY_SUFFIX[a.dataset]
                elif a.mode == "static_rules":
                    suffix = STATIC_RULES_SUFFIX[a.dataset]
                else:
                    # Strictly causal random rule selection from j < idx
                    elig_pos = [r for r in causal_pool if r["kind"] == "positive" and r["sample_index"] < idx]
                    elig_neg = [r for r in causal_pool if r["kind"] == "negative" and r["sample_index"] < idx]
                    rng = random.Random(20261224 + idx)
                    chosen_pos = rng.choice(elig_pos) if elig_pos else None
                    chosen_neg = rng.choice(elig_neg) if elig_neg else None
                    for r in (chosen_pos, chosen_neg):
                        if r is not None:
                            if r["sample_index"] >= idx:
                                raise ValueError("Causal violation in random_rules")
                            injected_meta.append(r)
                    suffix = format_random_rules(chosen_pos, chosen_neg)
                extra_sys = ("\n" + suffix) if suffix else ""
                v2_t, v2_tc = call_candidate(backend, "v2_teacher", sample, base_teacher + extra_sys, 50, idx, True, max_tokens, a.seed)
                v2_cands = [v2_t]
                v2_calls = [v2_tc]
                for n in range(1, 5):
                    c2, cl2 = call_candidate(backend, f"v2_student_{n}", sample, base_student + extra_sys, 50 + n, idx, True, max_tokens, a.seed)
                    v2_cands.append(c2)
                    v2_calls.append(cl2)
                sel = RuleMemoryRunner._select_pool10([*v1_cands, *v2_cands], sample.dataset)
                calls = [*v1_calls, *v2_calls]
            final_ans = boxed_final_answer(sel.positive.response.content) if raw_final_answer(sel.positive.response.content) else ""
            ans = "" if sel.positive.answer.startswith("__unparsed_") else sel.positive.answer

        row = {
            "sample_index": idx,
            "sample_id": sample.sample_id,
            "dataset": sample.dataset,
            "ablation_mode": a.mode,
            "pool10_run": pool10_run,
            "injected_random_rules": injected_meta,
            "answer": ans,
            "final_answer": final_ans,
            "calls": calls,
            "usage": usage_summary(calls),
            "labels_read": False,
        }
        with pred_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if (idx + 1) % 20 == 0 or idx + 1 == len(samples):
            print(json.dumps({"mode": a.mode, "done": idx + 1, "total": len(samples), "pool10": pool10_run}), flush=True)

    manifest = {
        "mode": a.mode,
        "dataset": a.dataset,
        "model": a.vlm_name,
        "count": len(samples),
        "status": "completed",
        "labels_read": False,
        "rules_sqlite": str(a.rules_sqlite) if a.rules_sqlite else None,
        "input_sha256": hashlib.sha256(a.inference.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
