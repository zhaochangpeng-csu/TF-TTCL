#!/usr/bin/env python3
"""GPT P1-E2: Orthogonal 2x2 Prompt & Format Factorization.

Holds the Teacher persona and visual-grounding wording IDENTICAL while orthogonally
toggling TWO factors across single-call greedy (T=0) inference:
  - Factor 1 (two_sentence_limit): ON ("Provide a concise explanation (at most 2 sentences)")
                                   vs OFF ("Reason step by step as needed")
  - Factor 2 (answer_format):      boxed ("put ONLY the exact final answer inside \\boxed{}")
                                   vs native_short ("state the concise final answer directly")

Also includes a 5th arm (`vanilla_free_boxed`: no Teacher persona, free step-by-step reasoning
+ \\boxed{}) to cleanly separate Teacher-role phrasing from length constraint and box format.

Strict label isolation (`labels_read=False`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import normalize_answer
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.image_ops import sha256_file
from core.multimodal.prompts import format_question
from core.multimodal.schema import SamplingConfig
from core.multimodal.tf_ttcl_direct_runner import (
    BOXED_OPEN_DATASETS,
    CLOSED_DATASETS,
    boxed_final_answer,
    normalize_boxed_open_answer,
    raw_final_answer,
)
from scripts.run_mm_direct import load_samples


def build_system_prompt(dataset: str, arm: str) -> str:
    is_chart = dataset in BOXED_OPEN_DATASETS
    target_desc = "exact short final answer (e.g., a number, percentage, or text label)" if is_chart else "single correct option letter"

    if arm == "vanilla_free_boxed":
        return f"Answer the visual question step by step, then put ONLY the {target_desc} inside \\boxed{{}}."

    base_persona = (
        "You are a careful multimodal Teacher answering a visual question directly from the image. "
        "Verify all visible labels, numbers, and visual details directly in the image."
    )
    if arm == "len2_boxed":
        return f"{base_persona} Provide a concise explanation (at most 2 sentences) and put ONLY the {target_desc} inside \\boxed{{}}."
    if arm == "free_boxed":
        return f"{base_persona} Reason step by step as needed and put ONLY the {target_desc} inside \\boxed{{}}."
    if arm == "len2_native":
        return f"{base_persona} Provide a concise explanation (at most 2 sentences) and end with the {target_desc} directly on the final line."
    if arm == "free_native":
        return f"{base_persona} Reason step by step as needed and end with the {target_desc} directly on the final line."
    raise ValueError(f"Unknown arm: {arm}")


ARMS = ("len2_boxed", "free_boxed", "len2_native", "free_native", "vanilla_free_boxed")


def stable_seed(sample_id: str, arm: str) -> int:
    return int.from_bytes(hashlib.sha256(f"ortho|{sample_id}".encode()).digest()[:4], "big") & 0x7FFFFFFF


def main() -> None:
    p = argparse.ArgumentParser(description="Orthogonal 2x2 prompt & format factorization (GPT P1-E2).")
    p.add_argument("--inference", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--url", required=True)
    p.add_argument("--vlm-name", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--max-tokens", type=int, default=int(os.environ.get("MM_TTCL_CANDIDATE_MAX_TOKENS", "3072")))
    a = p.parse_args()

    samples = load_samples(a.inference, a.images, a.dataset, a.count)
    backend = OpenAIVLMClient(a.url, a.vlm_name)
    if a.vlm_name not in [x.id for x in backend.client.models.list().data]:
        raise ValueError("Expected frozen VLM not served: " + a.vlm_name)

    a.output.mkdir(parents=True, exist_ok=True)
    for arm in a.arms:
        arm_dir = a.output / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        man_path = arm_dir / "manifest.json"
        if man_path.is_file() and '"completed"' in man_path.read_text(encoding="utf-8"):
            print(f"[SKIP] {arm}", flush=True)
            continue
        pred_path = arm_dir / "predictions.jsonl"
        done: set[str] = set()
        if pred_path.is_file():
            for line in pred_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    done.add(str(json.loads(line)["sample_id"]))
        sys_prompt = build_system_prompt(a.dataset, arm)
        pending = [(idx, sample) for idx, sample in enumerate(samples) if sample.sample_id not in done]

        def _eval_one(pair: tuple[int, Any]) -> dict[str, Any]:
            idx, sample = pair
            user = format_question(sample.question, sample.choices, sample.metadata)
            resp = None
            sampling = None
            for attempt in range(4):
                sampling = SamplingConfig(
                    temperature=0.0 if attempt == 0 else 0.7,
                    top_p=None if attempt == 0 else 0.9,
                    max_tokens=a.max_tokens,
                    seed=(stable_seed(sample.sample_id, arm) + 1_000_003 * attempt) & 0x7FFFFFFF,
                    request_logprobs=True,
                    presence_penalty=(1.0 if attempt == 1 else 1.5) if attempt > 0 else None,
                )
                resp = backend.generate(sys_prompt, user, sample.image_paths, sampling)
                if resp.finish_reason == "stop":
                    break
            assert resp is not None and sampling is not None
            raw_a = raw_final_answer(resp.content)
            plain_a = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", raw_a)
            if sample.dataset in BOXED_OPEN_DATASETS:
                strict_ans = normalize_boxed_open_answer(plain_a) if raw_a else ""
            else:
                strict_ans = normalize_answer(plain_a, sample.dataset, {**sample.metadata, "choices": sample.choices}) if raw_a else ""
                if sample.dataset in CLOSED_DATASETS and strict_ans not in {chr(97 + i) for i in range(len(sample.choices))}:
                    strict_ans = ""
            last_line = [ln.strip() for ln in resp.content.splitlines() if ln.strip()]
            fallback_raw = raw_a if raw_a else (last_line[-1] if last_line else resp.content.strip())
            return {
                "sample_index": idx,
                "sample_id": sample.sample_id,
                "dataset": sample.dataset,
                "arm": arm,
                "image_hashes": [sha256_file(p) for p in sample.image_paths],
                "answer": strict_ans,
                "final_answer": boxed_final_answer(resp.content) if raw_a else "",
                "fallback_last_line": fallback_raw,
                "raw_content": resp.content,
                "calls": [{"role": "teacher", "sampling": asdict(sampling), "response": asdict(resp)}],
                "usage": {
                    "calls": 1,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "latency_seconds": resp.latency_seconds,
                },
                "labels_read": False,
            }

        with ThreadPoolExecutor(max_workers=4) as ex:
            for done_i, row in enumerate(ex.map(_eval_one, pending), start=len(done) + 1):
                with pred_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                if done_i % 50 == 0 or done_i == len(samples):
                    print(json.dumps({"arm": arm, "done": done_i, "total": len(samples)}), flush=True)
        man = {"status": "completed", "arm": arm, "dataset": a.dataset, "model": a.vlm_name, "count": len(samples), "system_prompt": sys_prompt, "labels_read": False}
        man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
