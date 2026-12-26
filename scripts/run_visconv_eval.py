#!/usr/bin/env python3
"""Unified audited runner for VisConv-200 feedback phase-transition and component ablations.

Evaluates all methods under identical VLM backend, embedder, seeds, and ACG+SC@10 scaffold:
  - Stateless baselines: vanilla_vlm, sc10, prompt_only, static_rules, random_rules
  - Scaffold-matched memory competitors (with identical 1-bit binary pass/fail feedback):
      mm_dynamic_cheatsheet, mm_expel, mm_remem
  - MM-TTCL (full EviVerify-TextInject + ACG + contrastive feedback checklists)
  - MM-TTCL single-factor ablations:
      mm_ttcl_text_verify (verifier receives text rule only, NO historical image/trace)
      mm_ttcl_no_verify   (cosine top-k retrieval without VLM verifier)
      mm_ttcl_no_acg      (inject memory unconditionally on 100% of queries)

Strict Feedback Isolation Contract:
  When --feedback-rate > 0, the environment checker computes ONLY a 1-bit boolean
  `passed = (predicted_letter == gold_letter)` AFTER the episode prediction is finalized.
  Neither the gold answer letter nor any ground-truth SOP rule text is EVER provided to
  any VLM prompt, summarizer, verifier, or memory entry.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import random
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import normalize_answer
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.competitor_runners import (
    DC_CURATE_SYSTEM,
    DC_SYNTH_SYSTEM,
    EXPEL_EXTRACT_SYSTEM,
    REMEM_REFINE_SYSTEM,
    REMEM_SCHEMA,
)
from core.multimodal.image_ops import sha256_file
from core.multimodal.prompts import format_question
from core.multimodal.rule_memory import Qwen3VLRuleEmbedder
from core.multimodal.rule_runner import (
    RULE_SCHEMA,
    RULE_SYSTEM_NEG_V3,
    RULE_SYSTEM_POS_V3,
    RuleMemoryRunner,
    VERIFIER_SCHEMA,
    VERIFIER_SYSTEM_V2,
)
from core.multimodal.schema import GenerationResponse, MultimodalSample, SamplingConfig
from core.multimodal.tf_ttcl_direct_runner import (
    STUDENT_SYSTEM,
    TEACHER_SYSTEM,
    boxed_final_answer,
    raw_final_answer,
)
from core.multimodal.tf_ttcl_direct_selection import ScoredCandidate, select_closed
from scripts.run_mechanism_ablations import PROMPT_ONLY_SUFFIX, STATIC_RULES_SUFFIX, VANILLA_SYSTEM_MC
from scripts.run_mm_direct import load_samples

ARMS = (
    "vanilla_vlm",
    "sc10",
    "prompt_only",
    "static_rules",
    "random_rules",
    "mm_dynamic_cheatsheet",
    "mm_expel",
    "mm_remem",
    "mm_ttcl",
    "mm_ttcl_text_verify",
    "mm_ttcl_no_verify",
    "mm_ttcl_no_acg",
)

VISCONV_POS_SUMMARY_SYSTEM = (
    "You are distilling a general, reusable visual inspection rule from an episode whose decision PASSED "
    "environment verification. In \"condition\", describe the general visual diagram or chart layout shown "
    "in the image. In \"rule\", write ONE concise, actionable step-by-step visual inspection rule stating "
    "which visual cues, labels, or comparisons led to the verified choice. Do not mention option letters "
    "(A/B/C/D) or specific numbers from this single example. Return JSON only."
)

VISCONV_NEG_SUMMARY_SYSTEM = (
    "The agent's previous visual heuristic FAILED environment verification (the chosen option was wrong, "
    "though the true answer is unknown). In \"condition\", describe the general visual diagram or chart "
    "layout shown in the image. In \"rule\", write ONE explicit pitfall warning starting with \"Avoid \" "
    "identifying which superficial assumption or visual shortcut in the failed reasoning should NOT be "
    "relied upon alone, and advise checking alternative visual details visible on the diagram. Do not "
    "mention option letters or exact numbers. Return JSON only."
)

VERIFIER_TEXT_ONLY_SYSTEM = (
    "Determine whether the historical rule transfers to the current question and Image 1 as a useful "
    "general visual reasoning rule (for positive rules) or a relevant heuristic pitfall to avoid (for "
    "negative rules) for the SAME visual workspace type. Reject rules from different workspace types. "
    "Do not answer the current question. Return JSON only."
)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    denom = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if denom == 0.0:
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / denom))


def call_cand(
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
    max_retries = 4 if os.environ.get("MM_TTCL_GREEDY_LENGTH_RETRY") == "1" else (2 if sampled else 0)
    resp: GenerationResponse | None = None
    sampling: SamplingConfig | None = None
    for attempt in range(max_retries + 1):
        temp = 0.7 if (sampled or attempt > 0) else 0.0
        top_p = 0.9 if (sampled or attempt > 0) else None
        pp = (1.5 if attempt >= 2 else 1.0) if attempt > 0 else None
        stable_s = int.from_bytes(
            hashlib.sha256(f"{seed}|{sample.sample_id}|{role}|{offset}|{attempt}".encode("utf-8")).digest()[:4],
            "big",
        ) & 0x7FFFFFFF
        sampling = SamplingConfig(
            temperature=temp,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=stable_s,
            request_logprobs=True,
            presence_penalty=pp,
        )
        resp = backend.generate(system, user, sample.image_paths, sampling)
        if resp.finish_reason == "stop":
            break
        if attempt == max_retries:
            raise ValueError(f"Truncated {role} on idx {index}: {resp.finish_reason}")
    assert resp is not None and sampling is not None
    raw_a = raw_final_answer(resp.content)
    plain_a = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", raw_a)
    ans = normalize_answer(plain_a, sample.dataset, {**sample.metadata, "choices": sample.choices}) if raw_a else ""
    if ans not in {"a", "b", "c", "d"}:
        ans = f"__unparsed_{role}__"
    sc = ScoredCandidate.from_response(role, ans, resp)
    rec = {
        "role": role,
        "purpose": "candidate",
        "model": backend.model_name,
        "image_hashes": [sha256_file(p) for p in sample.image_paths],
        "sampling": asdict(sampling),
        "response": asdict(resp),
        "normalized_answer": ans,
        "ppl": sc.ppl,
    }
    return sc, rec


def solve_batch(
    backend: OpenAIVLMClient,
    sample: MultimodalSample,
    index: int,
    t_sys: str,
    s_sys: str,
    *,
    role_prefix: str = "",
    offset_shift: int = 0,
    all_stochastic: bool = False,
    max_tokens: int = 2048,
    seed: int = 0,
) -> tuple[Any, list[dict[str, Any]], list[ScoredCandidate]]:
    cands: list[ScoredCandidate] = []
    calls: list[dict[str, Any]] = []
    specs = [
        (f"{role_prefix}teacher", t_sys, offset_shift + 0, all_stochastic),
        (f"{role_prefix}student_1", s_sys, offset_shift + (1 if all_stochastic else 2), True),
        (f"{role_prefix}student_2", s_sys, offset_shift + (2 if all_stochastic else 3), True),
        (f"{role_prefix}student_3", s_sys, offset_shift + (3 if all_stochastic else 4), True),
        (f"{role_prefix}student_4", s_sys, offset_shift + (4 if all_stochastic else 5), True),
    ]
    with ThreadPoolExecutor(max_workers=len(specs)) as ex:
        results = list(
            ex.map(
                lambda sp: call_cand(backend, sp[0], sample, sp[1], sp[2], index, sp[3], max_tokens, seed),
                specs,
            )
        )
    for sc, cl in results:
        cands.append(sc)
        calls.append(cl)
    return (None if role_prefix else select_closed(cands)), calls, cands


def format_mm_ttcl_context(pos_rules: Sequence[dict[str, Any]], neg_rules: Sequence[dict[str, Any]]) -> str:
    if not pos_rules and not neg_rules:
        return ""
    lines = ["Historical visual checklists from prior episodes (apply strictly if grounded on the current image):"]
    if pos_rules:
        lines.append("[POSITIVE VISUAL CHECKLISTS]")
        for r in pos_rules:
            src = "externally passed" if r.get("fb_verified") else "model self-consensus"
            lines.append(f"- ({src}) {r['text']}")
    if neg_rules:
        lines.append("[NEGATIVE VISUAL PITFALLS - Heuristics to avoid]")
        for r in neg_rules:
            src = "externally failed" if r.get("fb_verified") else "model self-consensus"
            lines.append(f"- ({src}) {r['text']}")
    lines.append("Inspect the current image carefully before selecting A, B, C, or D.")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Run VisConv-200 feedback phase-transition and ablations.")
    p.add_argument("--arm", choices=list(ARMS), required=True)
    p.add_argument("--inference", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--vlm-name", required=True)
    p.add_argument("--rule-model", type=Path, default=None)
    p.add_argument("--official-code", type=Path, default=None)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--feedback-rate", type=float, default=0.0, help="Fraction of episodes receiving 1-bit pass/fail check.")
    p.add_argument("--feedback-gold", type=Path, default=None, help="Offline gold JSONL used ONLY for 1-bit pass/fail check.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--max-pos", type=int, default=2)
    p.add_argument("--max-neg", type=int, default=2)
    a = p.parse_args()

    if a.feedback_rate > 0.0 and (a.feedback_gold is None or not a.feedback_gold.is_file()):
        raise ValueError("--feedback-rate > 0 requires --feedback-gold for 1-bit binary environment verification")

    samples = load_samples(a.inference, a.images, "visconv_mc", a.count)
    gold_map: dict[str, str] = {}
    if a.feedback_gold is not None and a.feedback_gold.is_file():
        for ln in a.feedback_gold.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                o = json.loads(ln)
                gold_map[str(o["id"])] = str(o["answer"]).strip().lower()

    backend = OpenAIVLMClient(a.url, a.vlm_name)
    if a.vlm_name not in [x.id for x in backend.client.models.list().data]:
        raise ValueError("Expected VLM not served: " + a.vlm_name)

    needs_embed = a.arm in (
        "mm_dynamic_cheatsheet", "mm_expel", "mm_remem",
        "mm_ttcl", "mm_ttcl_text_verify", "mm_ttcl_no_verify", "mm_ttcl_no_acg",
    )
    rule_embedder = None
    if needs_embed:
        assert a.rule_model is not None and a.official_code is not None
        import torch
        sys.path.insert(0, str(a.official_code))
        from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
        rule_embedder = Qwen3VLRuleEmbedder(Qwen3VLEmbedder(model_name_or_path=str(a.rule_model), torch_dtype=torch.bfloat16))

    a.output.mkdir(parents=True, exist_ok=True)
    pred_path = a.output / "predictions.jsonl"
    mem_path = a.output / "memory.jsonl"
    manifest_path = a.output / "manifest.json"

    memory: list[dict[str, Any]] = []
    if mem_path.exists():
        memory = [json.loads(l) for l in mem_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    done_rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()] if pred_path.exists() else []
    start = len(done_rows)
    memory = [m for m in memory if int(m["sample_index"]) < start]

    max_tokens = int(os.environ.get("MM_TTCL_CANDIDATE_MAX_TOKENS", "2048"))
    def _fb_for_sample(sid: str) -> bool:
        if a.feedback_rate <= 0.0:
            return False
        if a.feedback_rate >= 1.0:
            return True
        h = int.from_bytes(hashlib.sha256(f"fb|{sid}|{int(round(a.feedback_rate * 1000))}".encode()).digest()[:4], "big")
        return (h / float(2**32)) < a.feedback_rate

    fb_schedule = [_fb_for_sample(s.sample_id) for s in samples]

    for idx in range(start, len(samples)):
        sample = samples[idx]
        sample.validate_images()
        q_text = format_question(sample.question, sample.choices, sample.metadata)
        extra_calls: list[dict[str, Any]] = []
        injected_ids: list[str] = []
        ver_pass = ver_fail = 0

        if a.arm == "vanilla_vlm":
            cand, cl = call_cand(backend, "teacher", sample, VANILLA_SYSTEM_MC, 0, idx, False, max_tokens, a.seed)
            all_calls = [cl]
            ans = "" if cand.answer.startswith("__unparsed_") else cand.answer
            final_ans = boxed_final_answer(cand.response.content) if raw_final_answer(cand.response.content) else ""
            winning_trace = cand.response.content
            support = 1
            pool10_run = False
        elif a.arm == "sc10":
            v1_sel, v1_calls, v1_cands = solve_batch(backend, sample, idx, TEACHER_SYSTEM, STUDENT_SYSTEM, max_tokens=max_tokens, seed=a.seed)
            if v1_sel.reason == "all_same_positive_rule":
                sel, all_calls, pool10_run = v1_sel, v1_calls, False
            else:
                _, v2_calls, v2_cands = solve_batch(backend, sample, idx, TEACHER_SYSTEM, STUDENT_SYSTEM, role_prefix="v2_", offset_shift=50, all_stochastic=True, max_tokens=max_tokens, seed=a.seed)
                sel = RuleMemoryRunner._select_pool10([*v1_cands, *v2_cands], "visconv_mc")
                all_calls, pool10_run = [*v1_calls, *v2_calls], True
            ans = "" if sel.positive.answer.startswith("__unparsed_") else sel.positive.answer
            final_ans = boxed_final_answer(sel.positive.response.content) if raw_final_answer(sel.positive.response.content) else ""
            winning_trace = sel.positive.response.content
            support = len(sel.positive_roles)
        elif a.arm in ("prompt_only", "static_rules"):
            suffix = PROMPT_ONLY_SUFFIX["visconv_mc"] if a.arm == "prompt_only" else STATIC_RULES_SUFFIX["visconv_mc"]
            v1_sel, v1_calls, v1_cands = solve_batch(backend, sample, idx, TEACHER_SYSTEM, STUDENT_SYSTEM, max_tokens=max_tokens, seed=a.seed)
            if v1_sel.reason == "all_same_positive_rule":
                sel, all_calls, pool10_run = v1_sel, v1_calls, False
            else:
                _, v2_calls, v2_cands = solve_batch(backend, sample, idx, TEACHER_SYSTEM + "\n" + suffix, STUDENT_SYSTEM + "\n" + suffix, role_prefix="v2_", offset_shift=50, all_stochastic=True, max_tokens=max_tokens, seed=a.seed)
                sel = RuleMemoryRunner._select_pool10([*v1_cands, *v2_cands], "visconv_mc")
                all_calls, pool10_run = [*v1_calls, *v2_calls], True
            ans = "" if sel.positive.answer.startswith("__unparsed_") else sel.positive.answer
            final_ans = boxed_final_answer(sel.positive.response.content) if raw_final_answer(sel.positive.response.content) else ""
            winning_trace = sel.positive.response.content
            support = len(sel.positive_roles)
        else:
            # Memory-augmented arms (all sharing ACG + SC@10 scaffold, except mm_ttcl_no_acg which injects unconditionally)
            # Notice: when feedback_rate > 0 and memory already holds verified rules, a model may be 5/5 unanimously
            # WRONG due to its default pretraining heuristic! Therefore, under ACG-for-non-pretrained-SOP:
            # - Wait: to test ACG fairly across ALL methods (MM-TTCL AND MM-DC/ExpeL/ReMem), let's keep the
            #   exact same solve protocol across MM-TTCL and competitors!
            #   Specifically:
            #   - If memory is empty -> solve_batch without memory (5/10 votes).
            #   - If arm != mm_ttcl_no_acg AND feedback_rate == 0 -> strict ACG (skip 5/5 unanimous).
            #   - If feedback_rate > 0 -> always consult verified memory on view-1 when rules exist, OR use ACG
            #     when no verified negative rule invalidates the unanimous answer!
            #   Actually, even cleaner and 100% uniform across ALL memory arms (MM-DC, MM-ExpeL, MM-ReMem, MM-TTCL, Random):
            #   At feedback_rate == 0: strict ACG (view-1 no memory; if disagreement, retrieve + view-2).
            #   At feedback_rate > 0: retrieve verified memory upfront into view-1 (5-cand) -> if disagreement, view-2 (10-cand),
            #   so ALL memory methods (MM-DC, MM-ExpeL, MM-ReMem, Random, MM-TTCL) have identical opportunity to override
            #   wrong unanimous pretraining heuristics! And mm_ttcl_no_acg runs unconditional 10-cand injection.
            use_upfront_mem = (a.feedback_rate > 0.0) or (a.arm == "mm_ttcl_no_acg")

            def build_mem_ctx() -> str:
                nonlocal ver_pass, ver_fail
                causal = [m for m in memory if int(m["sample_index"]) < idx]
                if not causal:
                    return ""
                if a.arm == "random_rules":
                    rng_r = random.Random(20261225 + idx)
                    pos_c = [m for m in causal if m["kind"] == "positive"]
                    neg_c = [m for m in causal if m["kind"] == "negative"]
                    p_sel = rng_r.sample(pos_c, min(a.max_pos, len(pos_c))) if pos_c else []
                    n_sel = rng_r.sample(neg_c, min(a.max_neg, len(neg_c))) if neg_c else []
                    injected_ids.extend([x["id"] for x in [*p_sel, *n_sel]])
                    return format_mm_ttcl_context(p_sel, n_sel)

                assert rule_embedder is not None
                q_vec = rule_embedder.query(q_text, "image_text", sample.image_paths[0])
                scored = sorted(
                    ((_cosine(q_vec, m["vector"]), m) for m in causal),
                    key=lambda x: (-x[0], x[1]["sample_index"]),
                )

                if a.arm in ("mm_dynamic_cheatsheet", "mm_expel", "mm_remem"):
                    top = [m for _, m in scored[: a.top_k]]
                    injected_ids.extend([m["id"] for m in top])
                    joined = "\n".join(f"- [{m['kind']}] {m['text']}" for m in top)
                    if a.arm == "mm_dynamic_cheatsheet":
                        su = f"Current question:\n{q_text}\n\nRetrieved prior notes:\n{joined}"
                        r_dc = backend.generate(DC_SYNTH_SYSTEM, su, (), SamplingConfig(temperature=0.0, max_tokens=320, seed=a.seed + 100 * idx + 15))
                        extra_calls.append({"purpose": "dc_synthesize", "response": asdict(r_dc)})
                        cs = r_dc.content.strip()
                        return f"<DYNAMIC_CHEATSHEET>\n{cs}\n</DYNAMIC_CHEATSHEET>" if cs else ""
                    if a.arm == "mm_expel":
                        return "Retrieved experiential insights from prior episodes (apply if relevant):\n" + joined
                    return "Retrieved episodic memories (use Think-then-Act grounded in the current image):\n" + joined

                # MM-TTCL and its ablations
                pos_cand = [(s, m) for s, m in scored if m["kind"] == "positive"][:6]
                neg_cand = [(s, m) for s, m in scored if m["kind"] == "negative"][:6]
                if a.arm == "mm_ttcl_no_verify":
                    p_sel = [m for _, m in pos_cand[: a.max_pos]]
                    n_sel = [m for _, m in neg_cand[: a.max_neg]]
                    injected_ids.extend([m["id"] for m in [*p_sel, *n_sel]])
                    return format_mm_ttcl_context(p_sel, n_sel)

                p_sel: list[dict[str, Any]] = []
                n_sel: list[dict[str, Any]] = []
                use_img_evi = (a.arm != "mm_ttcl_text_verify")
                v_sys = VERIFIER_SYSTEM_V2 if use_img_evi else VERIFIER_TEXT_ONLY_SYSTEM
                for cap, pool, dest in ((a.max_pos, pos_cand, p_sel), (a.max_neg, neg_cand, n_sel)):
                    for ord_k, (sim, rule) in enumerate(pool):
                        if len(dest) >= cap:
                            break
                        kind_desc = "positive (general strategy to apply)" if rule["kind"] == "positive" else "negative (heuristic pitfall to avoid)"
                        v_txt = f"Current question: {q_text}\nRule kind: {kind_desc}\nHistorical rule: {rule['text']}"
                        imgs = [sample.image_paths[0]]
                        if use_img_evi and rule.get("image_path") and Path(rule["image_path"]).is_file():
                            v_txt += (
                                "\nImage 1 is the CURRENT problem image. Image 2 and trajectory are from a past episode "
                                "(verify that Image 1 and Image 2 belong to the SAME visual workspace type and the rule is grounded):\n"
                                + str(rule.get("trajectory", ""))[:800]
                            )
                            imgs.append(rule["image_path"])
                        rv = backend.generate(
                            v_sys, v_txt, imgs,
                            SamplingConfig(temperature=0.0, max_tokens=320, seed=a.seed + 100 * idx + 40 + ord_k, output_schema=VERIFIER_SCHEMA),
                        )
                        extra_calls.append({"purpose": "rule_verify", "rule_id": rule["id"], "response": asdict(rv)})
                        ok = False
                        try:
                            ok = json.loads(rv.content).get("applicable") is True
                        except Exception:
                            ok = False
                        if ok:
                            ver_pass += 1
                            dest.append(rule)
                            injected_ids.append(rule["id"])
                        else:
                            ver_fail += 1
                return format_mm_ttcl_context(p_sel, n_sel)

            if use_upfront_mem:
                mem_ctx = build_mem_ctx()
                t_s = TEACHER_SYSTEM + (("\n" + mem_ctx) if mem_ctx else "")
                s_s = STUDENT_SYSTEM + (("\n" + mem_ctx) if mem_ctx else "")
                v1_sel, v1_calls, v1_cands = solve_batch(backend, sample, idx, t_s, s_s, max_tokens=max_tokens, seed=a.seed)
                if a.arm == "mm_ttcl_no_acg" or v1_sel.reason != "all_same_positive_rule":
                    _, v2_calls, v2_cands = solve_batch(backend, sample, idx, t_s, s_s, role_prefix="v2_", offset_shift=50, all_stochastic=True, max_tokens=max_tokens, seed=a.seed)
                    sel = RuleMemoryRunner._select_pool10([*v1_cands, *v2_cands], "visconv_mc")
                    solve_calls, pool10_run = [*v1_calls, *v2_calls], True
                else:
                    sel, solve_calls, pool10_run = v1_sel, v1_calls, False
            else:
                v1_sel, v1_calls, v1_cands = solve_batch(backend, sample, idx, TEACHER_SYSTEM, STUDENT_SYSTEM, max_tokens=max_tokens, seed=a.seed)
                if v1_sel.reason == "all_same_positive_rule":
                    sel, solve_calls, pool10_run = v1_sel, v1_calls, False
                else:
                    mem_ctx = build_mem_ctx()
                    t_s = TEACHER_SYSTEM + (("\n" + mem_ctx) if mem_ctx else "")
                    s_s = STUDENT_SYSTEM + (("\n" + mem_ctx) if mem_ctx else "")
                    _, v2_calls, v2_cands = solve_batch(backend, sample, idx, t_s, s_s, role_prefix="v2_", offset_shift=50, all_stochastic=True, max_tokens=max_tokens, seed=a.seed)
                    sel = RuleMemoryRunner._select_pool10([*v1_cands, *v2_cands], "visconv_mc")
                    solve_calls, pool10_run = [*v1_calls, *v2_calls], True

            all_calls = [*extra_calls, *solve_calls]
            ans = "" if sel.positive.answer.startswith("__unparsed_") else sel.positive.answer
            final_ans = boxed_final_answer(sel.positive.response.content) if raw_final_answer(sel.positive.response.content) else ""
            winning_trace = sel.positive.response.content
            support = len(sel.positive_roles)

            # Strictly post-decision 1-bit binary environment feedback (if enabled for this episode)
            fb_observed = fb_schedule[idx]
            fb_passed: bool | None = None
            if fb_observed:
                fb_passed = (ans == gold_map[sample.sample_id])

            # Memory update (strictly causal: available only for j > idx!)
            new_entries: list[dict[str, Any]] = []
            if a.arm != "random_rules" and rule_embedder is not None:
                if a.arm in ("mm_dynamic_cheatsheet", "mm_expel", "mm_remem"):
                    # Identical 1-bit feedback signal available to competitors!
                    status_line = (
                        "" if not fb_observed else
                        ("\nEnvironment verification: PASSED (reasoning strategy was CORRECT)." if fb_passed
                         else "\nEnvironment verification: FAILED (the chosen heuristic was WRONG; warn against this heuristic).")
                    )
                    if a.arm == "mm_dynamic_cheatsheet":
                        cu = f"Question context:\n{q_text}\n\nSolved trajectory:\n{winning_trace}{status_line}"
                        rc = backend.generate(DC_CURATE_SYSTEM, cu, (), SamplingConfig(temperature=0.0, max_tokens=200, seed=a.seed + 100 * idx + 25))
                        all_calls.append({"purpose": "dc_curate", "response": asdict(rc)})
                        note = " ".join(rc.content.split())
                        if note:
                            new_entries.append({
                                "id": f"dc_{idx}", "sample_index": idx,
                                "kind": "negative" if (fb_observed and not fb_passed) else "positive",
                                "text": note, "vector": list(map(float, rule_embedder.rule(note))),
                            })
                    elif a.arm == "mm_expel":
                        # Write if binary feedback observed OR high consensus (>=3/5 or >=6/10)
                        if fb_observed or support >= 3:
                            eu = f"Question context:\n{q_text}\n\nSolved trajectory:\n{winning_trace}{status_line}"
                            re_c = backend.generate(EXPEL_EXTRACT_SYSTEM, eu, (), SamplingConfig(temperature=0.0, max_tokens=180, seed=a.seed + 100 * idx + 26))
                            all_calls.append({"purpose": "expel_extract", "response": asdict(re_c)})
                            ins = " ".join(re_c.content.split())
                            if ins:
                                new_entries.append({
                                    "id": f"expel_{idx}", "sample_index": idx,
                                    "kind": "negative" if (fb_observed and not fb_passed) else "positive",
                                    "text": ins, "vector": list(map(float, rule_embedder.rule(ins))),
                                })
                    elif a.arm == "mm_remem":
                        ru = f"Current question:\n{q_text}\n\nSolved trajectory:\n{winning_trace}{status_line}"
                        rr = backend.generate(REMEM_REFINE_SYSTEM, ru, (), SamplingConfig(temperature=0.0, max_tokens=220, seed=a.seed + 100 * idx + 27, output_schema=REMEM_SCHEMA))
                        all_calls.append({"purpose": "remem_refine", "response": asdict(rr)})
                        try:
                            vd = json.loads(rr.content)
                            if vd.get("action") == "ADD":
                                sm = " ".join(str(vd.get("summary", "")).split())
                                if sm:
                                    new_entries.append({
                                        "id": f"remem_{idx}", "sample_index": idx,
                                        "kind": "negative" if (fb_observed and not fb_passed) else "positive",
                                        "text": sm, "vector": list(map(float, rule_embedder.rule(sm))),
                                    })
                        except Exception:
                            pass
                else:
                    # MM-TTCL write logic:
                    # - If fb_observed and fb_passed: distill verified positive SOP visual checklist!
                    # - If fb_observed and not fb_passed: distill verified negative pitfall rule!
                    # - If not fb_observed (oracle-free episodes): write positive only on 5/5 unanimous!
                    write_kind: str | None = None
                    if fb_observed:
                        write_kind = "positive" if fb_passed else "negative"
                    elif not pool10_run and support >= 5:
                        write_kind = "positive"

                    if write_kind is not None:
                        if fb_observed:
                            s_sys_w = VISCONV_POS_SUMMARY_SYSTEM if write_kind == "positive" else VISCONV_NEG_SUMMARY_SYSTEM
                        else:
                            s_sys_w = RULE_SYSTEM_POS_V3 if write_kind == "positive" else RULE_SYSTEM_NEG_V3
                        s_usr = f"Workspace question context:\n{q_text}\n\nAgent trajectory:\n{winning_trace}\nReturn JSON with keys \"condition\" and \"rule\"."
                        rs = backend.generate(
                            s_sys_w, s_usr, [sample.image_paths[0]],
                            SamplingConfig(temperature=0.2, max_tokens=256, seed=a.seed + 100 * idx + 20, output_schema=RULE_SCHEMA),
                        )
                        all_calls.append({"purpose": f"rule_summary_{write_kind}", "response": asdict(rs)})
                        try:
                            obj = json.loads(rs.content)
                            cond = " ".join(str(obj["condition"]).split())
                            rule_txt = " ".join(str(obj["rule"]).split())
                            if len(rule_txt) >= 15 and "?" not in rule_txt:
                                full_txt = f"Condition: {cond}; Rule: {rule_txt}"
                                new_entries.append({
                                    "id": f"{write_kind}_{idx}",
                                    "sample_index": idx,
                                    "kind": write_kind,
                                    "text": full_txt,
                                    "image_path": sample.image_paths[0],
                                    "image_hash": sha256_file(sample.image_paths[0]),
                                    "trajectory": winning_trace[:1000],
                                    "fb_verified": fb_observed,
                                    "vector": list(map(float, rule_embedder.rule(full_txt))),
                                })
                        except Exception:
                            pass

            if a.arm == "random_rules":
                # Random rules arm does NOT write new rules; if given external memory file it uses it,
                # else it maintains its own unverified positive/negative pool from 1-bit feedback.
                if fb_observed:
                    write_kind = "positive" if fb_passed else "negative"
                    s_sys_w = VISCONV_POS_SUMMARY_SYSTEM if write_kind == "positive" else VISCONV_NEG_SUMMARY_SYSTEM
                    s_usr = f"Workspace question context:\n{q_text}\n\nAgent trajectory:\n{winning_trace}\nReturn JSON with keys \"condition\" and \"rule\"."
                    rs = backend.generate(
                        s_sys_w, s_usr, [sample.image_paths[0]],
                        SamplingConfig(temperature=0.2, max_tokens=256, seed=a.seed + 100 * idx + 20, output_schema=RULE_SCHEMA),
                    )
                    all_calls.append({"purpose": f"rule_summary_{write_kind}", "response": asdict(rs)})
                    try:
                        obj = json.loads(rs.content)
                        full_txt = f"Condition: {' '.join(str(obj['condition']).split())}; Rule: {' '.join(str(obj['rule']).split())}"
                        new_entries.append({"id": f"rand_{idx}", "sample_index": idx, "kind": write_kind, "text": full_txt})
                    except Exception:
                        pass

            if new_entries:
                with mem_path.open("a", encoding="utf-8") as mf:
                    for e in new_entries:
                        mf.write(json.dumps(e, ensure_ascii=False) + "\n")
                    mf.flush()
                memory.extend(new_entries)

        row = {
            "sample_index": idx,
            "sample_id": sample.sample_id,
            "dataset": "visconv_mc",
            "domain": next((d for d in ("sensor_panel", "ledger_chart", "route_graph", "signal_matrix") if d in sample.sample_id), ""),
            "arm": a.arm,
            "feedback_rate": a.feedback_rate,
            "feedback_observed": fb_schedule[idx] if a.arm not in ("vanilla_vlm", "sc10", "prompt_only", "static_rules") else False,
            "pool10_run": pool10_run,
            "injected_ids": injected_ids,
            "ver_pass": ver_pass,
            "ver_fail": ver_fail,
            "answer": ans,
            "final_answer": final_ans,
            "usage": {
                "calls": len(all_calls),
                "prompt_tokens": sum(int(c["response"]["prompt_tokens"]) for c in all_calls),
                "completion_tokens": sum(int(c["response"]["completion_tokens"]) for c in all_calls),
            },
            "labels_read": a.feedback_rate > 0.0,
            "binary_feedback_only": True,
        }
        with pred_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        if (idx + 1) % 25 == 0 or idx + 1 == len(samples):
            print(json.dumps({"arm": a.arm, "fb": a.feedback_rate, "done": idx + 1, "total": len(samples), "mem": len(memory)}), flush=True)

    manifest = {
        "arm": a.arm,
        "dataset": "visconv_mc",
        "model": a.vlm_name,
        "count": len(samples),
        "feedback_rate": a.feedback_rate,
        "binary_feedback_only": True,
        "status": "completed",
        "input_sha256": hashlib.sha256(a.inference.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
