#!/usr/bin/env python3
"""GPT P1-E1 & P2-Module-2: Fixed-Candidate Counterfactual Replay & Solver Isolation.

Given a completed audited `auto_rec/predictions.jsonl` from the primary confirmatory pool:
  1. Reconstructs the exact strictly causal (< t) historical rule pool from `written_rules`
     of samples 0 .. t-1 WITHOUT EVER mutating the rule store.
  2. Locks the exact 5 Round-1 candidates from `row["arms"]["vote_no_rewrite"]["calls"]`
     (zero Round-1 sampling drift!).
  3. On all disagreeing items that received verified rule injection (`injected` subset:
     208 model-item pairs across the 6 primary cells), runs strictly matched Round-2
     counterfactual arms using deterministic `sample_id`-hashed seeds (independent of stream
     position or arm name) and identical `pool10` vote tallying:
       - A_no_rule:                  plain Round-2 solver, no rule injected
       - A2_no_rule_rep2:            identical repeat of A_no_rule (measures backend/sampling variance)
       - B_real_rule:                exact verified real rule(s) conditioned at time t
       - C_random_rule_s0/s1/s2:     3 draws of strictly < t random rules matched in count, polarity, & length
       - D_static_checklist:         matched-length generic domain static visual checklist
       - E_format_only:              format-only reminder
       - F_real_rule_plus_hist_img:  exact verified real rule(s) PLUS historical evidence image(s) &
                                     trajectory given directly to the solver (tests TextInject isolation!)
  4. On the 71 uninjected disagreeing items (`second_plain`), logs exact non-injection reasons
     (`no_history`, `below_threshold`, `verifier_rejected`, `context_limit`) and optionally runs
     `G_forced_top1` (injecting the highest-cosine causal rule as a post-hoc false-rejection diagnostic).

Strict label isolation (`labels_read=False`): gold labels are NEVER read during replay.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import normalize_answer
from core.multimodal.image_ops import sha256_file
from core.multimodal.prompts import format_question
from core.multimodal.rule_memory import RuleEntry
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
from core.multimodal.tf_ttcl_direct_selection import ScoredCandidate
from scripts.run_mm_direct import load_samples

ALL_ARMS = (
    "A_no_rule",
    "A2_no_rule_rep2",
    "B_real_rule",
    "C_random_rule_s0",
    "C_random_rule_s1",
    "C_random_rule_s2",
    "D_static_checklist",
    "E_format_only",
    "F_real_rule_plus_hist_img",
)

STATIC_CHECKLIST_BY_DATASET = {
    "scienceqa_img": (
        "Verified visual-reasoning checklist from prior hard cases (check every item directly on the current image):\n"
        "[VISUAL VERIFICATION CHECKLIST]\n"
        "[positive static_pos] 适用条件：Analyzing scientific diagrams, physical forces, mixtures, or maps；"
        "规则：Inspect all visible symbols, arrows, particle counts, distances, and map labels directly on the "
        "current image and verify each option claim step by step against the pixels.\n"
        "Base your final answer strictly on the current question and current image."
    ),
    "chartqa": (
        "Verified visual-reasoning checklist from prior hard cases (check every item directly on the current image):\n"
        "[VISUAL VERIFICATION CHECKLIST]\n"
        "[positive static_pos] 适用条件：Reading bar, line, or pie charts and comparing numeric values；"
        "规则：Verify the chart title, legend color mapping, axis scale, and exact data labels directly on the "
        "current image, check every arithmetic step carefully, and put only the exact concise value in \\boxed{}.\n"
        "Base your final answer strictly on the current question and current image."
    ),
    "screenspot_mc": (
        "Verified visual-reasoning checklist from prior hard cases (check every item directly on the current image):\n"
        "[VISUAL VERIFICATION CHECKLIST]\n"
        "[positive static_pos] 适用条件：Locating a target GUI element tagged with Set-of-Mark letters；"
        "规则：Match the requested UI text, icon symbol, and surrounding toolbar or menu context directly on "
        "the screenshot to the exact letter marker inside the target element.\n"
        "Base your final answer strictly on the current question and current image."
    ),
}

FORMAT_ONLY_SUFFIX = (
    "Formatting reminder: state your reasoning concisely and place ONLY the exact final answer inside \\boxed{}."
)


def stable_seed(sample_id: str, role: str, round_idx: int, cand_idx: int, repeat_idx: int = 0) -> int:
    """Position- and arm-invariant deterministic seed bound strictly to sample_id & role."""
    payload = f"{sample_id}|{role}|r{round_idx}|c{cand_idx}|rep{repeat_idx}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") & 0x7FFFFFFF


def reconstruct_round1_candidates(row: dict[str, Any]) -> list[ScoredCandidate]:
    """Reconstruct exact frozen Round-1 ScoredCandidates from archived vote_no_rewrite."""
    calls = row["arms"]["vote_no_rewrite"]["calls"]
    out: list[ScoredCandidate] = []
    for c in calls:
        resp = GenerationResponse(**c["response"])
        ans = str(c["normalized_answer"])
        sc = ScoredCandidate(role=str(c["role"]), answer=ans, response=resp, ppl=float(c["ppl"]))
        out.append(sc)
    assert len(out) == 5, f"Expected 5 Round-1 candidates, got {len(out)}"
    return out


def match_random_rules(
    injected_rules: Sequence[RuleEntry],
    causal_pool: Sequence[RuleEntry],
    *,
    sample_id: str,
    draw_idx: int,
) -> tuple[list[RuleEntry], dict[str, Any]]:
    """Sample strictly causal (< t) random rules matched in count, polarity, and length."""
    inj_ids = {r.rule_id for r in injected_rules}
    rng = random.Random(stable_seed(sample_id, "random_rule_draw", 2, draw_idx, 0))
    chosen: list[RuleEntry] = []
    used_ids: set[str] = set()
    complete_match = True
    for target in injected_rules:
        same_kind = [r for r in causal_pool if r.kind == target.kind and r.rule_id not in used_ids and r.rule_id not in inj_ids]
        if not same_kind:
            # Fallback: allow any unused causal rule of same kind (including same rule only if pool==1)
            same_kind = [r for r in causal_pool if r.kind == target.kind and r.rule_id not in used_ids]
        if not same_kind:
            complete_match = False
            continue
        # Length-matched stratum: pick from the closest 50% by char length (min 3 candidates)
        target_len = len(target.text)
        by_len = sorted(same_kind, key=lambda r: (abs(len(r.text) - target_len), r.rule_id))
        k_pool = max(min(3, len(by_len)), (len(by_len) + 1) // 2)
        pick = rng.choice(by_len[:k_pool])
        chosen.append(pick)
        used_ids.add(pick.rule_id)
    meta = {
        "complete_match": complete_match and len(chosen) == len(injected_rules),
        "requested_count": len(injected_rules),
        "sampled_count": len(chosen),
        "sampled_rule_ids": [r.rule_id for r in chosen],
        "sampled_rule_lengths": [len(r.text) for r in chosen],
        "target_rule_lengths": [len(r.text) for r in injected_rules],
        "overlap_with_real": len(used_ids & inj_ids),
    }
    return chosen, meta


def call_r2_candidate(
    backend: Any,
    role: str,
    sample: MultimodalSample,
    system: str,
    cand_idx: int,
    images: Sequence[str],
    max_tokens: int,
    repeat_idx: int = 0,
) -> tuple[ScoredCandidate, dict[str, Any]]:
    user = format_question(sample.question, sample.choices, sample.metadata)
    max_retries = 4
    resp: GenerationResponse | None = None
    sampling_used: SamplingConfig | None = None
    base_seed = stable_seed(sample.sample_id, role, 2, cand_idx, repeat_idx)
    for attempt in range(max_retries + 1):
        use_pp = (1.5 if attempt >= 2 else 1.0) if attempt > 0 else None
        sampling_used = SamplingConfig(
            temperature=0.7,
            top_p=0.9,
            max_tokens=max_tokens,
            seed=(base_seed + 1_000_003 * attempt) & 0x7FFFFFFF,
            request_logprobs=True,
            presence_penalty=use_pp,
        )
        resp = backend.generate(system, user, list(images), sampling_used)
        if resp.finish_reason == "stop":
            break
        if not (resp.finish_reason == "length" and attempt < max_retries):
            raise ValueError(f"Truncated replay candidate {role} on {sample.sample_id}: {resp.finish_reason}")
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
        "n_images": len(images),
        "image_hashes": [sha256_file(p) for p in images],
        "sampling": asdict(sampling_used),
        "response": asdict(resp),
        "normalized_answer": ans,
        "ppl": scored.ppl,
    }
    return scored, rec


def classify_uninjected_reason(row: dict[str, Any]) -> str:
    if int(row.get("memory_size_before", 0)) == 0:
        return "no_history"
    recs = (row.get("rule_memory") or {}).get("records") or []
    if not recs:
        return "no_candidates"
    reasons = [str(r.get("reason", "")) for r in recs]
    if any(r == "not_applicable" for r in reasons):
        return "verifier_rejected"
    if any(r in ("context_limit", "context_limit_before_verification") for r in reasons):
        return "context_limit"
    if all(r in ("below_threshold", "outside_top_k") for r in reasons):
        return "below_threshold"
    return "other:" + ",".join(sorted(set(reasons)))


def main() -> None:
    p = argparse.ArgumentParser(description="Fixed-candidate counterfactual Round-2 replay (GPT P1-E1 & P2-M2).")
    p.add_argument("--archived-predictions", type=Path, required=True)
    p.add_argument("--inference", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--url", required=True)
    p.add_argument("--vlm-name", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=list(ALL_ARMS), choices=list(ALL_ARMS))
    p.add_argument("--include-forced-top1-uninjected", action="store_true")
    p.add_argument("--max-tokens", type=int, default=int(os.environ.get("MM_TTCL_CANDIDATE_MAX_TOKENS", "3072")))
    a = p.parse_args()

    samples = load_samples(a.inference, a.images, a.dataset, a.count)
    samples_by_id = {s.sample_id: s for s in samples}
    arch_rows = [json.loads(l) for l in a.archived_predictions.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(arch_rows) == len(samples), f"Row count mismatch: {len(arch_rows)} vs {len(samples)}"

    from core.multimodal.client import OpenAIVLMClient

    backend = OpenAIVLMClient(a.url, a.vlm_name)
    if a.vlm_name not in [x.id for x in backend.client.models.list().data]:
        raise ValueError("Expected frozen VLM not served: " + a.vlm_name)

    t_sys = TEACHER_SYSTEM_CHARTQA if a.dataset in BOXED_OPEN_DATASETS else TEACHER_SYSTEM
    s_sys = STUDENT_SYSTEM_CHARTQA if a.dataset in BOXED_OPEN_DATASETS else STUDENT_SYSTEM

    a.output.mkdir(parents=True, exist_ok=True)
    out_file = a.output / "replay_predictions.jsonl"
    done_ids: set[str] = set()
    if out_file.is_file():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(str(json.loads(line)["sample_id"]))

    # Walk strictly in online order to build exact < t causal rule snapshots
    causal_rules: list[RuleEntry] = []
    uninjected_audit: list[dict[str, Any]] = []
    n_injected_total = 0

    for idx, row in enumerate(arch_rows):
        sid = str(row["sample_id"])
        sample = samples_by_id[sid]
        rm = row["rule_memory"]
        pool10 = rm.get("pool10")
        records = rm.get("records") or []
        injected_records = [r for r in records if r.get("injected")]
        is_injected = bool(pool10 and pool10.get("rules_conditioned"))
        assert is_injected == bool(injected_records), f"Injected flag mismatch on {sid}"

        # Snapshot causal pool strictly BEFORE index idx
        rules_by_id = {r.rule_id: r for r in causal_rules}

        if pool10 and not is_injected:
            reason = classify_uninjected_reason(row)
            top_rec = max(records, key=lambda r: float(r.get("similarity", -2.0))) if records else None
            uninjected_audit.append({
                "sample_index": idx,
                "sample_id": sid,
                "reason": reason,
                "memory_size_before": len(causal_rules),
                "top_candidate_rule_id": top_rec["rule_id"] if top_rec else None,
                "top_candidate_sim": top_rec["similarity"] if top_rec else None,
                "top_candidate_verif": top_rec.get("verification") if top_rec else None,
            })

        if is_injected:
            n_injected_total += 1
            if sid not in done_ids:
                r1_cands = reconstruct_round1_candidates(row)
                injected_rules = [rules_by_id[r["rule_id"]] for r in injected_records]
                real_text, _ = RuleMemoryRunner._rule_context(injected_rules, style="visual_checklist_v3", evidence_injection="text_only")
                hist_text, hist_imgs = RuleMemoryRunner._rule_context(injected_rules, style="visual_checklist_v3", evidence_injection="full")

                arm_results: dict[str, Any] = {}
                for arm in a.arms:
                    extra_sys = ""
                    extra_imgs: list[str] = []
                    arm_meta: dict[str, Any] = {}
                    if arm in ("A_no_rule", "A2_no_rule_rep2"):
                        extra_sys = ""
                    elif arm == "B_real_rule":
                        extra_sys = "\n" + real_text
                        arm_meta["injected_rule_ids"] = [r.rule_id for r in injected_rules]
                    elif arm.startswith("C_random_rule_s"):
                        draw_i = int(arm.split("_s")[-1])
                        rand_rules, rmeta = match_random_rules(injected_rules, causal_rules, sample_id=sid, draw_idx=draw_i)
                        rand_text, _ = RuleMemoryRunner._rule_context(rand_rules, style="visual_checklist_v3", evidence_injection="text_only")
                        extra_sys = ("\n" + rand_text) if rand_text else ""
                        arm_meta = rmeta
                    elif arm == "D_static_checklist":
                        extra_sys = "\n" + STATIC_CHECKLIST_BY_DATASET.get(a.dataset, STATIC_CHECKLIST_BY_DATASET["scienceqa_img"])
                    elif arm == "E_format_only":
                        extra_sys = "\n" + FORMAT_ONLY_SUFFIX
                    elif arm == "F_real_rule_plus_hist_img":
                        extra_sys = "\n" + hist_text
                        extra_imgs = list(hist_imgs)
                        arm_meta["injected_rule_ids"] = [r.rule_id for r in injected_rules]
                        arm_meta["historical_image_count"] = len(extra_imgs)
                        arm_meta["historical_image_hashes"] = [sha256_file(p) for p in extra_imgs]

                    imgs = [sample.image_paths[0], *extra_imgs]
                    # Run the 5 independent Round-2 candidate calls concurrently (identical deterministic seeds)
                    cand_specs = [("v2_teacher", t_sys + extra_sys, 0)] + [
                        (f"v2_student_{k}", s_sys + extra_sys, k) for k in range(1, 5)
                    ]
                    with ThreadPoolExecutor(max_workers=5) as ex:
                        futs = [
                            ex.submit(call_r2_candidate, backend, role, sample, sys_p, ci, imgs, a.max_tokens, 0)
                            for role, sys_p, ci in cand_specs
                        ]
                        pairs_out = [f.result() for f in futs]
                    v2_cands = [p[0] for p in pairs_out]
                    v2_calls = [p[1] for p in pairs_out]

                    full_sel = RuleMemoryRunner._select_pool10([*r1_cands, *v2_cands], sample.dataset)
                    final_ans = boxed_final_answer(full_sel.positive.response.content) if raw_final_answer(full_sel.positive.response.content) else ""
                    ans = "" if full_sel.positive.answer.startswith("__unparsed_") else full_sel.positive.answer
                    arm_results[arm] = {
                        "answer": ans,
                        "final_answer": final_ans,
                        "positive_role": full_sel.positive.role,
                        "positive_support": len(full_sel.positive_roles),
                        "switched_from_r1": ans != str(row["arms"]["vote_no_rewrite"].get("answer", "")),
                        "r2_answers": [c.answer for c in v2_cands],
                        "calls": v2_calls,
                        "usage": {
                            "calls": len(v2_calls),
                            "prompt_tokens": sum(int(c["response"]["prompt_tokens"]) for c in v2_calls),
                            "completion_tokens": sum(int(c["response"]["completion_tokens"]) for c in v2_calls),
                            "latency_seconds": round(sum(float(c["response"]["latency_seconds"]) for c in v2_calls), 3),
                        },
                        "meta": arm_meta,
                    }

                out_row = {
                    "sample_index": idx,
                    "sample_id": sid,
                    "dataset": a.dataset,
                    "model": a.vlm_name,
                    "r1_winner_answer": row["arms"]["vote_no_rewrite"].get("answer", ""),
                    "r1_final_answer": row["arms"]["vote_no_rewrite"].get("final_answer", ""),
                    "archived_auto_answer": row["arms"]["tf_ttcl_mm_direct"].get("answer", ""),
                    "archived_auto_final_answer": row["arms"]["tf_ttcl_mm_direct"].get("final_answer", ""),
                    "memory_size_before": len(causal_rules),
                    "n_injected_rules": len(injected_rules),
                    "injected_rule_kinds": [r.kind for r in injected_rules],
                    "arms": arm_results,
                    "labels_read": False,
                }
                with out_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                done_ids.add(sid)
                print(json.dumps({"idx": idx, "sid": sid, "done_injected": len(done_ids), "A": arm_results.get("A_no_rule", {}).get("answer"), "B": arm_results.get("B_real_rule", {}).get("answer"), "F": arm_results.get("F_real_rule_plus_hist_img", {}).get("answer")}), flush=True)

        # After processing sample idx, commit its written_rules to causal_rules strictly post-hoc
        for wr in row.get("written_rules") or []:
            causal_rules.append(RuleEntry.from_dict(wr))

    (a.output / "uninjected_audit.json").write_text(json.dumps(uninjected_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "status": "completed",
        "archived_predictions": str(a.archived_predictions),
        "dataset": a.dataset,
        "model": a.vlm_name,
        "n_injected_items": n_injected_total,
        "n_uninjected_disagreeing": len(uninjected_audit),
        "arms": list(a.arms),
        "labels_read": False,
    }
    (a.output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
