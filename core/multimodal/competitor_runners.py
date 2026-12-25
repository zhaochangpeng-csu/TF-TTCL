"""Faithful multimodal adaptations of 2024-2026 self-evolving agent baselines.

Implements three label-free, strictly causal (j < t) online baselines sharing the
exact same VLM client, embedder, candidate prompts, seeds, and compute accounting
as MM-TTCL:
  1. mm_dynamic_cheatsheet: Dynamic Cheatsheet DC-RS (Suzgun et al., EACL 2026)
  2. mm_expel: ExpeL online insight extraction & retrieval (Zhao et al., AAAI 2024)
  3. mm_remem: Evo-Memory ReMem Action-Think-Memory-Refine loop (2025/2026)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .image_ops import sha256_file
from .prompts import format_question
from .schema import GenerationResponse, MultimodalSample, SamplingConfig
from .tf_ttcl_direct_runner import (
    BOXED_OPEN_DATASETS,
    OPEN_DATASETS,
    STUDENT_SYSTEM,
    STUDENT_SYSTEM_CHARTQA,
    STUDENT_SYSTEM_OPEN,
    TEACHER_SYSTEM,
    TEACHER_SYSTEM_CHARTQA,
    TEACHER_SYSTEM_OPEN,
    _digest,
    boxed_final_answer,
    normalize_boxed_open_answer,
    raw_final_answer,
)
from .tf_ttcl_direct_selection import (
    ScoredCandidate,
    select_closed,
    select_open,
    strict_generation_ppl,
)

COMPETITOR_METHODS = ("mm_dynamic_cheatsheet", "mm_expel", "mm_remem")
SCAFFOLD_MODES = ("sc5", "acg_pool10")

DC_SYNTH_SYSTEM = (
    "You maintain a concise test-time Dynamic Cheatsheet for visual reasoning. "
    "Given retrieved past notes and the current question, synthesize a brief, reusable "
    "cheatsheet of transferable strategies, formulas, and visual checks (at most 6 bullet points). "
    "Do not answer the current question or copy specific numbers from past problems."
)
DC_CURATE_SYSTEM = (
    "Distill ONE concise, reusable strategy note (2-3 sentences) from the solved multimodal reasoning trace "
    "to add to your test-time cheatsheet for future problems. Focus on general visual inspection and "
    "reasoning steps; omit problem-specific answer letters or exact numbers."
)
EXPEL_EXTRACT_SYSTEM = (
    "Extract ONE general natural-language insight from the solved trajectory that can guide future "
    "similar visual reasoning tasks. Keep it concise (1-2 sentences) and omit problem-specific answers."
)
REMEM_REFINE_SYSTEM = (
    "You manage an episodic memory bank for a multimodal agent (Action-Think-Memory-Refine). "
    "Given the current solved trajectory and retrieved past memory entries, output JSON with keys "
    '"action" ("ADD" or "SKIP") and "summary" (a concise 2-sentence reusable episodic memory entry '
    "capturing the visual reasoning pattern). Return JSON only."
)
REMEM_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["ADD", "SKIP"]},
        "summary": {"type": "string"},
    },
    "required": ["action", "summary"],
    "additionalProperties": False,
}


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    denom = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if denom == 0.0:
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / denom))


@dataclass(frozen=True)
class MemoryCard:
    card_id: str
    sample_index: int
    text: str
    vector: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "sample_index": self.sample_index,
            "text": self.text,
            "vector": list(self.vector),
        }

    @classmethod
    def from_dict(cls, obj: dict[str, Any]) -> "MemoryCard":
        return cls(
            card_id=str(obj["card_id"]),
            sample_index=int(obj["sample_index"]),
            text=str(obj["text"]),
            vector=tuple(float(x) for x in obj["vector"]),
        )


class CompetitorRunner:
    """Runs one strictly causal, label-free online competitive baseline stream."""

    def __init__(
        self,
        method: str,
        backend,
        text_embedder,
        rule_embedder,
        samples: Sequence[MultimodalSample],
        output: Path,
        input_sha256: str,
        model_revision: str,
        embedding_revision: str,
        context_fits,
        *,
        top_k: int = 3,
        seed: int = 0,
        scaffold: str = "sc5",
    ) -> None:
        if method not in COMPETITOR_METHODS:
            raise ValueError(f"Unknown competitor method: {method}")
        if scaffold not in SCAFFOLD_MODES:
            raise ValueError(f"Unknown scaffold mode: {scaffold}")
        if not samples or len({s.sample_id for s in samples}) != len(samples):
            raise ValueError("Need nonempty unique-ID samples")
        if len({s.dataset for s in samples}) != 1:
            raise ValueError("Mixed datasets not allowed")

        self.method = method
        self.backend = backend
        self.text_embedder = text_embedder
        self.rule_embedder = rule_embedder
        self.samples = list(samples)
        self.output = output
        self.predictions = output / "predictions.jsonl"
        self.memory_file = output / "memory.jsonl"
        self.manifest = output / "manifest.json"
        self.context_fits = context_fits
        self.top_k = top_k
        self.seed = seed
        self.scaffold = scaffold
        self.candidate_max_tokens = int(os.environ.get("MM_TTCL_CANDIDATE_MAX_TOKENS", "1024"))
        self.context_limit = int(os.environ.get("MM_TTCL_CONTEXT_LIMIT", "32768"))
        self.open_task = samples[0].dataset in OPEN_DATASETS
        self.boxed_open_task = samples[0].dataset in BOXED_OPEN_DATASETS
        self.teacher_system = (
            TEACHER_SYSTEM_OPEN if self.open_task else
            TEACHER_SYSTEM_CHARTQA if self.boxed_open_task else
            TEACHER_SYSTEM
        )
        self.student_system = (
            STUDENT_SYSTEM_OPEN if self.open_task else
            STUDENT_SYSTEM_CHARTQA if self.boxed_open_task else
            STUDENT_SYSTEM
        )
        self.git_sha = os.environ.get("MM_TTCL_SOURCE_ID") or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
        src_path = Path(__file__).resolve()
        self.code_sha = hashlib.sha256(src_path.read_bytes()).hexdigest()
        self.config = {
            "competitor_method": method,
            "dataset": samples[0].dataset,
            "input_sha256": input_sha256,
            "ordered_ids": [s.sample_id for s in samples],
            "image_hashes": [[sha256_file(p) for p in s.image_paths] for s in samples],
            "model": backend.model_name,
            "model_revision": model_revision,
            "embedding_revision": embedding_revision,
            "rule_embedding_revision": getattr(rule_embedder, "revision", None),
            "top_k": top_k,
            "seed": seed,
            "scaffold": scaffold,
            "candidate_max_tokens": self.candidate_max_tokens,
            "context_limit": self.context_limit,
            "require_complete_candidates": True,
            "labels_read": False,
        }
        self.config_sha = _digest(self.config)
        self.cards: list[MemoryCard] = []

    def _write_manifest(self, status: str, processed: int) -> None:
        payload = {
            **self.config,
            "status": status,
            "processed": processed,
            "total": len(self.samples),
            "config_sha256": self.config_sha,
            "code_sha256": self.code_sha,
            "git_sha": self.git_sha,
        }
        tmp = self.manifest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest)

    def _resume(self) -> int:
        if self.manifest.exists():
            old = json.loads(self.manifest.read_text(encoding="utf-8"))
            for key, val in (("config_sha256", self.config_sha), ("code_sha256", self.code_sha)):
                if old.get(key) != val:
                    raise ValueError(f"Resume {key} mismatch")
        elif self.predictions.exists() or self.memory_file.exists():
            raise ValueError("Predictions or memory exist without manifest")
        lines = self.predictions.read_text(encoding="utf-8").splitlines() if self.predictions.exists() else []
        for idx, line in enumerate(lines):
            row = json.loads(line)
            if row.get("sample_index") != idx or row.get("sample_id") != self.samples[idx].sample_id:
                raise ValueError("Prediction prefix ordering mismatch")
        self.cards = []
        if self.memory_file.exists():
            for line in self.memory_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                card = MemoryCard.from_dict(json.loads(line))
                if card.sample_index < len(lines):
                    self.cards.append(card)
        return len(lines)

    def _call(
        self,
        system: str,
        user: str,
        images: Sequence[str],
        sampling: SamplingConfig,
        *,
        purpose: str,
        role: str | None = None,
    ) -> dict[str, Any]:
        resp: GenerationResponse = self.backend.generate(system, user, images, sampling)
        rec: dict[str, Any] = {
            "purpose": purpose,
            "model": self.backend.model_name,
            "image_hashes": [sha256_file(p) for p in images],
            "sampling": asdict(sampling),
            "response": asdict(resp),
        }
        if role is not None:
            rec["role"] = role
            if sampling.request_logprobs:
                rec["ppl"] = strict_generation_ppl(resp)
        return rec

    def _retrieve_top_k(self, sample: MultimodalSample, index: int) -> list[dict[str, Any]]:
        if not self.cards:
            return []
        if any(c.sample_index >= index for c in self.cards):
            raise ValueError("Causal violation: current or future card in memory")
        q_text = format_question(sample.question, sample.choices, sample.metadata)
        q_vec = self.rule_embedder.query(q_text, "image_text", sample.image_paths[0])
        scored = [
            {
                "card_id": c.card_id,
                "sample_index": c.sample_index,
                "similarity": _cosine(q_vec, c.vector),
                "text": c.text,
            }
            for c in self.cards
        ]
        scored.sort(key=lambda x: (-x["similarity"], x["sample_index"]))
        return scored[: self.top_k]

    def _solve_sc5(
        self,
        sample: MultimodalSample,
        index: int,
        memory_context: str,
        *,
        role_prefix: str = "",
        offset_shift: int = 0,
        all_stochastic: bool = False,
    ) -> tuple[Any, list[dict[str, Any]], list[ScoredCandidate]]:
        q_text = format_question(sample.question, sample.choices, sample.metadata)
        t_sys = self.teacher_system + (("\n" + memory_context) if memory_context else "")
        s_sys = self.student_system + (("\n" + memory_context) if memory_context else "")
        if memory_context and (
            not self.context_fits(t_sys, q_text, sample.image_paths, self.candidate_max_tokens)
            or not self.context_fits(s_sys, q_text, sample.image_paths, self.candidate_max_tokens)
        ):
            t_sys, s_sys = self.teacher_system, self.student_system

        candidates: list[ScoredCandidate] = []
        calls: list[dict[str, Any]] = []
        specs = [
            (f"{role_prefix}teacher", t_sys, offset_shift + 0, all_stochastic),
            (f"{role_prefix}student_1", s_sys, offset_shift + (1 if all_stochastic else 2), True),
            (f"{role_prefix}student_2", s_sys, offset_shift + (2 if all_stochastic else 3), True),
            (f"{role_prefix}student_3", s_sys, offset_shift + (3 if all_stochastic else 4), True),
            (f"{role_prefix}student_4", s_sys, offset_shift + (4 if all_stochastic else 5), True),
        ]
        greedy_retry = os.environ.get("MM_TTCL_GREEDY_LENGTH_RETRY") == "1"
        for role, sys_p, offset, stochastic in specs:
            max_retries = 4 if greedy_retry else (2 if stochastic else 0)
            call = None
            resp = None
            for attempt in range(max_retries + 1):
                use_temp = 0.7 if (stochastic or attempt > 0) else 0.0
                use_top_p = 0.9 if (stochastic or attempt > 0) else None
                use_pp = (1.5 if attempt >= 2 else 1.0) if (greedy_retry and attempt > 0) else None
                sampling = SamplingConfig(
                    temperature=use_temp,
                    top_p=use_top_p,
                    max_tokens=self.candidate_max_tokens,
                    seed=self.seed + 100 * index + offset + (1_000_003 * attempt if attempt > 0 else 0),
                    request_logprobs=True,
                    presence_penalty=use_pp,
                )
                call = self._call(sys_p, q_text, sample.image_paths, sampling, purpose="candidate", role=role)
                resp = GenerationResponse(**call["response"])
                if resp.finish_reason == "stop":
                    if attempt > 0:
                        call["length_retry_attempts"] = attempt
                    break
                if not ((stochastic or greedy_retry) and resp.finish_reason == "length" and attempt < max_retries):
                    raise ValueError(f"Truncated candidate {role} on index {index}: {resp.finish_reason}")
            ppl = call["ppl"]
            if self.open_task:
                ans = resp.content.strip() or f"__unparsed_{role}__"
            elif self.boxed_open_task:
                raw_a = raw_final_answer(resp.content)
                ans = normalize_boxed_open_answer(raw_a) if raw_a else f"__unparsed_{role}__"
                if not ans:
                    ans = f"__unparsed_{role}__"
            else:
                ans = raw_final_answer(resp.content) or f"__unparsed_{role}__"
            candidates.append(ScoredCandidate(role=role, answer=ans, response=resp, ppl=ppl))
            calls.append(call)

        if role_prefix:
            selection = None
        elif self.open_task:
            vecs = [self.text_embedder.encode(c.response.content) for c in candidates]
            sims = [_cosine(vecs[0], vecs[i]) for i in range(1, len(candidates))]
            selection = select_open(candidates, sims)
        else:
            selection = select_closed(candidates)
        return selection, calls, candidates

    @staticmethod
    def _usage(calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "calls": len(calls),
            "prompt_tokens": sum(int(c["response"].get("prompt_tokens", 0)) for c in calls),
            "completion_tokens": sum(int(c["response"].get("completion_tokens", 0)) for c in calls),
            "latency_seconds": round(sum(float(c["response"].get("latency_seconds", 0.0)) for c in calls), 4),
        }

    def _build_memory_context(
        self,
        q_text: str,
        retrieved: Sequence[dict[str, Any]],
        index: int,
    ) -> tuple[str, list[dict[str, Any]]]:
        extra_calls: list[dict[str, Any]] = []
        memory_context = ""
        if retrieved:
            joined = "\n".join(f"- [mem {r['card_id']}] {r['text']}" for r in retrieved)
            if self.method == "mm_dynamic_cheatsheet":
                synth_user = f"Current question:\n{q_text}\n\nRetrieved prior notes:\n{joined}"
                if self.context_fits(DC_SYNTH_SYSTEM, synth_user, (), 384):
                    sc = self._call(
                        DC_SYNTH_SYSTEM,
                        synth_user,
                        (),
                        SamplingConfig(temperature=0.0, max_tokens=384, seed=self.seed + 100 * index + 15),
                        purpose="dc_synthesize",
                    )
                    extra_calls.append(sc)
                    cheatsheet = sc["response"]["content"].strip()
                    if cheatsheet:
                        memory_context = f"<DYNAMIC_CHEATSHEET>\n{cheatsheet}\n</DYNAMIC_CHEATSHEET>"
            elif self.method == "mm_expel":
                memory_context = (
                    "Retrieved experiential insights from prior tasks (apply if relevant):\n" + joined
                )
            elif self.method == "mm_remem":
                memory_context = (
                    "Retrieved episodic memories (use Think-then-Act grounded in the current image):\n" + joined
                )
        return memory_context, extra_calls

    def _run_sample(self, sample: MultimodalSample, index: int) -> tuple[dict[str, Any], list[MemoryCard]]:
        sample.validate_images()
        q_text = format_question(sample.question, sample.choices, sample.metadata)

        if self.scaffold == "acg_pool10" and not self.open_task:
            from .rule_runner import RuleMemoryRunner

            v1_sel, v1_calls, v1_cands = self._solve_sc5(sample, index, "")
            if v1_sel.reason == "all_same_positive_rule":
                retrieved: list[dict[str, Any]] = []
                extra_calls: list[dict[str, Any]] = []
                selection = v1_sel
                solve_calls = v1_calls
                pool10_run = False
            else:
                retrieved = self._retrieve_top_k(sample, index)
                memory_context, extra_calls = self._build_memory_context(q_text, retrieved, index)
                _, v2_calls, v2_cands = self._solve_sc5(
                    sample,
                    index,
                    memory_context,
                    role_prefix="v2_",
                    offset_shift=50,
                    all_stochastic=True,
                )
                selection = RuleMemoryRunner._select_pool10([*v1_cands, *v2_cands], sample.dataset)
                solve_calls = [*v1_calls, *v2_calls]
                pool10_run = True
        else:
            retrieved = self._retrieve_top_k(sample, index)
            memory_context, extra_calls = self._build_memory_context(q_text, retrieved, index)
            selection, solve_calls, _ = self._solve_sc5(sample, index, memory_context)
            pool10_run = False

        all_calls = [*extra_calls, *solve_calls]
        winning_trace = selection.positive.response.content.strip()
        support = len(selection.positive_roles)

        new_cards: list[MemoryCard] = []
        if self.method == "mm_dynamic_cheatsheet":
            curate_user = f"Question context (do not copy verbatim):\n{q_text}\n\nSolved trajectory:\n{winning_trace}"
            if self.context_fits(DC_CURATE_SYSTEM, curate_user, (), 200):
                cc = self._call(
                    DC_CURATE_SYSTEM,
                    curate_user,
                    (),
                    SamplingConfig(temperature=0.0, max_tokens=200, seed=self.seed + 100 * index + 25),
                    purpose="dc_curate",
                )
                all_calls.append(cc)
                note = " ".join(cc["response"]["content"].split())
                if note:
                    vec = tuple(float(x) for x in self.rule_embedder.rule(note))
                    new_cards.append(MemoryCard(f"dc_{index}", index, note, vec))
        elif self.method == "mm_expel":
            # ExpeL extracts insights from high-consensus trajectories (>=3/5) without visual verification
            if support >= 3 or self.open_task:
                ex_user = f"Question context:\n{q_text}\n\nSolved trajectory:\n{winning_trace}"
                if self.context_fits(EXPEL_EXTRACT_SYSTEM, ex_user, (), 180):
                    ec = self._call(
                        EXPEL_EXTRACT_SYSTEM,
                        ex_user,
                        (),
                        SamplingConfig(temperature=0.0, max_tokens=180, seed=self.seed + 100 * index + 26),
                        purpose="expel_extract",
                    )
                    all_calls.append(ec)
                    insight = " ".join(ec["response"]["content"].split())
                    if insight:
                        vec = tuple(float(x) for x in self.rule_embedder.rule(insight))
                        new_cards.append(MemoryCard(f"expel_{index}", index, insight, vec))
        elif self.method == "mm_remem":
            prev_txt = "\n".join(f"- {r['text']}" for r in retrieved) if retrieved else "(empty)"
            rm_user = (
                f"Retrieved memories:\n{prev_txt}\n\nCurrent question:\n{q_text}\n\n"
                f"Solved trajectory:\n{winning_trace}"
            )
            if self.context_fits(REMEM_REFINE_SYSTEM, rm_user, (), 220):
                rc = self._call(
                    REMEM_REFINE_SYSTEM,
                    rm_user,
                    (),
                    SamplingConfig(
                        temperature=0.0,
                        max_tokens=220,
                        seed=self.seed + 100 * index + 27,
                        output_schema=REMEM_SCHEMA,
                    ),
                    purpose="remem_refine",
                )
                all_calls.append(rc)
                try:
                    verdict = json.loads(rc["response"]["content"])
                    if verdict.get("action") == "ADD":
                        summary = " ".join(str(verdict.get("summary", "")).split())
                        if summary:
                            vec = tuple(float(x) for x in self.rule_embedder.rule(summary))
                            new_cards.append(MemoryCard(f"remem_{index}", index, summary, vec))
                except (ValueError, TypeError, AttributeError):
                    pass

        final_ans = (
            selection.positive.response.content
            if self.open_task
            else (boxed_final_answer(selection.positive.response.content) if raw_final_answer(selection.positive.response.content) else "")
        )
        row = {
            "sample_index": index,
            "sample_id": sample.sample_id,
            "dataset": sample.dataset,
            "competitor_method": self.method,
            "scaffold": self.scaffold,
            "pool10_run": pool10_run,
            "image_hashes": [sha256_file(p) for p in sample.image_paths],
            "memory_size_before": len(self.cards),
            "retrieved_cards": retrieved,
            "written_cards": [c.to_dict() for c in new_cards],
            "answer": "" if selection.positive.answer.startswith("__unparsed_") else selection.positive.answer,
            "final_answer": final_ans,
            "positive_role": selection.positive.role,
            "positive_roles": list(selection.positive_roles),
            "selection_reason": selection.reason,
            "calls": all_calls,
            "usage": self._usage(all_calls),
            "labels_read": False,
        }
        return row, new_cards

    def run(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        start = self._resume()
        self._write_manifest("running", start)
        for idx in range(start, len(self.samples)):
            try:
                row, new_cards = self._run_sample(self.samples[idx], idx)
            except Exception as exc:
                self._write_manifest(f"failed: {type(exc).__name__}: {exc}", idx)
                raise
            with self.predictions.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            if new_cards:
                with self.memory_file.open("a", encoding="utf-8") as mf:
                    for card in new_cards:
                        mf.write(json.dumps(card.to_dict(), ensure_ascii=False) + "\n")
                    mf.flush()
                    os.fsync(mf.fileno())
                self.cards.extend(new_cards)
            self._write_manifest("running", idx + 1)
            print(
                json.dumps(
                    {
                        "index": idx,
                        "method": self.method,
                        "sample_id": row["sample_id"],
                        "mem_before": row["memory_size_before"],
                        "retrieved": len(row["retrieved_cards"]),
                        "written": len(new_cards),
                    }
                ),
                flush=True,
            )
        self._write_manifest("completed", len(self.samples))
