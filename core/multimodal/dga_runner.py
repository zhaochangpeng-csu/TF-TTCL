"""MM-TTCL-DGA (v3): Disagreement-Grounded Cross-Document Rule Transfer & 3-Arm Auditor.

Implements the controlled 3-arm comparison on a single online stream with shared causal
Round-1 candidates (`labels_read=False`, strict `j < t` and `doc_id_j != doc_id_t`):
  - Arm A (`adaptive_sc10`): Stateless Adaptive SC@10 (unanimous R1 exits; disagreement
    draws 5 additional native candidates and pools all 10 votes).
  - Arm B (`memfree_audit`): Same-Budget Memory-Free Disagreement Audit (inspects ONLY the
    current image, question, leading competing R1 candidates, and a frozen generic visual
    audit checklist across 2 structured audit passes -> feeds grounded adjudication note
    into the Round-2 Audit Slot -> 5 sampled R2 candidates -> 10-vote pooling).
  - Arm C (`mm_ttcl_dga`): Disagreement-Grounded Cross-Document Rule Transfer. Shares the
    exact R1 candidates, Audit Slot, R2 solver, voting, and fallback with B, but retrieves
    causal cross-document rules (`j < t`, `doc_id_j != doc_id_t`, `image_hash_j != image_hash_t`)
    and verifies whether a rule specifically distinguishes the leading R1 disagreement on the
    current image (`can_resolve_disagreement=True` + grounded `current_image_field` +
    `visible_evidence`). Whenever NO rule passes, C directly reuses B's exact R2 candidates
    and final decision (lossless fallback, never inspecting B's correctness).

Preserves v1/v2 `rule_runner.py` and `sdc.py` completely untouched.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Sequence

from .image_ops import sha256_file
from .schema import GenerationResponse, MultimodalSample, SamplingConfig
from .tf_ttcl_direct_runner import raw_final_answer
from .tf_ttcl_direct_selection import ScoredCandidate

DGA_VERSION = "mm_ttcl_dga_v3"

DGA_SOLVER_SYSTEM = (
    "You are a careful visual document question answering assistant. "
    "Inspect the document image closely, locate the exact relevant field, row, column, header, "
    "footnote, or unit, and briefly explain your visual reading in 2-3 short sentences. "
    "Then put ONLY the exact concise answer copied or derived from the document inside \\boxed{...}. "
    "Do not include full sentences inside \\boxed{...}. Use exactly:\n"
    "Reasoning: <brief visual evidence>\n"
    "Final answer: \\boxed{<concise exact answer>}"
)

GENERIC_DOC_CHECKLIST = (
    "1. Verify the exact label/row/column header requested by the question (do not confuse subtotal vs. total, "
    "start vs. end date, sender vs. recipient, or adjacent rows/columns).\n"
    "2. Read exact characters, digits, punctuation, currency symbols, or units directly from the image pixels.\n"
    "3. Check headers, footers, titles, stamps, handwritten notes, and footnotes if the main body is ambiguous."
)

AUDIT_PASS1_SYSTEM = (
    "You are auditing a disagreement between candidate answers on a real document image. "
    "Inspect ONLY the current document image, the question, the leading competing candidate answers, "
    "and the generic visual checklist. Identify the exact visual region/field on the image where the "
    "answer appears, read the visible text/numbers carefully, and note what visual detail resolves "
    "the disagreement between the competing candidates. Return JSON only."
)

AUDIT_PASS2_SYSTEM = (
    "You are finalizing a concise, image-grounded visual adjudication instruction to resolve a "
    "disagreement between candidate answers on the current document image. Verify the located field "
    "and visible text directly against the current image pixels. Write ONE concise visual verification "
    "instruction telling the solver which exact field/header/line/unit on the current image to inspect "
    "to decide between the competing candidates. Do not mention any historical document. Return JSON only."
)

AUDIT_PASS1_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "located_field": {"type": "string"},
        "visible_evidence": {"type": "string"},
        "distinguishing_cue": {"type": "string"},
    },
    "required": ["located_field", "visible_evidence", "distinguishing_cue"],
    "additionalProperties": False,
}

AUDIT_PASS2_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "located_field": {"type": "string"},
        "visible_evidence": {"type": "string"},
        "adjudication_guidance": {"type": "string"},
    },
    "required": ["located_field", "visible_evidence", "adjudication_guidance"],
    "additionalProperties": False,
}

DGA_VERIFIER_SYSTEM = (
    "You are a strict disagreement-targeted cross-document verifier. "
    "Image 1 is the CURRENT document; Image 2 and the historical trajectory are from a DIFFERENT past document. "
    "You are given the current question, the leading competing candidate answers causing a disagreement on Image 1, "
    "and a candidate general inspection rule distilled from model self-consensus on the past document. "
    "Set can_resolve_disagreement=true ONLY IF: "
    "(1) the rule is genuinely grounded in Image 2 rather than hallucinated, AND "
    "(2) the rule specifically helps distinguish between the competing candidate answers on Image 1 "
    "(not merely vaguely related to the topic), AND "
    "(3) you can point to the exact visible field/region and concrete visual evidence on Image 1 where the rule applies. "
    "Never transfer specific numbers, dates, names, or answers from Image 2. Return JSON only."
)

DGA_VERIFIER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "can_resolve_disagreement": {"type": "boolean"},
        "current_image_field": {"type": "string"},
        "visible_evidence": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["can_resolve_disagreement", "current_image_field", "visible_evidence", "reason"],
    "additionalProperties": False,
}

DGA_RULE_DISTILL_SYSTEM = (
    "Distill ONE general, reusable document-inspection rule from this model self-consensus trajectory "
    "that helps avoid misreading similar layouts, forms, tables, or headers on FUTURE different documents. "
    "In 'condition', describe the general document layout/question pattern (e.g., reading a table row total, "
    "finding a form header date, disambiguating handwritten vs. printed fields). "
    "In 'rule', write ONE concrete visual-inspection instruction explaining how to align labels, headers, "
    "rows/columns, or units directly on the image. "
    "STRICTLY FORBIDDEN: any specific company/person names, exact numbers, dates, dollar amounts, "
    "quoted answer values, or the original question text. No question marks. Return JSON only."
)

DGA_RULE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "condition": {"type": "string"},
        "rule": {"type": "string"},
    },
    "required": ["condition", "rule"],
    "additionalProperties": False,
}

DGA_CONTENT_CHECK_SYSTEM = (
    "Check whether the candidate document rule leaks the original question, specific document entities "
    "(names, dates, IDs, specific dollar/number values), or a verbatim answer. Return JSON only."
)

DGA_CONTENT_CHECK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "leaks_specifics": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["leaks_specifics", "reason"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------------------
# Frozen Short-Answer Extraction, Clustering, and Official ANLS (offline only)
# ---------------------------------------------------------------------------

def extract_docvqa_short_answer(text: str) -> str:
    """Frozen deterministic short-answer extractor used identically across Arms A, B, C."""
    raw = raw_final_answer(text or "")
    if raw:
        cleaned = re.sub(r"\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}", r"\1", raw)
        cleaned = cleaned.replace("\\%", "%").replace("\\$", "$").replace("\\,", " ")
        return " ".join(cleaned.split()).strip()
    # Deterministic fallback: look for 'Final answer:' line or last non-empty short line
    m = re.search(r"final\s*answer\s*:\s*(.+)$", text or "", flags=re.IGNORECASE | re.MULTILINE)
    if m:
        val = m.group(1).strip().strip("`\"'* ")
        return " ".join(val.split())
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    if lines:
        last = re.sub(r"^(?:answer|final answer)\s*:\s*", "", lines[-1], flags=re.IGNORECASE).strip()
        if len(last.split()) <= 16:
            return " ".join(last.split())
    return ""


def normalize_docvqa_cluster_key(answer: str) -> str:
    """Frozen normalization for exact plurality clustering across Arms A, B, C."""
    s = " ".join((answer or "").strip().lower().split())
    s = s.strip("\"'`")
    if s.endswith(".") and not re.search(r"\b[a-z]\.$", s):
        s = s[:-1].strip()
    return s


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def compute_anls(prediction: str, ground_truths: Sequence[str], threshold: float = 0.5) -> float:
    """Official SP-DocVQA ANLS metric (ICDAR 2020): continuous score in [0.0, 1.0]."""
    p = " ".join((prediction or "").strip().lower().split())
    if not p or not ground_truths:
        return 0.0
    best = 0.0
    for g_raw in ground_truths:
        g = " ".join((g_raw or "").strip().lower().split())
        if not g:
            continue
        max_len = max(len(p), len(g))
        nls = 1.0 - (_levenshtein(p, g) / max_len) if max_len > 0 else 1.0
        score = nls if nls >= threshold else 0.0
        if score > best:
            best = score
    return best


def verify_real_ppl(resp: GenerationResponse) -> float:
    """Enforce real finite non-positive per-token logprobs and compute exact PPL."""
    if resp.finish_reason != "stop":
        raise ValueError(f"Non-stop finish_reason: {resp.finish_reason}")
    lps = resp.logprobs
    if not lps:
        raise ValueError("Missing real per-token logprobs")
    for lp in lps:
        if not isinstance(lp, (int, float)) or not math.isfinite(lp) or lp > 1e-6:
            raise ValueError(f"Invalid token logprob: {lp}")
    mean_nll = -sum(min(0.0, float(x)) for x in lps) / len(lps)
    return math.exp(mean_nll)


@dataclass(frozen=True)
class ClusterDecision:
    winning_key: str
    winning_answer: str
    winning_role: str
    winning_trace: str
    support: int
    total_candidates: int
    unanimous: bool
    reason: str
    cluster_counts: dict[str, int]
    top_competing: tuple[dict[str, Any], ...]


def select_docvqa_consensus(cands: Sequence[ScoredCandidate]) -> ClusterDecision:
    """Cluster normalized short answers; plurality wins, ties broken by min generation PPL."""
    if not cands:
        raise ValueError("Empty candidate list")
    groups: dict[str, list[ScoredCandidate]] = {}
    for c in cands:
        key = normalize_docvqa_cluster_key(c.answer)
        if not key:
            key = f"__unparsed_{c.role}__"
        groups.setdefault(key, []).append(c)

    ranked = sorted(
        groups.items(),
        key=lambda kv: (
            -len(kv[1]),
            min(x.ppl for x in kv[1]),
            kv[0],
        ),
    )
    win_key, win_list = ranked[0]
    best_cand = min(win_list, key=lambda x: (x.ppl, x.role))
    counts = {k: len(v) for k, v in ranked}
    unanimous = (len(win_list) == len(cands)) and (not win_key.startswith("__unparsed_"))

    top_comp: list[dict[str, Any]] = []
    for k, members in ranked[:3]:
        rep = min(members, key=lambda x: (x.ppl, x.role))
        top_comp.append({
            "normalized_key": k,
            "display_answer": rep.answer if not k.startswith("__unparsed_") else "(unparsed)",
            "votes": len(members),
            "min_ppl": round(rep.ppl, 4),
            "snippet": " ".join(rep.response.content.split())[:260],
        })

    if unanimous:
        reason = "unanimous"
    elif len(ranked) > 1 and len(ranked[0][1]) == len(ranked[1][1]):
        reason = "tied_cluster_min_ppl"
    else:
        reason = "plurality_cluster"

    return ClusterDecision(
        winning_key=win_key,
        winning_answer="" if win_key.startswith("__unparsed_") else best_cand.answer,
        winning_role=best_cand.role,
        winning_trace=best_cand.response.content,
        support=len(win_list),
        total_candidates=len(cands),
        unanimous=unanimous,
        reason=reason,
        cluster_counts=counts,
        top_competing=tuple(top_comp),
    )


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb)))


def deterministic_seed(base_seed: int, sample_id: str, tag: str, attempt: int = 0) -> int:
    digest = hashlib.sha256(f"{base_seed}|{sample_id}|{tag}|{attempt}".encode("utf-8")).digest()[:4]
    return int.from_bytes(digest, "big") & 0x7FFFFFFF


def scrub_rule_text(condition: str, rule: str, original_question: str) -> tuple[str, str] | None:
    """Deterministic hygiene filter: no question marks, no verbatim question, no exact numbers/dates."""
    c = " ".join((condition or "").split()).strip()
    r = " ".join((rule or "").split()).strip()
    if len(c) < 8 or len(r) < 18:
        return None
    if "?" in c or "?" in r:
        return None
    q_norm = " ".join((original_question or "").lower().split())
    if len(q_norm) >= 16 and q_norm in f"{c} {r}".lower():
        return None
    # Reject explicit currency/year/multi-digit literals that risk entity leakage
    if re.search(r"(\$\s*\d|\b\d{3,}\b|\b\d+/\d+/\d+\b)", r):
        return None
    return c, r


def _usage_of_calls(calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ptok = ctok = 0
    lat = 0.0
    for cl in calls:
        resp = cl.get("response") or {}
        ptok += int(resp.get("prompt_tokens", 0))
        ctok += int(resp.get("completion_tokens", 0))
        lat += float(resp.get("latency_seconds", 0.0))
    return {
        "calls": len(calls),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "latency_seconds": round(lat, 3),
    }


class ThreeArmDGARunner:
    """Paired 3-arm online runner (Arm A: SC@10, Arm B: MemFree Audit, Arm C: MM-TTCL-DGA)."""

    def __init__(
        self,
        backend: Any,
        embedder: Any,
        *,
        seed: int = 0,
        candidate_max_tokens: int = 1024,
        min_cosine: float = 0.25,
        top_k_retrieve: int = 3,
        max_verified_rules: int = 1,
        max_workers: int = 5,
    ) -> None:
        self.backend = backend
        self.embedder = embedder
        self.seed = seed
        self.candidate_max_tokens = candidate_max_tokens
        self.min_cosine = min_cosine
        self.top_k_retrieve = top_k_retrieve
        self.max_verified_rules = max_verified_rules
        self.max_workers = max_workers

    def _generate_candidate(
        self,
        sample: MultimodalSample,
        role: str,
        system: str,
        sampled: bool,
        seed_tag: str,
    ) -> tuple[ScoredCandidate, dict[str, Any]]:
        user = f"Question: {sample.question}"
        max_retries = 3
        resp: GenerationResponse | None = None
        sampling: SamplingConfig | None = None
        for attempt in range(max_retries + 1):
            temp = 0.7 if (sampled or attempt > 0) else 0.0
            top_p = 0.9 if (sampled or attempt > 0) else None
            pp = (1.5 if attempt >= 2 else 1.0) if attempt > 0 else None
            s_val = deterministic_seed(self.seed, sample.sample_id, seed_tag, attempt)
            sampling = SamplingConfig(
                temperature=temp,
                top_p=top_p,
                max_tokens=self.candidate_max_tokens,
                seed=s_val,
                request_logprobs=True,
                presence_penalty=pp,
            )
            resp = self.backend.generate(system, user, sample.image_paths, sampling)
            if resp.finish_reason == "stop":
                break
            if attempt == max_retries:
                raise ValueError(f"Truncated {role} on {sample.sample_id}: {resp.finish_reason}")
        assert resp is not None and sampling is not None
        ppl = verify_real_ppl(resp)
        short = extract_docvqa_short_answer(resp.content)
        sc = ScoredCandidate(role=role, answer=short, ppl=ppl, response=resp)
        rec = {
            "role": role,
            "purpose": "candidate",
            "model": getattr(self.backend, "model_name", "unknown"),
            "image_hashes": [sha256_file(p) for p in sample.image_paths],
            "sampling": asdict(sampling),
            "response": asdict(resp),
            "extracted_answer": short,
            "normalized_key": normalize_docvqa_cluster_key(short),
            "ppl": round(ppl, 6),
        }
        return sc, rec

    def _run_batch(
        self,
        sample: MultimodalSample,
        system: str,
        specs: Sequence[tuple[str, bool, str]],
    ) -> tuple[list[ScoredCandidate], list[dict[str, Any]]]:
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(specs))) as ex:
            res = list(
                ex.map(
                    lambda sp: self._generate_candidate(sample, sp[0], system, sp[1], sp[2]),
                    specs,
                )
            )
        return [x[0] for x in res], [x[1] for x in res]

    def _format_disagreement_block(self, r1_dec: ClusterDecision) -> str:
        lines = ["Round-1 competing candidate answers:"]
        for i, comp in enumerate(r1_dec.top_competing, start=1):
            lines.append(
                f"  Candidate {i}: '{comp['display_answer']}' ({comp['votes']}/5 votes, min PPL={comp['min_ppl']}) "
                f"— excerpt: {comp['snippet']}"
            )
        return "\n".join(lines)

    def _format_audit_slot_system(self, guidance: str, provenance_note: str) -> str:
        return (
            f"{DGA_SOLVER_SYSTEM}\n\n"
            f"<VISUAL_ADJUDICATION_NOTE ({provenance_note})>\n"
            f"{guidance}\n"
            f"</VISUAL_ADJUDICATION_NOTE>\n"
            "Verify the exact pixels on the current document image before giving your final \\boxed{...} answer."
        )

    def _run_json_call(
        self,
        purpose: str,
        sample: MultimodalSample,
        system: str,
        user: str,
        image_paths: Sequence[str],
        schema: dict[str, Any],
        seed_tag: str,
        max_tokens: int = 320,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        sampling = SamplingConfig(
            temperature=0.0,
            max_tokens=max_tokens,
            seed=deterministic_seed(self.seed, sample.sample_id, seed_tag, 0),
            output_schema=schema,
        )
        resp = self.backend.generate(system, user, list(image_paths), sampling)
        rec = {
            "purpose": purpose,
            "model": getattr(self.backend, "model_name", "unknown"),
            "image_hashes": [sha256_file(p) for p in image_paths],
            "sampling": asdict(sampling),
            "response": asdict(resp),
        }
        parsed = None
        if resp.finish_reason == "stop":
            try:
                parsed = json.loads(resp.content)
            except Exception:
                parsed = None
        return parsed, rec

    def _retrieve_cross_doc_causal(
        self,
        sample: MultimodalSample,
        sample_index: int,
        doc_id: str,
        curr_img_hash: str,
        memory: Sequence[dict[str, Any]],
    ) -> list[tuple[float, dict[str, Any]]]:
        causal = [
            m for m in memory
            if int(m["sample_index"]) < sample_index
            and str(m.get("doc_id", "")) != doc_id
            and str(m.get("image_hash", "")) != curr_img_hash
        ]
        if not causal:
            return []
        q_vec = self.embedder.query(sample.question, "image_text", sample.image_paths[0])
        scored = [(_cosine(q_vec, m["vector"]), m) for m in causal]
        scored = [(s, m) for s, m in scored if s >= self.min_cosine]
        scored.sort(key=lambda x: (-x[0], int(x[1]["sample_index"])))
        return scored[: self.top_k_retrieve]

    def _distill_post_decision_rule(
        self,
        sample: MultimodalSample,
        sample_index: int,
        doc_id: str,
        curr_img_hash: str,
        c_dec: ClusterDecision,
        block: str,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Strictly post-decision model self-consensus rule distillation (labels_read=False)."""
        write_calls: list[dict[str, Any]] = []
        # Write only on strong self-consensus (5/5 unanimous OR >=7/10 resolved disagreement)
        eligible = c_dec.unanimous or (c_dec.total_candidates == 10 and c_dec.support >= 7)
        if not eligible or not c_dec.winning_answer:
            return None, write_calls

        s_user = (
            f"Document question: {sample.question}\n"
            f"Model self-consensus reasoning ({c_dec.support}/{c_dec.total_candidates} votes):\n"
            f"{c_dec.winning_trace[:900]}\n"
            "Return JSON with keys 'condition' and 'rule'."
        )
        obj, cl1 = self._run_json_call(
            "c_rule_distill", sample, DGA_RULE_DISTILL_SYSTEM, s_user,
            [sample.image_paths[0]], DGA_RULE_SCHEMA, "c_distill", max_tokens=256,
        )
        write_calls.append(cl1)
        if not obj:
            return None, write_calls

        scrubbed = scrub_rule_text(obj.get("condition", ""), obj.get("rule", ""), sample.question)
        if scrubbed is None:
            return None, write_calls
        cond, rule_txt = scrubbed

        chk_user = (
            f"Original question: {sample.question}\n"
            f"Candidate condition: {cond}\nCandidate rule: {rule_txt}\n"
            "Does this rule leak the original question, specific entities/numbers, or a verbatim answer?"
        )
        chk, cl2 = self._run_json_call(
            "c_rule_leak_check", sample, DGA_CONTENT_CHECK_SYSTEM, chk_user,
            [], DGA_CONTENT_CHECK_SCHEMA, "c_leak", max_tokens=160,
        )
        write_calls.append(cl2)
        if not chk or chk.get("leaks_specifics") is not False:
            return None, write_calls

        full_text = f"Condition: {cond}; Rule: {rule_txt}"
        vec = list(map(float, self.embedder.rule(full_text)))
        entry = {
            "rule_id": f"dga_{sample_index}",
            "sample_index": sample_index,
            "sample_id": sample.sample_id,
            "doc_id": doc_id,
            "block": block,
            "provenance": "model_self_consensus",
            "consensus_support": f"{c_dec.support}/{c_dec.total_candidates}",
            "condition": cond,
            "rule": rule_txt,
            "text": full_text,
            "image_path": sample.image_paths[0],
            "image_hash": curr_img_hash,
            "trajectory": c_dec.winning_trace[:900],
            "vector": vec,
        }
        return entry, write_calls

    def run_episode(
        self,
        sample: MultimodalSample,
        sample_index: int,
        doc_id: str,
        block: str,
        memory: Sequence[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Execute one strictly causal episode across Arms A, B, C with shared Round-1."""
        sample.validate_images()
        curr_img_hash = sha256_file(sample.image_paths[0])

        # 1) Shared Causal Round-1 (generated ONCE, reused identically by A, B, C)
        r1_specs = [
            ("r1_teacher", False, "r1_0"),
            ("r1_student_1", True, "r1_1"),
            ("r1_student_2", True, "r1_2"),
            ("r1_student_3", True, "r1_3"),
            ("r1_student_4", True, "r1_4"),
        ]
        r1_cands, r1_calls = self._run_batch(sample, DGA_SOLVER_SYSTEM, r1_specs)
        r1_dec = select_docvqa_consensus(r1_cands)

        if r1_dec.unanimous:
            # All 3 arms exit identically on unanimous Round-1
            dec_a = dec_b = dec_c = r1_dec
            r2_a_calls: list[dict[str, Any]] = []
            b_audit_calls: list[dict[str, Any]] = []
            r2_b_calls: list[dict[str, Any]] = []
            c_verify_calls: list[dict[str, Any]] = []
            c_audit_calls: list[dict[str, Any]] = []
            r2_c_calls: list[dict[str, Any]] = []
            c_retrieved: list[dict[str, Any]] = []
            c_passed_rules: list[dict[str, Any]] = []
            c_fallback_to_b = True
            c_injected = False
            b_guidance = ""
            c_guidance = ""
        else:
            disagreement_txt = self._format_disagreement_block(r1_dec)

            # 2) Arm A: Stateless Adaptive SC@10 (5 extra native samples -> 10-vote pool)
            r2_a_specs = [(f"r2a_student_{i}", True, f"r2a_{i}") for i in range(1, 6)]
            r2_a_cands, r2_a_calls = self._run_batch(sample, DGA_SOLVER_SYSTEM, r2_a_specs)
            dec_a = select_docvqa_consensus([*r1_cands, *r2_a_cands])

            # 3) Arm B: Same-Budget Memory-Free Disagreement Audit (current image ONLY, 2 audit passes)
            b_audit_calls = []
            b_p1_user = (
                f"Question: {sample.question}\n\n"
                f"{disagreement_txt}\n\n"
                f"Generic visual inspection checklist:\n{GENERIC_DOC_CHECKLIST}"
            )
            b_p1, cl_b1 = self._run_json_call(
                "b_audit_pass1", sample, AUDIT_PASS1_SYSTEM, b_p1_user,
                [sample.image_paths[0]], AUDIT_PASS1_SCHEMA, "b_audit_1", max_tokens=280,
            )
            b_audit_calls.append(cl_b1)

            b_p1_summary = (
                f"Pass-1 located field: {b_p1.get('located_field', '')}\n"
                f"Pass-1 visible evidence: {b_p1.get('visible_evidence', '')}\n"
                f"Pass-1 distinguishing cue: {b_p1.get('distinguishing_cue', '')}"
                if b_p1 else "Pass-1 audit unavailable; re-check image directly."
            )
            b_p2_user = (
                f"Question: {sample.question}\n\n"
                f"{disagreement_txt}\n\n"
                f"Initial visual check:\n{b_p1_summary}\n\n"
                "Re-verify directly on the current image and write ONE concise visual adjudication instruction."
            )
            b_p2, cl_b2 = self._run_json_call(
                "b_audit_pass2", sample, AUDIT_PASS2_SYSTEM, b_p2_user,
                [sample.image_paths[0]], AUDIT_PASS2_SCHEMA, "b_audit_2", max_tokens=280,
            )
            b_audit_calls.append(cl_b2)
            if b_p2 and b_p2.get("adjudication_guidance"):
                b_guidance = (
                    f"Located field: {b_p2.get('located_field', '')}\n"
                    f"Visible evidence: {b_p2.get('visible_evidence', '')}\n"
                    f"Check instruction: {b_p2.get('adjudication_guidance', '')}"
                )
            else:
                b_guidance = GENERIC_DOC_CHECKLIST

            b_sys = self._format_audit_slot_system(b_guidance, "memory-free current-image audit")
            r2_bc_specs = [(f"r2_student_{i}", True, f"r2bc_{i}") for i in range(1, 6)]
            r2_b_cands, r2_b_calls = self._run_batch(sample, b_sys, r2_bc_specs)
            dec_b = select_docvqa_consensus([*r1_cands, *r2_b_cands])

            # 4) Arm C: MM-TTCL-DGA (Cross-Document Disagreement-Targeted Verification + Shared Audit Slot)
            c_verify_calls = []
            c_audit_calls = []
            c_retrieved_scored = self._retrieve_cross_doc_causal(
                sample, sample_index, doc_id, curr_img_hash, memory
            )
            c_retrieved = [
                {
                    "rule_id": m["rule_id"],
                    "source_sample_index": int(m["sample_index"]),
                    "source_doc_id": m["doc_id"],
                    "cosine": round(sim, 4),
                }
                for sim, m in c_retrieved_scored
            ]
            c_passed_rules = []
            for ord_k, (sim, rule) in enumerate(c_retrieved_scored):
                if len(c_passed_rules) >= self.max_verified_rules:
                    break
                v_user = (
                    f"Current question: {sample.question}\n\n"
                    f"{disagreement_txt}\n\n"
                    f"Candidate historical rule (provenance: model self-consensus from a DIFFERENT past document):\n"
                    f"{rule['text']}\n\n"
                    f"Image 1 is the CURRENT document. Image 2 and trajectory below are from the past document "
                    f"(use ONLY to verify rule grounding, NEVER copy values from Image 2):\n"
                    f"{str(rule.get('trajectory', ''))[:700]}"
                )
                imgs = [sample.image_paths[0]]
                if rule.get("image_path") and Path(rule["image_path"]).is_file():
                    imgs.append(rule["image_path"])
                v_obj, cl_v = self._run_json_call(
                    "c_dga_verify", sample, DGA_VERIFIER_SYSTEM, v_user,
                    imgs, DGA_VERIFIER_SCHEMA, f"c_ver_{ord_k}", max_tokens=280,
                )
                cl_v["rule_id"] = rule["rule_id"]
                cl_v["source_doc_id"] = rule["doc_id"]
                cl_v["cosine"] = round(sim, 4)
                c_verify_calls.append(cl_v)
                if (
                    v_obj
                    and v_obj.get("can_resolve_disagreement") is True
                    and len(str(v_obj.get("current_image_field", "")).strip()) >= 3
                    and len(str(v_obj.get("visible_evidence", "")).strip()) >= 5
                ):
                    c_passed_rules.append({
                        "rule_id": rule["rule_id"],
                        "source_sample_index": int(rule["sample_index"]),
                        "source_doc_id": rule["doc_id"],
                        "source_image_hash": rule["image_hash"],
                        "provenance": rule.get("provenance", "model_self_consensus"),
                        "cosine": round(sim, 4),
                        "text": rule["text"],
                        "current_image_field": str(v_obj["current_image_field"]).strip(),
                        "visible_evidence": str(v_obj["visible_evidence"]).strip(),
                    })

            if not c_passed_rules:
                # EXACT LOSSLESS FALLBACK: C directly reuses B's exact Round-2 candidates & decision!
                c_fallback_to_b = True
                c_injected = False
                dec_c = dec_b
                r2_c_calls = []
                c_guidance = b_guidance
            else:
                # Run the IDENTICAL Audit-Pass2 slot & 5-candidate Round-2 solver (strictly isolated: NO Image 2 / trace!)
                c_fallback_to_b = False
                c_injected = True
                rule_block = "\n".join(
                    f"- ({r['provenance']}) {r['text']} | Current-image field: {r['current_image_field']} | Visible cue: {r['visible_evidence']}"
                    for r in c_passed_rules
                )
                c_p2_user = (
                    f"Question: {sample.question}\n\n"
                    f"{disagreement_txt}\n\n"
                    f"Grounded cross-document inspection guidance (historical values excluded):\n{rule_block}\n\n"
                    "Verify directly on the CURRENT image pixels only and write ONE concise visual adjudication instruction."
                )
                c_p2, cl_c2 = self._run_json_call(
                    "c_audit_pass2", sample, AUDIT_PASS2_SYSTEM, c_p2_user,
                    [sample.image_paths[0]], AUDIT_PASS2_SCHEMA, "c_audit_2", max_tokens=280,
                )
                c_audit_calls.append(cl_c2)
                if c_p2 and c_p2.get("adjudication_guidance"):
                    c_guidance = (
                        f"Located field: {c_p2.get('located_field', '')}\n"
                        f"Visible evidence: {c_p2.get('visible_evidence', '')}\n"
                        f"Check instruction: {c_p2.get('adjudication_guidance', '')}"
                    )
                else:
                    c_guidance = rule_block

                c_sys = self._format_audit_slot_system(
                    c_guidance, "cross-document model_self_consensus + current-image audit"
                )
                # Identical Round-2 candidate seeds as Arm B!
                r2_c_cands, r2_c_calls = self._run_batch(sample, c_sys, r2_bc_specs)
                dec_c = select_docvqa_consensus([*r1_cands, *r2_c_cands])

        # 5) Strictly Post-Decision Causal Write for Arm C (after dec_c is frozen; labels_read=False)
        new_rule, c_write_calls = self._distill_post_decision_rule(
            sample, sample_index, doc_id, curr_img_hash, dec_c, block
        )

        # Standalone deployment cost accounting vs. shared execution cost accounting
        standalone_a = _usage_of_calls([*r1_calls, *r2_a_calls])
        standalone_b = _usage_of_calls([*r1_calls, *b_audit_calls, *r2_b_calls])
        if r1_dec.unanimous:
            standalone_c_calls = [*r1_calls, *c_write_calls]
        elif c_fallback_to_b:
            standalone_c_calls = [*r1_calls, *c_verify_calls, *b_audit_calls, *r2_b_calls, *c_write_calls]
        else:
            standalone_c_calls = [*r1_calls, *c_verify_calls, *c_audit_calls, *r2_c_calls, *c_write_calls]
        standalone_c = _usage_of_calls(standalone_c_calls)
        shared_actual = _usage_of_calls(
            [*r1_calls, *r2_a_calls, *b_audit_calls, *r2_b_calls, *c_verify_calls, *c_audit_calls, *r2_c_calls, *c_write_calls]
        )

        record = {
            "version": DGA_VERSION,
            "sample_index": sample_index,
            "sample_id": sample.sample_id,
            "doc_id": doc_id,
            "block": block,
            "question": sample.question,
            "image_sha256": curr_img_hash,
            "labels_read": False,
            "memory_size_before": len(memory),
            "r1_unanimous": r1_dec.unanimous,
            "r1_support": r1_dec.support,
            "r1_decision": asdict(r1_dec),
            "arms": {
                "A_adaptive_sc10": {
                    "answer": dec_a.winning_answer,
                    "normalized_key": dec_a.winning_key,
                    "support": dec_a.support,
                    "total_candidates": dec_a.total_candidates,
                    "reason": dec_a.reason,
                    "cluster_counts": dec_a.cluster_counts,
                    "standalone_usage": standalone_a,
                },
                "B_memfree_audit": {
                    "answer": dec_b.winning_answer,
                    "normalized_key": dec_b.winning_key,
                    "support": dec_b.support,
                    "total_candidates": dec_b.total_candidates,
                    "reason": dec_b.reason,
                    "cluster_counts": dec_b.cluster_counts,
                    "audit_guidance": b_guidance,
                    "standalone_usage": standalone_b,
                },
                "C_mm_ttcl_dga": {
                    "answer": dec_c.winning_answer,
                    "normalized_key": dec_c.winning_key,
                    "support": dec_c.support,
                    "total_candidates": dec_c.total_candidates,
                    "reason": dec_c.reason,
                    "cluster_counts": dec_c.cluster_counts,
                    "retrieved": c_retrieved,
                    "injected": c_injected,
                    "fallback_to_B": c_fallback_to_b,
                    "passed_rules": c_passed_rules,
                    "audit_guidance": c_guidance,
                    "written_rule_id": new_rule["rule_id"] if new_rule else None,
                    "standalone_usage": standalone_c,
                },
            },
            "shared_actual_usage": shared_actual,
            "raw_calls": {
                "r1_shared": r1_calls,
                "r2_A": r2_a_calls,
                "b_audit": b_audit_calls,
                "r2_B": r2_b_calls,
                "c_verify": c_verify_calls,
                "c_audit": c_audit_calls,
                "r2_C": r2_c_calls,
                "c_write": c_write_calls,
            },
        }
        return record, new_rule
