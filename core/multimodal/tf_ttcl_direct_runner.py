"""Four paired, label-blind arms for faithful TF-TTCL multimodal transfer.

The full arm changes only answering inputs from text to original image + text.
It uses the original closed/open selection rules, generation PPL, textual
positive/negative rules, and online cosine retrieval. No answer refinement,
image augmentation, verification, or trust gating occurs here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .answers import normalize_answer
from .image_ops import sha256_file
from .prompts import format_question
from .schema import MultimodalSample, SamplingConfig
from .tf_ttcl_direct_selection import ScoredCandidate, select_closed, select_open, select_open_fixed_threshold
from .tf_ttcl_text_embedding import cosine


VERSION = "tf_ttcl_mm_direct_v2"
OPEN_VERSION = "tf_ttcl_mm_direct_textvqa_open_v3_agriculture_prompt_adapted"
DOCVQA_OPEN_VERSION = "tf_ttcl_mm_direct_docvqa_open_v1"
MATHVISTA_OPEN_VERSION = "tf_ttcl_mm_direct_mathvista_freeform_open_v1"
MATHVISTA_CLOSED_VERSION = "tf_ttcl_mm_direct_mathvista_mc_v1"
CHARTQA_VERSION = "tf_ttcl_mm_direct_chartqa_boxed_v1"
CLOSED_DATASETS = frozenset(("scienceqa_img", "mathvista_mc", "geometry3k_mc", "screenspot_mc", "visconv_mc"))
BOXED_OPEN_DATASETS = frozenset(("chartqa",))
OPEN_DATASETS = frozenset(("textvqa", "docvqa", "mathvista_freeform"))
ARMS = ("greedy", "vote_no_rewrite", "select_no_memory", "tf_ttcl_mm_direct")
TEACHER_SYSTEM = ("You are a careful visual question answering teacher. First write two short "
                  "sentences explaining the evidence and inference; say if the image is not "
                  "needed. Never output just an option letter. Use exactly these two sections:\n"
                  "Reasoning: <two short sentences>\nFinal answer: \\boxed{<one option letter>}.")
STUDENT_SYSTEM = ("You are a visual question answering student. Independently write two short "
                  "sentences explaining the evidence and inference; say if the image is not "
                  "needed. Never output just an option letter. Use exactly these two sections:\n"
                  "Reasoning: <two short sentences>\nFinal answer: \\boxed{<one option letter>}.")
TEACHER_SYSTEM_CHARTQA = (
    "You are a careful chart and visual data reasoning teacher. First write two to three short "
    "sentences reading the exact relevant labels, axes, legend entries, and values directly from "
    "the chart and showing any calculation step by step. Never output just the final value "
    "without reasoning. Use exactly these two sections:\n"
    "Reasoning: <two to three short sentences>\n"
    "Final answer: \\boxed{<short exact number, percentage, or text answer>}."
)
STUDENT_SYSTEM_CHARTQA = (
    "You are a chart and visual data reasoning student. Independently write two to three short "
    "sentences reading the exact relevant labels, axes, legend entries, and values directly from "
    "the chart and showing any calculation step by step. Never output just the final value "
    "without reasoning. Use exactly these two sections:\n"
    "Reasoning: <two to three short sentences>\n"
    "Final answer: \\boxed{<short exact number, percentage, or text answer>}."
)
# The original repository has domain-specific open prompts, but no TextVQA
# prompt. These files adapt the original agriculture factoid/list/definition
# routing to visual questions; they are not presented as verbatim originals.
_OPEN_ACTOR_ROOT = Path(__file__).resolve().parent / "prompts_open"
TEACHER_SYSTEM_OPEN = (_OPEN_ACTOR_ROOT / "teacher.md").read_text(encoding="utf-8")
STUDENT_SYSTEM_OPEN = (_OPEN_ACTOR_ROOT / "student.md").read_text(encoding="utf-8")
TUTOR_SYSTEM_OPEN = (_OPEN_ACTOR_ROOT / "tutor.md").read_text(encoding="utf-8")
TUTOR_SYSTEM = ("Rewrite only the question text into four semantically equivalent phrasings. "
                "Preserve entities, numbers, negation, comparisons, image references, and the "
                "question target. Do not answer, add facts, or describe any image. Return JSON "
                "only: {\"questions\":[\"...\",\"...\",\"...\",\"...\"]}.")
RULE_HEADER = ("<BEGIN_RULES>\nLEARNED RULES (from previous problem-solving experience)\n"
               "Apply these rules when solving similar problems:\n"
               "[POSITIVE PATTERNS - What works well]\n{positive}\n"
               "[NEGATIVE PATTERNS - What to avoid]\n{negative}\n<END_RULES>")
_PROMPT_ROOT = Path(__file__).resolve().parents[1] / "source/prompts/close/rule"
POSITIVE_TEMPLATE = (_PROMPT_ROOT / "positive/single_extract.md").read_text(encoding="utf-8")
NEGATIVE_TEMPLATE = (_PROMPT_ROOT / "negative/single_extract.md").read_text(encoding="utf-8")
_OPEN_PROMPT_ROOT = Path(__file__).resolve().parents[1] / "source/prompts/open/rule"
POSITIVE_TEMPLATE_OPEN = (_OPEN_PROMPT_ROOT / "positive/single_extract.md").read_text(encoding="utf-8")
NEGATIVE_TEMPLATE_OPEN = (_OPEN_PROMPT_ROOT / "negative/single_extract.md").read_text(encoding="utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                  separators=(",", ":")).encode()).hexdigest()


def split_question_clause(question: str) -> tuple[str, str]:
    """Keep ScienceQA context/hint byte-identical; Tutor sees only the question clause."""
    prefix, separator, clause = question.rpartition("\n\nQuestion:\n")
    return (prefix + separator, clause) if separator else ("", question)


def parse_variants(text: str, question: str) -> list[str]:
    """Keep exactly four question-only variants; log original-text fallbacks."""
    try:
        payload = json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())
        raw = payload.get("questions", []) if isinstance(payload, dict) else payload
    except (ValueError, TypeError, AttributeError):
        raw = []
    variants: list[str] = []
    source_numbers = sorted(re.findall(r"\d+(?:\.\d+)?", question))
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, str):
            continue
        variant = item.strip()
        if (variant and variant != question and len(variant) <= max(3 * len(question), 300)
                and sorted(re.findall(r"\d+(?:\.\d+)?", variant)) == source_numbers
                and variant not in variants):
            variants.append(variant)
        if len(variants) == 4:
            break
    return (variants + [question] * 4)[:4]


def parse_open_variants(text: str, question: str) -> list[str]:
    """Original TA XML/probability ranking, adapted to exactly four students."""
    patterns = (
        re.compile(r'<response>\s*<text>(.*?)</text>\s*<probability>([\d.]+)</probability>\s*</response>', re.I | re.S),
        re.compile(r'<response>\s*<probability>([\d.]+)</probability>\s*<text>(.*?)</text>\s*</response>', re.I | re.S),
    )
    parsed = []
    for index, pattern in enumerate(patterns):
        for match in pattern.finditer(text):
            variant, score = (match.group(1), match.group(2)) if index == 0 else (match.group(2), match.group(1))
            variant = re.sub(r'\\boxed\{[^}]*\}', '', variant).strip()
            try:
                probability = max(0.0, min(1.0, float(score)))
            except ValueError:
                probability = 0.5
            if variant:
                parsed.append((variant, probability))
    if not parsed:
        numbered = re.findall(r'^\s*(?:\d+[.)]\s*|\(\d+\)\s*)(.+)$', text, flags=re.M)
        parsed = [(re.sub(r'\\boxed\{[^}]*\}', '', variant).strip(), max(0.1, 1.0-i*0.1))
                  for i, variant in enumerate(numbered) if len(variant.strip()) > 10]
    result = []
    for variant, _ in sorted(parsed, key=lambda item: -item[1]):
        if variant and variant not in result:
            result.append(variant)
        if len(result) == 4:
            break
    return (result + [question] * 4)[:4]


def has_reasoning_before_final(text: str) -> bool:
    """Do not require a literal heading; require actual prose before the answer."""
    marker = re.search(r"(?i)final answer\s*:", text)
    if not marker:
        return False
    prefix = text[:marker.start()].strip()
    return len(prefix) >= 25 and len(prefix.split()) >= 8


def raw_final_answer(text: str) -> str:
    """Extract an explicitly marked answer; do not fabricate model output."""
    boxed = []
    for match in re.finditer(r"\\boxed\{", text):
        start, depth = match.end(), 1
        for pos in range(start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
                if depth == 0:
                    boxed.append(text[start:pos].strip())
                    break
    if boxed:
        return boxed[-1]
    lines = re.findall(r"(?im)^\s*final answer\s*[:：]\s*(.+?)\s*$", text)
    return lines[-1].strip() if lines else ""


def boxed_final_answer(text: str) -> str:
    answer = raw_final_answer(text)
    if not answer or answer.count("{") != answer.count("}"):
        raise ValueError("Missing or unboxable final answer")
    return "\\boxed{" + answer + "}"


def normalize_boxed_open_answer(text: str) -> str:
    """Normalize short boxed open-ended values (e.g., ChartQA numbers, percentages, labels)."""
    cleaned = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", text or "")
    cleaned = cleaned.replace("\\%", "%").replace("\\$", "$").strip()
    cleaned = re.sub(r"\s+", " ", cleaned).rstrip(".").strip()
    if not cleaned:
        return ""
    low = cleaned.lower()
    num_candidate = low.lstrip("$").rstrip("%").replace(",", "").strip()
    try:
        val = float(num_candidate)
        if math.isfinite(val):
            canon = str(int(val)) if val.is_integer() else f"{val:g}"
            prefix = "$" if low.startswith("$") else ""
            suffix = "%" if low.endswith("%") else ""
            return f"{prefix}{canon}{suffix}"
    except ValueError:
        pass
    return low


@dataclass(frozen=True)
class TextRule:
    rule_id: str
    kind: str
    sample_index: int
    text: str
    vector: tuple[float, ...]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TextRule":
        return cls(data["rule_id"], data["kind"], int(data["sample_index"]),
                   data["text"], tuple(data["vector"]))


def retrieve_rules(rules: Sequence[TextRule], query_vector: tuple[float, ...],
                   sample_index: int, top_k: int = 30) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {"positive": [], "negative": []}
    for kind in result:
        eligible = [rule for rule in rules if rule.kind == kind and rule.sample_index < sample_index]
        ranked = sorted(eligible, key=lambda rule: (-cosine(query_vector, rule.vector),
                                                    rule.sample_index, rule.rule_id))[:top_k]
        result[kind] = [{"rule_id": rule.rule_id, "sample_index": rule.sample_index,
                         "text": rule.text, "similarity": cosine(query_vector, rule.vector)}
                        for rule in ranked]
    return result


def _rule_prompt(retrieved: dict[str, list[dict[str, Any]]]) -> str:
    if not any(retrieved.values()):
        return ""
    return RULE_HEADER.format(
        positive="\n".join(item["text"] for item in retrieved["positive"]),
        negative="\n".join(item["text"] for item in retrieved["negative"]),
    )


class DirectRunner:
    def __init__(self, backend, embedder, samples: Sequence[MultimodalSample],
                 output: Path, input_sha256: str, model_revision: str,
                 embedding_revision: str, seed: int = 0, rewrite_mode: str = 'baseline',
                 open_partition: str = 'top_half', rule_top_k_each: int = 30) -> None:
        if not samples or len({sample.sample_id for sample in samples}) != len(samples):
            raise ValueError("Need nonempty ordered samples with unique IDs")
        if len({sample.dataset for sample in samples}) != 1:
            raise ValueError("Mixed datasets are not allowed")
        if rewrite_mode not in ('baseline', 'none', 'text', 'image', 'both'):
            raise ValueError('Invalid rewrite mode')
        if rewrite_mode not in ('baseline', 'none') and any(len(sample.image_paths) != 1 for sample in samples):
            raise ValueError('Rewrite modes require exactly one original image')
        if open_partition not in ('top_half', 'cosine_0_5'):
            raise ValueError('Invalid open partition mode')
        self.open_partition = open_partition
        self.rewrite_mode = rewrite_mode
        self.rule_top_k_each = int(rule_top_k_each)
        if rewrite_mode not in ('baseline', 'none'):
            import PIL
            pillow_version = PIL.__version__
        else:
            pillow_version = None
        self.backend, self.embedder = backend, embedder
        self.samples, self.output = list(samples), output
        self.predictions = output / "predictions.jsonl"
        self.manifest = output / "manifest.json"
        self.seed = seed
        self.candidate_max_tokens = int(os.environ.get('MM_TTCL_CANDIDATE_MAX_TOKENS', '256'))
        if not 1 <= self.candidate_max_tokens <= 8192:
            raise ValueError('MM_TTCL_CANDIDATE_MAX_TOKENS must be between 1 and 8192')
        self.rules: list[TextRule] = []
        self.git_sha = os.environ.get("MM_TTCL_SOURCE_ID") or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True).strip()
        self.teacher_system = (
            TEACHER_SYSTEM_OPEN if samples[0].dataset in OPEN_DATASETS else
            TEACHER_SYSTEM_CHARTQA if samples[0].dataset in BOXED_OPEN_DATASETS else
            TEACHER_SYSTEM
        )
        self.student_system = (
            STUDENT_SYSTEM_OPEN if samples[0].dataset in OPEN_DATASETS else
            STUDENT_SYSTEM_CHARTQA if samples[0].dataset in BOXED_OPEN_DATASETS else
            STUDENT_SYSTEM
        )
        self.tutor_system = TUTOR_SYSTEM_OPEN if samples[0].dataset in OPEN_DATASETS else TUTOR_SYSTEM
        self.tutor_max_tokens = 2048 if samples[0].dataset in OPEN_DATASETS else 384
        self.positive_template = POSITIVE_TEMPLATE_OPEN if samples[0].dataset in OPEN_DATASETS else POSITIVE_TEMPLATE
        self.negative_template = NEGATIVE_TEMPLATE_OPEN if samples[0].dataset in OPEN_DATASETS else NEGATIVE_TEMPLATE
        self.version = (DOCVQA_OPEN_VERSION if samples[0].dataset == "docvqa" else
                        MATHVISTA_OPEN_VERSION if samples[0].dataset == "mathvista_freeform" else
                        MATHVISTA_CLOSED_VERSION if samples[0].dataset == "mathvista_mc" else
                        CHARTQA_VERSION if samples[0].dataset in BOXED_OPEN_DATASETS else
                        OPEN_VERSION if samples[0].dataset in OPEN_DATASETS else VERSION)
        context_limit = int(os.environ.get("MM_TTCL_CONTEXT_LIMIT", "8192"))
        if context_limit <= 0:
            raise ValueError("MM_TTCL_CONTEXT_LIMIT must be positive")
        self.prompt_sha = _digest([self.teacher_system, self.student_system, self.tutor_system,
                                   RULE_HEADER, self.positive_template, self.negative_template])
        self.config = {"version": self.version, "dataset": samples[0].dataset,
                       "input_sha256": input_sha256,
                       "ordered_ids": [sample.sample_id for sample in samples],
                       "image_hashes": [[sha256_file(path) for path in sample.image_paths]
                                        for sample in samples],
                       "model": backend.model_name, "model_revision": model_revision,
                       "embedding_revision": embedding_revision, "seed": seed,
                       "prompt_sha256": self.prompt_sha, "arms": list(ARMS),
                       "candidate_max_tokens": self.candidate_max_tokens, "require_complete_candidates": True, "tutor_max_tokens": self.tutor_max_tokens,
                       "context_limit": context_limit, "rewrite_mode": rewrite_mode,
                       "open_partition": open_partition,
                       "open_similarity_threshold": 0.5 if open_partition == "cosine_0_5" else None,
                       "embedding_device": getattr(embedder, "device", None),
                       "embedding_cpu_threads": getattr(embedder, "thread_count", None),
                       "embedding_dtype": getattr(embedder, "dtype", None),
                       "embedding_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
                       "pillow_version": pillow_version,
                       "rule_max_tokens": 100, "rule_top_k_each": self.rule_top_k_each,
                       "teacher_temperature": 0.0, "student_temperature": 0.7,
                       "student_top_p": 0.9, "labels_read": False}
        self.config_sha = _digest(self.config)
        root = Path(__file__).resolve().parents[2]
        files = sorted((root / "core/multimodal").glob("*.py"))
        files += sorted((root / "core/source/prompts").rglob("*.md"))
        files += [root / "scripts/run_mm_direct.py"]
        self.code_sha = _digest([(str(path.relative_to(root)), sha256_file(str(path)))
                                 for path in files])

    def _write_manifest(self, status: str, processed: int) -> None:
        payload = {**self.config, "config_sha256": self.config_sha, "code_sha256": self.code_sha,
                   "git_sha": self.git_sha, "status": status, "processed": processed,
                   "trace_stats": getattr(self.backend, "trace_stats", None)}
        temporary = self.manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(self.manifest)

    def _resume(self) -> int:
        if not self.manifest.exists():
            if self.predictions.exists():
                raise ValueError("Predictions without manifest")
            return 0
        old = json.loads(self.manifest.read_text())
        for key, value in (("config_sha256", self.config_sha), ("code_sha256", self.code_sha),
                           ("git_sha", self.git_sha)):
            if old.get(key) != value:
                raise ValueError(f"Resume {key} mismatch")
        rows = [json.loads(line) for line in self.predictions.read_text().splitlines()] \
            if self.predictions.exists() else []
        if len(rows) > len(self.samples):
            raise ValueError("Too many committed predictions")
        for index, row in enumerate(rows):
            if (row.get("sample_index") != index or row.get("sample_id") != self.samples[index].sample_id
                    or set(row.get("arms", {})) != set(ARMS)):
                raise ValueError("Resume is not an ordered complete prefix")
            self.rules.extend(TextRule.from_dict(rule) for rule in row.get("written_rules", []))
        return len(rows)

    def _call(self, system: str, user: str, images: Sequence[str],
              sampling: SamplingConfig, *, backend=None) -> dict[str, Any]:
        active_backend = backend or self.backend
        call = {"system": system, "user": user, "image_paths": list(images),
                "image_hashes": [sha256_file(path) for path in images],
                "sampling": asdict(sampling)}
        if backend is not None:
            call["model"] = active_backend.model_name
        try:
            response = active_backend.generate(system, user, images, sampling)
            call['response'] = asdict(response)
        except Exception as error:
            call['error'] = type(error).__name__ + ': ' + str(error)
            with (self.output / 'raw_calls.jsonl').open('a', encoding='utf-8') as handle:
                handle.write(json.dumps({'sample_index': self.current_index, **call}, ensure_ascii=False) + '\n')
                handle.flush(); os.fsync(handle.fileno())
            raise
        with (self.output / "raw_calls.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"sample_index": self.current_index, **call}, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return call

    def _candidate(self, role: str, sample: MultimodalSample, question: str,
                   system: str, offset: int, index: int, sampled: bool,
                   image_paths=None) -> tuple[ScoredCandidate, dict]:
        user = format_question(question, sample.choices, sample.metadata)
        from .schema import GenerationResponse
        greedy_retry = os.environ.get("MM_TTCL_GREEDY_LENGTH_RETRY") == "1"
        max_retries = 4 if greedy_retry else (2 if sampled else 0)
        call = None
        response = None
        for attempt in range(max_retries + 1):
            use_temp = 0.7 if (sampled or attempt > 0) else 0.0
            use_top_p = 0.9 if (sampled or attempt > 0) else None
            use_pp = (1.5 if attempt >= 2 else 1.0) if (greedy_retry and attempt > 0) else None
            sampling = SamplingConfig(
                temperature=use_temp,
                top_p=use_top_p,
                max_tokens=self.candidate_max_tokens,
                seed=self.seed + 100 * index + offset + (1_000_003 * attempt if attempt > 0 else 0),
                request_logprobs=True,
                presence_penalty=use_pp,
            )
            call = self._call(system, user, sample.image_paths if image_paths is None else image_paths, sampling)
            response = GenerationResponse(**call["response"])
            if response.finish_reason == 'stop':
                if attempt > 0:
                    call["length_retry_attempts"] = attempt
                    if not sampled:
                        call["greedy_length_fallback_temp"] = use_temp
                    if use_pp is not None:
                        call["retry_presence_penalty"] = use_pp
                break
            if not ((sampled or greedy_retry) and response.finish_reason == 'length' and attempt < max_retries):
                raise ValueError(f'Candidate {role} sample {index} did not finish normally: '
                                 f'finish_reason={response.finish_reason!r}, '
                                 f'completion_tokens={response.completion_tokens}, '
                                 f'limit={self.candidate_max_tokens}')
        raw_answer = raw_final_answer(response.content)
        plain_answer = re.sub(r"\\(?:text|mathrm)\{([^{}]*)\}", r"\1", raw_answer)
        if sample.dataset in OPEN_DATASETS:
            answer = response.content if response.content.strip() else ""
        elif sample.dataset in BOXED_OPEN_DATASETS:
            answer = normalize_boxed_open_answer(plain_answer) if raw_answer else ""
        else:
            answer = normalize_answer(plain_answer, sample.dataset,
                                      {**sample.metadata, "choices": sample.choices}) if raw_answer else ""
        if sample.dataset in CLOSED_DATASETS and answer not in {
                chr(97 + i) for i in range(len(sample.choices))}:
            answer = f"__unparsed_{role}__"
        if not answer:
            answer = f"__unparsed_{role}__"
        scored = ScoredCandidate.from_response(role, answer, response)
        call.update({"role": role, "question_variant": question,
                     "normalized_answer": answer, "ppl": scored.ppl})
        return scored, call

    def _select(self, candidates: list[ScoredCandidate], dataset: str):
        if dataset in CLOSED_DATASETS or dataset in BOXED_OPEN_DATASETS:
            return select_closed(candidates)
        if dataset in OPEN_DATASETS:
            teacher_vector = self.embedder.encode(candidates[0].response.content)
            similarities = [cosine(teacher_vector, self.embedder.encode(candidate.response.content))
                            for candidate in candidates[1:]]
            if self.open_partition == "cosine_0_5":
                return select_open_fixed_threshold(candidates, similarities)
            return select_open(candidates, similarities)
        raise ValueError(f"Unsupported direct-transfer dataset: {dataset}")

    @staticmethod
    def _selection_record(selection, *, open_task: bool) -> dict[str, Any]:
        return {"answer": "" if selection.positive.answer.startswith("__unparsed_")
                else selection.positive.answer,
                "final_answer": (selection.positive.response.content if open_task else
                                 boxed_final_answer(selection.positive.response.content)
                                 if raw_final_answer(selection.positive.response.content) else ""),
                "positive_role": selection.positive.role,
                "negative_role": selection.negative.role if selection.negative else None,
                "positive_roles": selection.positive_roles,
                "negative_roles": selection.negative_roles, "reason": selection.reason,
                "positive_ppl": selection.positive.ppl,
                "negative_ppl": selection.negative.ppl if selection.negative else None,
                "similarity_ranking": selection.similarity_ranking}

    @staticmethod
    def _usage(calls: Sequence[dict]) -> dict[str, float]:
        responses = [call["response"] for call in calls]
        return {"prompt_tokens": sum(x["prompt_tokens"] for x in responses),
                "completion_tokens": sum(x["completion_tokens"] for x in responses),
                "latency_seconds": sum(x["latency_seconds"] for x in responses)}

    def _summarize(self, sample: MultimodalSample, index: int, selection) -> tuple[list[TextRule], list[dict]]:
        if not selection.summarize_positive:
            return [], []
        question = format_question(sample.question, sample.choices, sample.metadata)
        prompts = [("positive", self.positive_template.format(question=question,
                   answer=selection.positive.response.content))]
        if selection.summarize_negative and selection.negative is not None:
            positive_answer = selection.positive.response.content
            negative_answer = selection.negative.response.content
            if sample.dataset in OPEN_DATASETS:
                prompts.append(("negative", self.negative_template.format(
                    question=question, correct_answer=positive_answer,
                    incorrect_answer=negative_answer)))
            else:
                prompts.append(("negative", self.negative_template.format(
                    question=question, positive_answer=positive_answer,
                    negative_answer=negative_answer)))
        written: list[TextRule] = []
        calls: list[dict] = []
        for ordinal, (kind, prompt) in enumerate(prompts):
            sampling = SamplingConfig(temperature=0.7, top_p=0.9, max_tokens=100,
                                      seed=self.seed + 100 * index + 20 + ordinal)
            call = self._call("", prompt, (), sampling)
            call["kind"] = kind
            calls.append(call)
            text = call["response"]["content"].strip()
            text = re.sub(r"^(?:Positive|Negative) Rule:\s*", "", text, flags=re.I)
            if text:
                written.append(TextRule(f"{kind}_{index}", kind, index,
                                        text, self.embedder.encode(text)))
        return written, calls

    def _sample(self, sample: MultimodalSample, index: int) -> dict[str, Any]:
        sample.validate_images()
        query_vector = self.embedder.encode(sample.question, query=True) if self.rules else ()
        retrieved = retrieve_rules(self.rules, query_vector, index, top_k=self.rule_top_k_each) if self.rules else {
            "positive": [], "negative": []}
        rule_text = _rule_prompt(retrieved)
        teacher, teacher_call = self._candidate("teacher", sample, sample.question,
                                                self.teacher_system, 0, index, False)
        vote = [teacher]
        vote_calls = [teacher_call]
        for number in range(1, 5):
            candidate, call = self._candidate(f"student_{number}", sample, sample.question,
                                               self.student_system, number + 1, index, True)
            vote.append(candidate)
            vote_calls.append(call)
        vote_selection = self._select(vote, sample.dataset)
        context_prefix, question_clause = split_question_clause(sample.question)
        rewrites = []
        if self.rewrite_mode == 'baseline':
            tutor_input = (question_clause + "\n\nPlease generate at least 6 different variations of the above question."
                           if sample.dataset in OPEN_DATASETS else question_clause)
            tutor_call = self._call(self.tutor_system, tutor_input, (), SamplingConfig(
                temperature=0.7, top_p=0.9, max_tokens=self.tutor_max_tokens,
                seed=self.seed + 100 * index + 1))
            variant_parser = parse_open_variants if sample.dataset in OPEN_DATASETS else parse_variants
            variants = [context_prefix + item for item in
                        variant_parser(tutor_call["response"]["content"], question_clause)]
            rewrite_calls = [tutor_call]
            student_images = [sample.image_paths] * 4
        else:
            from .rewrite import Rewriter
            rw = Rewriter(self._call, self.output / 'rewritten_images', self.seed)
            rewrites = [rw.rewrite(sample.question, sample.image_paths[0], self.rewrite_mode,
                                   index, number, sample.choices) for number in range(1, 5)]
            variants = [item['question'] for item in rewrites]
            student_images = [(item['image_path'],) for item in rewrites]
            rewrite_calls = []
            for item in rewrites:
                for attempt in item['attempts']:
                    if attempt['tutor']: rewrite_calls.append(attempt['tutor'])
                    for key in ('text_validation', 'image_validation'):
                        if attempt[key] and attempt[key]['call']: rewrite_calls.append(attempt[key]['call'])
        nomem = [teacher]
        nomem_calls = [teacher_call, *rewrite_calls]
        for number, variant in enumerate(variants, 1):
            candidate, call = self._candidate(f"student_{number}", sample, variant,
                                               self.student_system, number + 1, index, True,
                                               student_images[number-1])
            nomem.append(candidate)
            nomem_calls.append(call)
        nomem_selection = self._select(nomem, sample.dataset)
        if rule_text:
            full_teacher, full_teacher_call = self._candidate(
                "teacher", sample, sample.question, self.teacher_system + "\n" + rule_text,
                0, index, False)
        else:
            full_teacher, full_teacher_call = teacher, teacher_call
        full = [full_teacher]
        full_calls = [full_teacher_call, *rewrite_calls]
        for number, variant in enumerate(variants, 1):
            system = self.student_system + ("\n" + rule_text if rule_text else "")
            candidate, call = self._candidate(f"student_{number}", sample, variant,
                                               system, number + 1, index, True,
                                               student_images[number-1])
            full.append(candidate)
            full_calls.append(call)
        full_selection = self._select(full, sample.dataset)
        written, summary_calls = self._summarize(sample, index, full_selection)
        full_calls.extend(summary_calls)
        self.rules.extend(written)
        greedy_answer = "" if teacher.answer.startswith("__unparsed_") else teacher.answer
        return {"sample_index": index, "sample_id": sample.sample_id,
                "dataset": sample.dataset, "image_hashes": teacher_call["image_hashes"],
                "original_question": sample.question, "choices": list(sample.choices),
                "variants": variants, "rewrites": rewrites, "retrieved_rules": retrieved,
                "memory_size_before": sum(rule.sample_index < index for rule in self.rules),
                "arms": {
                    "greedy": {"answer": greedy_answer,
                               "final_answer": (teacher.response.content if sample.dataset in OPEN_DATASETS else
                                                boxed_final_answer(teacher.response.content)
                                                if raw_final_answer(teacher.response.content) else ""),
                               "calls": [teacher_call],
                               "usage": self._usage([teacher_call])},
                    "vote_no_rewrite": {**self._selection_record(vote_selection, open_task=sample.dataset in OPEN_DATASETS),
                                         "calls": vote_calls, "usage": self._usage(vote_calls)},
                    "select_no_memory": {**self._selection_record(nomem_selection, open_task=sample.dataset in OPEN_DATASETS),
                                          "calls": nomem_calls, "usage": self._usage(nomem_calls)},
                    "tf_ttcl_mm_direct": {**self._selection_record(full_selection, open_task=sample.dataset in OPEN_DATASETS),
                                           "calls": full_calls, "usage": self._usage(full_calls)}},
                "written_rules": [asdict(rule) for rule in written], "labels_read": False}

    def run(self) -> None:
        self.output.mkdir(parents=True, exist_ok=True)
        start = self._resume()
        self._write_manifest("running", start)
        for index in range(start, len(self.samples)):
            self.current_index = index
            try:
                row = self._sample(self.samples[index], index)
            except Exception as error:
                self._write_manifest("failed: " + type(error).__name__ + ": " + str(error), index)
                raise
            with self.predictions.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._write_manifest("running", index + 1)
            print(json.dumps({"index": index, "sample_id": row["sample_id"],
                              "answers": {arm: row["arms"][arm]["answer"] for arm in ARMS},
                              "new_rules": len(row["written_rules"])}), flush=True)
        self._write_manifest("completed", len(self.samples))
