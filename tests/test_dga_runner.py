"""Unit tests for MM-TTCL-DGA (v3) 3-arm runner, official ANLS, cross-doc isolation, and audit gates."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from core.multimodal.dga_runner import (
    ThreeArmDGARunner,
    compute_anls,
    extract_docvqa_short_answer,
    normalize_docvqa_cluster_key,
    scrub_rule_text,
    select_docvqa_consensus,
    verify_real_ppl,
)
from core.multimodal.schema import GenerationResponse, MultimodalSample, SamplingConfig
from scripts.score_sp_docvqa_dga import audit_stream, score_stream


class _StubEmbedder:
    def query(self, question: str, mode: str, image_path: str | None = None) -> tuple[float, ...]:
        return (1.0, 0.0)

    def rule(self, text: str) -> tuple[float, ...]:
        return (1.0, 0.0)


class _StubBackend:
    model_name = "stub-vlm"

    def __init__(self, *, r1_answers: list[str], verify_pass: bool = False, r2b_ans: str = "B_ANS", r2c_ans: str = "C_ANS") -> None:
        self.r1_answers = list(r1_answers)
        self.verify_pass = verify_pass
        self.r2b_ans = r2b_ans
        self.r2c_ans = r2c_ans
        self.r1_idx = 0
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, user: str, images: list[str], sampling: SamplingConfig) -> GenerationResponse:
        self.calls.append((system[:40], user[:60]))
        if sampling.output_schema is not None:
            props = set(sampling.output_schema.get("properties", {}).keys())
            if "can_resolve_disagreement" in props:
                payload = {
                    "can_resolve_disagreement": self.verify_pass,
                    "current_image_field": "Total Due row" if self.verify_pass else "",
                    "visible_evidence": "Bottom right bold line shows $42.50" if self.verify_pass else "",
                    "reason": "grounded" if self.verify_pass else "not applicable",
                }
            elif "distinguishing_cue" in props:
                payload = {
                    "located_field": "Total line",
                    "visible_evidence": "Line labeled Total",
                    "distinguishing_cue": "Check bold total instead of subtotal",
                }
            elif "adjudication_guidance" in props:
                payload = {
                    "located_field": "Total line",
                    "visible_evidence": "Line labeled Total",
                    "adjudication_guidance": "Read the bold Total line rather than Subtotal.",
                }
            elif "condition" in props:
                payload = {
                    "condition": "Invoice table with subtotal and final total rows",
                    "rule": "Check the final bold total label rather than intermediate subtotal rows.",
                }
            elif "leaks_specifics" in props:
                payload = {"leaks_specifics": False, "reason": "general"}
            else:
                payload = {}
            return GenerationResponse(
                content=json.dumps(payload),
                finish_reason="stop",
                prompt_tokens=100,
                completion_tokens=20,
                latency_seconds=0.1,
                logprobs=[],
            )

        # Solver candidate call
        if "VISUAL_ADJUDICATION_NOTE" in system:
            ans = self.r2c_ans if "cross-document" in system else self.r2b_ans
        elif sampling.temperature == 0.0 or self.r1_idx < len(self.r1_answers):
            ans = self.r1_answers[min(self.r1_idx, len(self.r1_answers) - 1)]
            self.r1_idx += 1
        else:
            ans = "A_R2"
        return GenerationResponse(
            content=f"Reasoning: Located field on image.\nFinal answer: \\boxed{{{ans}}}",
            finish_reason="stop",
            prompt_tokens=120,
            completion_tokens=15,
            latency_seconds=0.1,
            logprobs=[-0.1, -0.2, -0.1],
        )


class TestDGARunner(unittest.TestCase):
    def test_official_anls_and_extractor(self) -> None:
        self.assertAlmostEqual(compute_anls("$42.50", ["$42.50"]), 1.0)
        self.assertAlmostEqual(compute_anls("42.50", ["$42.50"]), 1.0 - 1 / 6, places=4)
        self.assertEqual(compute_anls("completely wrong", ["$42.50"]), 0.0)
        self.assertEqual(extract_docvqa_short_answer("Reasoning: x\nFinal answer: \\boxed{\\text{Acme Corp.}}"), "Acme Corp.")
        self.assertEqual(normalize_docvqa_cluster_key("Acme Corp."), "acme corp")

    def test_real_ppl_rejects_missing_or_positive_logprobs(self) -> None:
        bad1 = GenerationResponse(content="ok", finish_reason="stop", prompt_tokens=10, completion_tokens=2, latency_seconds=0.1, logprobs=[])
        with self.assertRaises(ValueError):
            verify_real_ppl(bad1)
        bad2 = GenerationResponse(content="ok", finish_reason="stop", prompt_tokens=10, completion_tokens=2, latency_seconds=0.1, logprobs=[0.5, -0.1])
        with self.assertRaises(ValueError):
            verify_real_ppl(bad2)
        bad3 = GenerationResponse(content="ok", finish_reason="length", prompt_tokens=10, completion_tokens=2, latency_seconds=0.1, logprobs=[-0.1])
        with self.assertRaises(ValueError):
            verify_real_ppl(bad3)
        good = GenerationResponse(content="ok", finish_reason="stop", prompt_tokens=10, completion_tokens=2, latency_seconds=0.1, logprobs=[-0.2, -0.4])
        self.assertAlmostEqual(verify_real_ppl(good), 1.3498588, places=5)

    def test_scrubber_blocks_literals_and_questions(self) -> None:
        self.assertIsNone(scrub_rule_text("Form header", "What is the date?", "What is the date?"))
        self.assertIsNone(scrub_rule_text("Invoice total", "Always read $1250 on row 3.", "What is total?"))
        ok = scrub_rule_text("Invoice table total", "Verify the final bold total row rather than subtotal.", "What is total?")
        self.assertIsNotNone(ok)

    def test_cross_doc_isolation_and_exact_fallback_to_B(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img1 = root / "doc1.png"
            img2 = root / "doc2.png"
            img1.write_bytes(b"PNG_DOC_1_BYTES")
            img2.write_bytes(b"PNG_DOC_2_BYTES")

            # Episode 0 (unanimous) writes a rule for doc_1
            b0 = _StubBackend(r1_answers=["100", "100", "100", "100", "100"])
            runner0 = ThreeArmDGARunner(b0, _StubEmbedder(), max_workers=1)
            s0 = MultimodalSample(sample_id="s0", dataset="sp_docvqa", question="What is total?", image_paths=(str(img1),), choices=(), metadata={})
            rec0, rule0 = runner0.run_episode(s0, 0, "doc_1", "form", [])
            self.assertIsNotNone(rule0)
            self.assertEqual(rule0["provenance"], "model_self_consensus")
            self.assertTrue(rec0["r1_unanimous"])

            # Episode 1 on SAME doc_1 MUST NOT retrieve rule0 (cross-doc isolation!) -> exact fallback to B
            b1 = _StubBackend(r1_answers=["10", "10", "20", "20", "10"], verify_pass=True, r2b_ans="B_WIN", r2c_ans="C_WIN")
            runner1 = ThreeArmDGARunner(b1, _StubEmbedder(), max_workers=1)
            s1_same = MultimodalSample(sample_id="s1", dataset="sp_docvqa", question="Another q on doc1?", image_paths=(str(img1),), choices=(), metadata={})
            rec1_same, _ = runner1.run_episode(s1_same, 1, "doc_1", "form", [rule0])
            self.assertEqual(rec1_same["arms"]["C_mm_ttcl_dga"]["retrieved"], [])
            self.assertTrue(rec1_same["arms"]["C_mm_ttcl_dga"]["fallback_to_B"])
            self.assertEqual(rec1_same["arms"]["C_mm_ttcl_dga"]["answer"], rec1_same["arms"]["B_memfree_audit"]["answer"])

            # Episode 1 on DIFFERENT doc_2 with verify_pass=False -> retrieves rule0, rejects, exact fallback to B
            b2 = _StubBackend(r1_answers=["10", "10", "20", "20", "10"], verify_pass=False, r2b_ans="B_WIN", r2c_ans="C_WIN")
            runner2 = ThreeArmDGARunner(b2, _StubEmbedder(), max_workers=1)
            s1_diff = MultimodalSample(sample_id="s1", dataset="sp_docvqa", question="What is total?", image_paths=(str(img2),), choices=(), metadata={})
            rec1_rej, _ = runner2.run_episode(s1_diff, 1, "doc_2", "form", [rule0])
            self.assertEqual(len(rec1_rej["arms"]["C_mm_ttcl_dga"]["retrieved"]), 1)
            self.assertFalse(rec1_rej["arms"]["C_mm_ttcl_dga"]["injected"])
            self.assertTrue(rec1_rej["arms"]["C_mm_ttcl_dga"]["fallback_to_B"])
            self.assertEqual(rec1_rej["arms"]["C_mm_ttcl_dga"]["answer"], rec1_rej["arms"]["B_memfree_audit"]["answer"])

            # Episode 1 on DIFFERENT doc_2 with verify_pass=True -> injects rule0, uses C_WIN!
            b3 = _StubBackend(r1_answers=["10", "10", "20", "20", "10"], verify_pass=True, r2b_ans="B_WIN", r2c_ans="C_WIN")
            runner3 = ThreeArmDGARunner(b3, _StubEmbedder(), max_workers=1)
            rec1_inj, _ = runner3.run_episode(s1_diff, 1, "doc_2", "form", [rule0])
            self.assertTrue(rec1_inj["arms"]["C_mm_ttcl_dga"]["injected"])
            self.assertFalse(rec1_inj["arms"]["C_mm_ttcl_dga"]["fallback_to_B"])
            self.assertEqual(rec1_inj["arms"]["C_mm_ttcl_dga"]["answer"], "C_WIN")

            # Verify offline audit + scorer end-to-end
            inf_path = root / "inf.jsonl"
            gold_path = root / "gold.jsonl"
            run_dir = root / "run"
            run_dir.mkdir()
            with inf_path.open("w") as fi:
                fi.write(json.dumps({"sample_id": "s0", "doc_id": "doc_1", "image_sha256": rec0["image_sha256"], "block": "form"}) + "\n")
                fi.write(json.dumps({"sample_id": "s1", "doc_id": "doc_2", "image_sha256": rec1_inj["image_sha256"], "block": "form"}) + "\n")
            with gold_path.open("w") as fg:
                fg.write(json.dumps({"sample_id": "s0", "answers": ["100"]}) + "\n")
                fg.write(json.dumps({"sample_id": "s1", "answers": ["C_WIN"]}) + "\n")
            with (run_dir / "predictions.jsonl").open("w") as fp:
                fp.write(json.dumps(rec0) + "\n")
                fp.write(json.dumps(rec1_inj) + "\n")
            with (run_dir / "memory.jsonl").open("w") as fm:
                fm.write(json.dumps(rule0) + "\n")

            audit = audit_stream(run_dir, inf_path)
            self.assertTrue(audit["audit_passed"])
            self.assertEqual(audit["c_injected_count"], 1)
            scored = score_stream(run_dir, inf_path, gold_path)
            self.assertAlmostEqual(scored["mean_anls_pct"]["C_mm_ttcl_dga"], 100.0)
            self.assertGreater(scored["primary_contrast_C_minus_B"]["delta_anls_pp"], 0.0)


if __name__ == "__main__":
    unittest.main()
