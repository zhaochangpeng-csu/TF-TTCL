"""Unit tests for ICML 2026 confirmatory suite:
- Decoupled summarizer + verifier (4-cell causal swap) and audit checks
- Adaptive SC@15 (pool15_sc) call-matched stateless baseline
- Zero-label Auto-MM-TTCL policy controller (all 4 regimes + real cal50 sanity)
- 3 competitive baselines (mm_dynamic_cheatsheet, mm_expel, mm_remem) & causality audit
- Preregistered Holm-Bonferroni confirmatory scorer
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from core.multimodal.auto_policy import CalStats, extract_cal_stats, select_auto_policy
from core.multimodal.competitor_runners import COMPETITOR_METHODS, CompetitorRunner
from core.multimodal.rule_memory import FrozenThreshold, freeze_development_threshold
from core.multimodal.rule_runner import RuleMemoryRunner
from core.multimodal.schema import GenerationResponse, MultimodalSample
from scripts.audit_competitor_run import audit_competitor
from scripts.audit_rule_memory import audit
from scripts.score_confirmatory_icml import (
    chartqa_relaxed_correct,
    exact_sign_test_two_sided,
    holm_bonferroni,
    run_confirmatory_spec,
    summarize_compute,
)


class _DummyEmbedder:
    revision = "emb_rev_test"
    code_revision = "code_rev_test"
    dtype = "bfloat16"
    instruction = "test"
    device = "cpu"
    thread_count = 1

    def embed(self, text: str) -> list[float]:
        h = hashlib.sha256(text.encode()).digest()
        return [1.0 + (h[i] / 255.0) for i in range(8)]

    def encode(self, text: str) -> list[float]:
        return self.embed(text)

    def query(self, text: str, mode: str, image_path: str | None = None) -> list[float]:
        return self.embed(text + "|" + mode)

    def rule(self, text: str) -> list[float]:
        return self.embed("rule|" + text)


class _DummyBudget:
    margin = 512

    def __call__(self, system: str, user: str, images, max_tokens: int) -> bool:
        return True


class _MockVLM:
    def __init__(self, model_name: str, *, disagree_on_idx0: bool = False) -> None:
        self.model_name = model_name
        self.calls: list[dict] = []
        self.disagree_on_idx0 = disagree_on_idx0

    def generate(self, system_prompt, user_text, image_paths, sampling) -> GenerationResponse:
        self.calls.append({"system": system_prompt, "user": user_text, "schema": sampling.output_schema})
        if sampling.output_schema is not None:
            props = sampling.output_schema.get("properties", {})
            if "applicable" in props:
                content = json.dumps({"applicable": True, "reason": "transferable pattern"})
            elif "contains_question" in props:
                content = json.dumps({"contains_question": False, "reason": "general strategy"})
            elif "action" in props:
                content = json.dumps({"action": "ADD", "summary": "Count visible elements directly on the diagram before choosing."})
            elif "condition" in props:
                content = json.dumps({
                    "condition": "visual diagram comparison task",
                    "rule": "Inspect the visual labels and count every depicted element carefully before comparing options.",
                })
            else:
                content = json.dumps({"ok": True})
            return GenerationResponse(content=content, prompt_tokens=30, completion_tokens=15, logprobs=[], latency_seconds=0.01, finish_reason="stop")

        if not sampling.request_logprobs and (
            "Dynamic Cheatsheet" in system_prompt
            or "cheatsheet" in system_prompt.lower()
            or "natural-language insight" in system_prompt.lower()
        ):
            return GenerationResponse(
                content="Check all visual labels carefully before comparing numerical magnitudes.",
                prompt_tokens=25, completion_tokens=12, logprobs=[], latency_seconds=0.01, finish_reason="stop",
            )

        # Candidate answering: make index 0 disagree when requested
        seed = sampling.seed or 0
        sample_idx = seed // 100
        offset = seed % 100
        if "chart and visual data reasoning" in system_prompt.lower():
            val = "42.0%" if not (self.disagree_on_idx0 and sample_idx == 0 and offset in (3, 4)) else "35%"
            content = f"Reasoning: Read the bar heights directly from the y-axis and compute the percentage.\nFinal answer: \\boxed{{{val}}}."
        elif "precision visual question answering" in system_prompt.lower() or "context-aware visual question answering" in system_prompt.lower():
            content = "42"
        else:
            letter = "A"
            if self.disagree_on_idx0 and sample_idx == 0 and offset in (3, 4):
                letter = "B"
            content = f"Reasoning: The diagram clearly supports option {letter}. Check the visible quantities.\nFinal answer: \\boxed{{{letter}}}."
        return GenerationResponse(
            content=content,
            prompt_tokens=40,
            completion_tokens=20,
            logprobs=[-0.1] * 20,
            latency_seconds=0.01,
            finish_reason="stop",
        )


def _make_samples(tmp: Path, n: int = 2) -> list[MultimodalSample]:
    samples = []
    for i in range(n):
        img_p = tmp / f"img_{i}.png"
        Image.new("RGB", (32, 32), color=(10 + 30 * i, 20, 30)).save(img_p)
        samples.append(
            MultimodalSample(
                sample_id=f"s{i}",
                dataset="scienceqa_img",
                question=f"Compare diagram {i} quantities.",
                image_paths=(str(img_p),),
                choices=("First", "Second"),
                metadata={"question_type": "multi_choice"},
            )
        )
    return samples


class ICMLConfirmatorySuiteTests(unittest.TestCase):
    def test_decoupled_summarizer_and_verifier_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            samples = _make_samples(root, n=2)
            solver = _MockVLM("model/solver-3b", disagree_on_idx0=True)
            verifier = _MockVLM("model/verifier-8b")
            summarizer = _MockVLM("model/summarizer-8b")
            emb = _DummyEmbedder()
            ids = tuple(f"{s.dataset}:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_4cell"
            runner = RuleMemoryRunner(
                solver,
                emb,
                samples,
                out,
                "a" * 64,
                "rev_3b",
                "emb_rev",
                rewrite_mode="none",
                rule_embedder=emb,
                rule_store="evidence",
                query_mode="image_text",
                phase="calibration",
                threshold=th,
                threshold_sha256="",
                context_fits=_DummyBudget(),
                rule_style="visual_checklist_v3",
                max_injected_per_kind=1,
                verifier_style="method_transfer_v2",
                evidence_injection="text_only",
                min_positive_support=6,
                inject_gate="disagreement",
                accept_gate="always",
                fusion="pool10_hard_rule",
                write_scope="hard_only",
                verifier_backend=verifier,
                verifier_context_fits=_DummyBudget(),
                verifier_model_revision="rev_8b",
                summarizer_backend=summarizer,
                summarizer_context_fits=_DummyBudget(),
                summarizer_model_revision="rev_8b",
            )
            runner.run()
            summary = audit(out, 2)
            self.assertGreaterEqual(summary["rule_count"], 1)
            self.assertGreater(len(summarizer.calls), 0)
            # Corrupt summarizer model in manifest -> audit must reject
            manifest_path = out / "manifest.json"
            m = json.loads(manifest_path.read_text())
            m["rule_summarizer_model"] = "wrong/model"
            manifest_path.write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                audit(out, 2)

    def test_pool15_sc_draws_15_on_disagreement_and_5_on_unanimous(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            samples = _make_samples(root, n=2)
            solver = _MockVLM("model/solver-8b", disagree_on_idx0=True)
            emb = _DummyEmbedder()
            ids = tuple(f"{s.dataset}:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_sc15"
            runner = RuleMemoryRunner(
                solver,
                emb,
                samples,
                out,
                "b" * 64,
                "rev_8b",
                "emb_rev",
                rewrite_mode="none",
                rule_embedder=emb,
                rule_store="evidence",
                query_mode="image_text",
                phase="smoke",
                threshold=th,
                threshold_sha256="",
                context_fits=_DummyBudget(),
                use_threshold=False,
                use_verifier=False,
                rule_style="visual_checklist_v3",
                max_injected_per_kind=1,
                verifier_style="method_transfer_v2",
                evidence_injection="text_only",
                min_positive_support=5,
                inject_gate="disagreement",
                accept_gate="always",
                fusion="pool15_sc",
                write_scope="unanimous_only",
            )
            runner.run()
            summary = audit(out, 2)
            self.assertEqual(summary["rule_count"], 0)
            rows = [json.loads(s) for s in (out / "predictions.jsonl").read_text().splitlines()]
            # Index 0 disagreed -> 5 + 10 = 15 candidate calls
            c0 = [c for c in rows[0]["arms"]["tf_ttcl_mm_direct"]["calls"] if "role" in c]
            self.assertEqual(len(c0), 15)
            # Index 1 was 5/5 unanimous -> gated, only 5 calls
            c1 = [c for c in rows[1]["arms"]["tf_ttcl_mm_direct"]["calls"] if "role" in c]
            self.assertEqual(len(c1), 5)

    def test_auto_policy_all_four_regimes_and_real_cal50(self) -> None:
        # 1. Real Qwen2.5-VL-3B exploratory cal50 -> sycophancy flagged (forbids hard_only)
        d3b = select_auto_policy(
            CalStats(0.1585, 0.98, 0.968, 182, 6, "u.json", "a" * 64),
            CalStats(0.1647, 0.74, 0.584, 388, 276, "h.json", "b" * 64),
        )
        self.assertTrue(d3b.sycophancy_flagged)
        self.assertEqual(d3b.regime, "regime_1_sycophancy_unanimous")
        self.assertEqual(d3b.selected_write_scope, "unanimous_only")

        # 2. Sycophancy + low F1 -> circuit breaker abstain to pool10_sc
        d_abstain = select_auto_policy(
            CalStats(0.15, 0.10, 0.95, 95, 5, "u.json", "a" * 64),
            CalStats(0.15, 0.10, 0.90, 90, 10, "h.json", "b" * 64),
        )
        self.assertEqual(d_abstain.regime, "regime_1_sycophancy_abstain")
        self.assertEqual(d_abstain.selected_fusion, "pool10_sc")
        self.assertEqual(d_abstain.selected_write_scope, "none")

        # 3. Real Qwen2.5-VL-7B exploratory cal50 -> Regime II unanimous_only
        d7b = select_auto_policy(
            CalStats(0.6143, 0.6452, 0.25, 20, 60, "u.json", "a" * 64),
            CalStats(0.6426, 0.3611, 0.20, 15, 60, "h.json", "b" * 64),
        )
        self.assertFalse(d7b.sycophancy_flagged)
        self.assertEqual(d7b.regime, "regime_2_critical_unanimous")
        self.assertEqual(d7b.selected_write_scope, "unanimous_only")

        # 4. Real Qwen3-VL-8B exploratory cal50 -> Regime III hard_only
        d8b = select_auto_policy(
            CalStats(0.5656, 0.7667, 0.20, 18, 72, "u.json", "a" * 64),
            CalStats(0.6553, 0.7692, 0.22, 20, 70, "h.json", "b" * 64),
        )
        self.assertFalse(d8b.sycophancy_flagged)
        self.assertEqual(d8b.regime, "regime_3_sharp_hard")
        self.assertEqual(d8b.selected_write_scope, "hard_only")
        self.assertEqual(d8b.selected_min_positive_support, 6)

    def test_three_competitor_baselines_and_causality_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            samples = _make_samples(root, n=3)
            emb = _DummyEmbedder()
            for method in COMPETITOR_METHODS:
                vlm = _MockVLM("model/test-8b")
                out = root / method
                runner = CompetitorRunner(
                    method,
                    vlm,
                    emb,
                    emb,
                    samples,
                    out,
                    "c" * 64,
                    "rev_test",
                    "emb_rev",
                    _DummyBudget(),
                    top_k=2,
                )
                runner.run()
                rep = audit_competitor(out, 3)
                self.assertEqual(rep["method"], method)
                self.assertFalse(rep["labels_read"])
                self.assertEqual(rep["truncated_candidates"], 0)
                self.assertGreaterEqual(rep["total_written"], 1)

    def test_holm_bonferroni_and_confirmatory_scorer(self) -> None:
        adj = holm_bonferroni({"H1": 0.01, "H2": 0.03})
        self.assertAlmostEqual(adj["H1"], 0.02)
        self.assertAlmostEqual(adj["H2"], 0.03)
        self.assertAlmostEqual(exact_sign_test_two_sided(10, 0), 2.0 / 1024.0)
        self.assertEqual(chartqa_relaxed_correct("104", "100"), 1.0)
        self.assertEqual(chartqa_relaxed_correct("110", "100"), 0.0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gold_path = root / "gold.jsonl"
            n = 40
            gold_path.write_text("\n".join(json.dumps({"id": f"q{i}", "answer": "A"}) for i in range(n)) + "\n")
            def write_preds(name: str, corrects: list[bool]) -> str:
                p = root / f"{name}.jsonl"
                rows = []
                for i, ok in enumerate(corrects):
                    ans = "A" if ok else "B"
                    rows.append(json.dumps({
                        "sample_id": f"q{i}",
                        "final_answer": f"\\boxed{{{ans}}}",
                        "usage": {"calls": 7, "prompt_tokens": 100, "completion_tokens": 20, "latency_seconds": 0.5},
                    }))
                p.write_text("\n".join(rows) + "\n")
                return str(p)

            auto_rec = write_preds("auto_rec", [True] * 36 + [False] * 4)
            sc10 = write_preds("sc10", [True] * 24 + [False] * 16)
            auto_shuf = write_preds("auto_shuf", [True] * 26 + [False] * 14)
            res = run_confirmatory_spec({
                "bootstrap_resamples": 1000,
                "seed": 42,
                "cells": [{
                    "model": "test-8b",
                    "domain": "dom1",
                    "metric": "mc_em",
                    "gold_file": str(gold_path),
                    "arms": {
                        "auto_rec": {"predictions": auto_rec},
                        "sc10": {"predictions": sc10},
                        "auto_shuf": {"predictions": auto_shuf},
                    },
                }],
            })
            self.assertTrue(res["primary_hypotheses"]["H1_auto_rec_vs_sc10"]["significant_holm_0_05"])
            self.assertTrue(res["primary_hypotheses"]["H2_auto_rec_vs_auto_shuf"]["significant_holm_0_05"])
            self.assertEqual(chartqa_relaxed_correct("\\boxed{\\text{Yes}.}", "yes"), 1.0)
            self.assertEqual(chartqa_relaxed_correct("\\boxed{\\$1,020\\%}", "1000"), 1.0)

    def test_extract_cal_stats_real_v1_schema_and_degenerate_sycophancy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            th_path = root / "frozen_unan.json"
            records = [
                {"sample_id": "scienceqa_img:d0", "query_mode": "image_text", "rule_id": "p0", "similarity": 0.72, "vlm_applicable": True},
                {"sample_id": "scienceqa_img:d1", "query_mode": "image_text", "rule_id": "p1", "similarity": 0.68, "vlm_applicable": True},
                {"sample_id": "scienceqa_img:d1", "query_mode": "image_text", "rule_id": "p2", "similarity": 0.41, "vlm_applicable": False},
            ]
            freeze_development_threshold(
                query_mode="image_text",
                development_ids=["scienceqa_img:d0", "scienceqa_img:d1"],
                evaluation_ids=["scienceqa_img:e0"],
                calibration_records=records,
                identity={"model": "test-8b", "query_mode": "image_text"},
                output=th_path,
            )
            stats = extract_cal_stats(th_path)
            self.assertAlmostEqual(stats.threshold, 0.68)
            self.assertAlmostEqual(stats.f1, 1.0)
            self.assertEqual(stats.verification_true, 2)
            self.assertEqual(stats.verification_false, 1)
            self.assertAlmostEqual(stats.accept_rate, 2.0 / 3.0)

            # Degenerate 100%-sycophancy audit (no threshold file) -> auto abstain
            audit_path = root / "audit_syco.json"
            audit_path.write_text(json.dumps({"labels_read": False, "verification_true": 45, "verification_false": 0}))
            deg = extract_cal_stats(None, audit_path)
            self.assertEqual(deg.accept_rate, 1.0)
            self.assertEqual(deg.threshold_file, "")
            dec = select_auto_policy(deg, deg)
            self.assertTrue(dec.sycophancy_flagged)
            self.assertEqual(dec.regime, "regime_1_sycophancy_abstain")
            self.assertEqual(dec.selected_fusion, "pool10_sc")
            self.assertIsNone(dec.selected_threshold_file)

    def test_chartqa_boxed_cot_zero_confound_and_open_competitor(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            chart_samples = []
            for i in range(2):
                img_p = root / f"chart_{i}.png"
                Image.new("RGB", (64, 64), color=(50, 80 + 20 * i, 120)).save(img_p)
                chart_samples.append(
                    MultimodalSample(
                        sample_id=f"c{i}",
                        dataset="chartqa",
                        question=f"What percentage is shown in bar {i}?",
                        image_paths=(str(img_p),),
                        choices=(),
                        metadata={"question_type": "open_ended"},
                    )
                )
            emb = _DummyEmbedder()
            ids = tuple(f"{s.dataset}:{s.sample_id}" for s in chart_samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out_rm = root / "chart_rm"
            RuleMemoryRunner(
                _MockVLM("model/test-8b", disagree_on_idx0=True),
                emb,
                chart_samples,
                out_rm,
                "d" * 64,
                "rev_8b",
                "emb_rev",
                rewrite_mode="none",
                rule_embedder=emb,
                rule_store="evidence",
                query_mode="image_text",
                phase="calibration",
                threshold=th,
                threshold_sha256="",
                context_fits=_DummyBudget(),
                rule_style="visual_checklist_v3",
                max_injected_per_kind=1,
                verifier_style="method_transfer_v2",
                evidence_injection="text_only",
                min_positive_support=5,
                inject_gate="disagreement",
                accept_gate="always",
                fusion="pool10_hard_rule",
                write_scope="unanimous_only",
            ).run()
            audit_res = audit(out_rm, 2)
            self.assertEqual(audit_res["truncated_candidate_calls"], [])
            rows = [json.loads(s) for s in (out_rm / "predictions.jsonl").read_text().splitlines()]
            # Verify zero upscaling confound on chartqa
            self.assertFalse(rows[0]["rule_memory"]["pool10"]["enhanced_image_used"])
            self.assertEqual(rows[0]["arms"]["tf_ttcl_mm_direct"]["answer"], "42%")
            # Verify summarize_compute counts RuleMemoryRunner calls properly
            comp = summarize_compute(rows, arm="tf_ttcl_mm_direct")
            self.assertGreaterEqual(comp["calls"], 15)

            # Verify CompetitorRunner works on both chartqa (boxed-open) and textvqa (open)
            out_comp = root / "chart_expel"
            CompetitorRunner(
                "mm_expel", _MockVLM("model/test-8b"), emb, emb, chart_samples,
                out_comp, "e" * 64, "rev_8b", "emb_rev", _DummyBudget(), top_k=2,
            ).run()
            self.assertEqual(audit_competitor(out_comp, 2)["truncated_candidates"], 0)

            tvqa_samples = [
                MultimodalSample("t0", "textvqa", "What number is on the sign?", chart_samples[0].image_paths, (), {"question_type": "open_ended"}),
                MultimodalSample("t1", "textvqa", "What word is on the sign?", chart_samples[1].image_paths, (), {"question_type": "open_ended"}),
            ]
            out_tvqa = root / "tvqa_remem"
            CompetitorRunner(
                "mm_remem", _MockVLM("model/test-8b"), emb, emb, tvqa_samples,
                out_tvqa, "f" * 64, "rev_8b", "emb_rev", _DummyBudget(), top_k=2,
            ).run()
            self.assertEqual(audit_competitor(out_tvqa, 2)["truncated_candidates"], 0)


if __name__ == "__main__":
    unittest.main()
