import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from core.multimodal.rule_memory import FrozenThreshold, freeze_development_threshold
from core.multimodal.rule_runner import (
    RULE_SYSTEM_NEG_V2,
    RULE_SYSTEM_POS_V2,
    VERIFIER_SYSTEM_V2,
    RuleMemoryRunner,
)
from core.multimodal.schema import GenerationResponse, MultimodalSample
from scripts.audit_rule_memory import audit as audit_rules


def _png_bytes(color):
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color).save(buf, format="PNG")
    return buf.getvalue()


class _RuleEmbedder:
    revision = "r-rev"
    code_revision = "rc-rev"
    dtype = "torch.bfloat16"
    instruction = "Retrieve rules."

    def query(self, question, mode, image_path):
        return (1.0, 0.0)

    def rule(self, text):
        return (1.0, 0.0)


class _ClosedGatingBackend:
    model_name = "fake-vlm"

    def __init__(self):
        self.verify_calls = 0
        self.rewrite_calls = 0

    def generate(self, system, user, images, sampling):
        if system.startswith("Rewrite only"):
            self.rewrite_calls += 1
            content = json.dumps({"questions": ["Q1", "Q2", "Q3", "Q4"]})
        elif system in (RULE_SYSTEM_POS_V2, RULE_SYSTEM_NEG_V2):
            if system == RULE_SYSTEM_NEG_V2:
                content = json.dumps({"condition": "Math tasks", "rule": "Avoid flipping comparison direction."})
            else:
                content = json.dumps({"condition": "Math tasks", "rule": "Verify counts directly on the figure."})
        elif system.startswith("Decide if the stored material"):
            content = json.dumps({"contains_question": False, "reason": "general"})
        elif system == VERIFIER_SYSTEM_V2:
            self.verify_calls += 1
            content = json.dumps({"applicable": True, "reason": "method transfers"})
        else:
            # Sample 0: 5/5 unanimous A; Sample 1: 2-2-1 tie (A,A,B,B,C); Sample 2: 3-2 majority (A,A,A,B,B)
            seed_mod = sampling.seed % 100
            if "Check item 0" in user:
                letter = "A"
            elif "Check item 1" in user:
                letter = {0: "A", 2: "A", 3: "B", 4: "B", 5: "C"}[seed_mod]
            else:
                letter = {0: "A", 2: "A", 3: "A", 4: "B", 5: "B"}[seed_mod]
            content = f"Reasoning: Checked visual evidence.\nFinal answer: \\boxed{{{letter}}}"
        return GenerationResponse(
            content,
            prompt_tokens=10,
            completion_tokens=4,
            logprobs=[-0.1, -0.1, -0.2, -0.1],
            finish_reason="stop",
            latency_seconds=0.05,
        )


class _OpenTextEmbedder:
    device = "cuda"
    thread_count = 4
    dtype = "torch.bfloat16"

    def encode(self, text, *, query=False):
        if "AGREE" in text:
            return (1.0, 0.0)
        return (0.0, 1.0)


class _OpenGatingBackend:
    model_name = "fake-vlm"

    def generate(self, system, user, images, sampling):
        if system in (RULE_SYSTEM_POS_V2, RULE_SYSTEM_NEG_V2):
            content = json.dumps({"condition": "OCR reading tasks", "rule": "Read signage directly from the image."})
        elif system.startswith("Decide if the stored material"):
            content = json.dumps({"contains_question": False, "reason": "general"})
        elif system == VERIFIER_SYSTEM_V2:
            content = json.dumps({"applicable": True, "reason": "method transfers"})
        else:
            seed_mod = sampling.seed % 100
            if "Open 0" in user:
                # Teacher + all 4 Students agree (support=5, confident!)
                content = "AGREE"
            elif "Open 1" in user:
                # Teacher + 3 Students agree, 1 disagrees (support=4, uncertain -> inject + write!)
                content = "DIFFERENT" if seed_mod == 5 else "AGREE"
            else:
                # Teacher + 1 Student agree, 3 disagree (support=2 < 3 -> uncertain -> inject, write gated!)
                content = "AGREE" if seed_mod in (0, 2) else "DIFFERENT"
        return GenerationResponse(
            content,
            prompt_tokens=10,
            completion_tokens=2,
            logprobs=[-0.1, -0.1],
            finish_reason="stop",
            latency_seconds=0.05,
        )


class ConfidenceGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.imgs = []
        for i in range(4):
            p = self.root / f"img_{i}.png"
            p.write_bytes(_png_bytes((20 * i, 60, 180)))
            self.imgs.append(str(p))

    def test_closed_asymmetric_confidence_gating_and_none_rewrite(self):
        samples = [
            MultimodalSample(str(i), "scienceqa_img", f"Check item {i}.", (self.imgs[i],), ("x", "y", "z"), {"question_type": "multi_choice"})
            for i in range(3)
        ]
        backend = _ClosedGatingBackend()
        out = self.root / "closed_gate"
        th = FrozenThreshold(-1.0, "text", tuple(f"scienceqa_img:{s.sample_id}" for s in samples), "0" * 64)
        RuleMemoryRunner(
            backend,
            _OpenTextEmbedder(),
            samples,
            out,
            "in_sha",
            "mrev",
            "erev",
            rewrite_mode="none",
            rule_embedder=_RuleEmbedder(),
            rule_store="evidence",
            query_mode="text",
            phase="smoke",
            threshold=th,
            threshold_sha256="",
            context_fits=lambda *args: True,
            rule_style="contrastive_v2",
            max_injected_per_kind=1,
            verifier_style="method_transfer_v2",
            evidence_injection="text_only",
            min_positive_support=3,
            inject_gate="disagreement",
        ).run()

        self.assertEqual(backend.rewrite_calls, 0)
        rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
        # Sample 0: 5/5 unanimous -> injection gated (confident!), still writes positive rule (support=5)
        self.assertTrue(rows[0]["rule_memory"]["injection_gated_confident"])
        self.assertFalse(rows[0]["rule_memory"]["write_gated_low_consensus"])
        self.assertEqual(len(rows[0]["written_rules"]), 1)
        # Sample 1: 2-2-1 tie -> NOT injection gated (retrieves & injects!), write gated (support=2 < 3)
        self.assertFalse(rows[1]["rule_memory"]["injection_gated_confident"])
        self.assertTrue(rows[1]["rule_memory"]["write_gated_low_consensus"])
        self.assertEqual(sum(1 for r in rows[1]["rule_memory"]["records"] if r["injected"]), 1)
        self.assertEqual(len(rows[1]["written_rules"]), 0)
        # Sample 2: 3-2 majority -> NOT injection gated (injects!), writes pos+neg (support=3 >= 3)
        self.assertFalse(rows[2]["rule_memory"]["injection_gated_confident"])
        self.assertFalse(rows[2]["rule_memory"]["write_gated_low_consensus"])
        self.assertEqual(len(rows[2]["written_rules"]), 2)

        rep = audit_rules(out, 3)
        self.assertEqual(rep["injection_gated_confident"], 1)
        self.assertEqual(rep["write_gated_low_consensus"], 1)

    def test_open_asymmetric_confidence_gating(self):
        samples = [
            MultimodalSample(str(i), "textvqa", f"Open {i}?", (self.imgs[i],), (), {})
            for i in range(3)
        ]
        out = self.root / "open_gate"
        th = FrozenThreshold(-1.0, "text", tuple(f"textvqa:{s.sample_id}" for s in samples), "0" * 64)
        RuleMemoryRunner(
            _OpenGatingBackend(),
            _OpenTextEmbedder(),
            samples,
            out,
            "in_sha",
            "mrev",
            "erev",
            rewrite_mode="none",
            open_partition="cosine_0_5",
            rule_embedder=_RuleEmbedder(),
            rule_store="evidence",
            query_mode="text",
            phase="smoke",
            threshold=th,
            threshold_sha256="",
            context_fits=lambda *args: True,
            rule_style="contrastive_v2",
            max_injected_per_kind=1,
            verifier_style="method_transfer_v2",
            evidence_injection="text_only",
            min_positive_support=3,
            inject_gate="disagreement",
        ).run()

        rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
        # Open 0: all 4 students agree (>= 0.5) -> injection gated, writes 1 positive rule
        self.assertTrue(rows[0]["rule_memory"]["injection_gated_confident"])
        self.assertEqual(len(rows[0]["written_rules"]), 1)
        # Open 1: 1 student disagrees -> NOT injection gated (injects rule 0!), writes pos+neg (support=4 >= 3)
        self.assertFalse(rows[1]["rule_memory"]["injection_gated_confident"])
        self.assertFalse(rows[1]["rule_memory"]["write_gated_low_consensus"])
        self.assertEqual(sum(1 for r in rows[1]["rule_memory"]["records"] if r["injected"]), 1)
        self.assertEqual(len(rows[1]["written_rules"]), 2)
        # Open 2: 3 students disagree (support=2 < 3) -> NOT injection gated, write gated!
        self.assertFalse(rows[2]["rule_memory"]["injection_gated_confident"])
        self.assertTrue(rows[2]["rule_memory"]["write_gated_low_consensus"])
        self.assertEqual(len(rows[2]["written_rules"]), 0)

        rep = audit_rules(out, 3)
        self.assertEqual(rep["injection_gated_confident"], 1)
        self.assertEqual(rep["write_gated_low_consensus"], 1)

    def test_threshold_identity_rejects_mismatched_gates(self):
        cal_s = [MultimodalSample("0", "scienceqa_img", "Check item 0.", (self.imgs[0],), ("a", "b"))]
        ev_s = [MultimodalSample("10", "scienceqa_img", "Check item 10.", (self.imgs[1],), ("a", "b"))]
        th = FrozenThreshold(-1.0, "text", ("scienceqa_img:0",), "0" * 64)
        probe = RuleMemoryRunner(
            _ClosedGatingBackend(),
            _OpenTextEmbedder(),
            cal_s,
            self.root / "probe",
            "in_sha",
            "mrev",
            "erev",
            rewrite_mode="none",
            rule_embedder=_RuleEmbedder(),
            rule_store="evidence",
            query_mode="text",
            phase="calibration",
            threshold=th,
            threshold_sha256="",
            context_fits=lambda *args: True,
            rule_style="contrastive_v2",
            max_injected_per_kind=1,
            verifier_style="method_transfer_v2",
            evidence_injection="text_only",
            min_positive_support=3,
            inject_gate="disagreement",
        )
        frozen = freeze_development_threshold(
            query_mode="text",
            development_ids=["scienceqa_img:0"],
            evaluation_ids=["scienceqa_img:10"],
            calibration_records=[
                {"sample_id": "scienceqa_img:0", "query_mode": "text", "rule_id": "r0", "similarity": 0.2, "vlm_applicable": False},
                {"sample_id": "scienceqa_img:0", "query_mode": "text", "rule_id": "r1", "similarity": 0.8, "vlm_applicable": True},
            ],
            identity=probe.rule_identity,
            output=self.root / "th_v4.json",
        )
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            RuleMemoryRunner(
                _ClosedGatingBackend(),
                _OpenTextEmbedder(),
                ev_s,
                self.root / "bad_eval",
                "in_sha",
                "mrev",
                "erev",
                rewrite_mode="none",
                rule_embedder=_RuleEmbedder(),
                rule_store="evidence",
                query_mode="text",
                phase="evaluation",
                threshold=frozen,
                threshold_sha256="c" * 64,
                context_fits=lambda *args: True,
                rule_style="contrastive_v2",
                max_injected_per_kind=1,
                verifier_style="method_transfer_v2",
                evidence_injection="text_only",
                min_positive_support=1,
                inject_gate="disagreement",
            )

    def test_monotonic_accept_gate_rejects_noisy_rule_and_accepts_confidence_gain(self):
        class _MonotonicBackend(_ClosedGatingBackend):
            def generate(self, system, user, images, sampling):
                if system.startswith(("Rewrite only", "Decide if")) or system in (RULE_SYSTEM_POS_V2, RULE_SYSTEM_NEG_V2, VERIFIER_SYSTEM_V2):
                    return super().generate(system, user, images, sampling)
                seed_mod = sampling.seed % 100
                has_rule = "Historical guidance" in system
                if "Check item 0" in user:
                    # 5/5 unanimous -> writes 1 positive rule
                    letter, lp = "A", [-0.1, -0.1, -0.1, -0.1]
                elif "Check item 1" in user:
                    # nomem: 3-2 majority A with low PPL; full (with rule): degrades to 2-2-1 tie B -> MUST REJECT!
                    if not has_rule:
                        letter = {0: "A", 2: "A", 3: "A", 4: "B", 5: "B"}[seed_mod]
                        lp = [-0.1, -0.1, -0.1, -0.1]
                    else:
                        letter = {0: "B", 2: "B", 3: "A", 4: "A", 5: "C"}[seed_mod]
                        lp = [-0.3, -0.3, -0.3, -0.3]
                else:
                    # nomem: 3-2 A; full (with rule): upgrades to 5/5 unanimous B -> MUST ACCEPT!
                    if not has_rule:
                        letter = {0: "A", 2: "A", 3: "A", 4: "B", 5: "B"}[seed_mod]
                        lp = [-0.2, -0.2, -0.2, -0.2]
                    else:
                        letter = "B"
                        lp = [-0.1, -0.1, -0.1, -0.1]
                return GenerationResponse(
                    f"Reasoning: step.\nFinal answer: \\boxed{{{letter}}}",
                    prompt_tokens=10,
                    completion_tokens=4,
                    logprobs=lp,
                    finish_reason="stop",
                    latency_seconds=0.05,
                )

        samples = [
            MultimodalSample(str(i), "scienceqa_img", f"Check item {i}.", (self.imgs[i],), ("x", "y", "z"), {"question_type": "multi_choice"})
            for i in range(3)
        ]
        out = self.root / "monotonic_gate"
        th = FrozenThreshold(-1.0, "text", tuple(f"scienceqa_img:{s.sample_id}" for s in samples), "0" * 64)
        RuleMemoryRunner(
            _MonotonicBackend(),
            _OpenTextEmbedder(),
            samples,
            out,
            "in_sha",
            "mrev",
            "erev",
            rewrite_mode="none",
            rule_embedder=_RuleEmbedder(),
            rule_store="evidence",
            query_mode="text",
            phase="smoke",
            threshold=th,
            threshold_sha256="",
            context_fits=lambda *args: True,
            rule_style="contrastive_v2",
            max_injected_per_kind=1,
            verifier_style="method_transfer_v2",
            evidence_injection="text_only",
            min_positive_support=3,
            inject_gate="disagreement",
            accept_gate="monotonic",
        ).run()

        rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
        # Sample 1: noisy rule degraded 3-2 -> 2-2-1, must fall back to nomem 'a'!
        self.assertTrue(rows[1]["rule_memory"]["accept_gated_fallback"])
        self.assertEqual(rows[1]["arms"]["tf_ttcl_mm_direct"]["answer"], "a")
        # Sample 2: helpful rule upgraded 3-2 'a' -> 5/5 'b', must accept 'b'!
        self.assertFalse(rows[2]["rule_memory"]["accept_gated_fallback"])
        self.assertEqual(rows[2]["arms"]["tf_ttcl_mm_direct"]["answer"], "b")
        rep = audit_rules(out, 3)
        self.assertEqual(rep["accept_gated_fallback"], 1)


if __name__ == "__main__":
    unittest.main()
