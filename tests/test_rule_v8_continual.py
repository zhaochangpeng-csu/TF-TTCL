import json
import tempfile
import unittest
from pathlib import Path

from core.multimodal.rule_memory import FrozenThreshold
from core.multimodal.rule_runner import (
    CONTENT_SYSTEM,
    RULE_SYSTEM_NEG_V3,
    RULE_SYSTEM_POS_V3,
    RuleMemoryRunner,
    VERIFIER_SYSTEM_V2,
    VISUAL_GROUNDING_CLOSED,
)
from core.multimodal.schema import GenerationResponse, MultimodalSample
from scripts.audit_rule_memory import audit


class FakeRuleEmbedder:
    revision = "rule-emb-rev"
    code_revision = "rule-code-rev"
    dtype = "torch.bfloat16"
    instruction = "Retrieve rules."

    def rule(self, text: str) -> list[float]:
        return [1.0, 0.0]

    def query(self, question: str, query_mode: str, image_path: str | None) -> list[float]:
        return [1.0, 0.0]


class FakeTextEmbedder:
    def encode(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeV8Backend:
    model_name = "fake-vlm"

    def __init__(self):
        self.calls: list[dict] = []

    def generate(self, system: str, user: str, images, sampling):
        self.calls.append({"system": system, "user": user, "images": list(images), "seed": sampling.seed})
        if system == VERIFIER_SYSTEM_V2:
            return GenerationResponse(
                json.dumps({"applicable": True, "reason": "transfers"}),
                completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop",
            )
        if system == CONTENT_SYSTEM:
            return GenerationResponse(
                json.dumps({"contains_question": False, "reason": "general"}),
                completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop",
            )
        if system == RULE_SYSTEM_POS_V3:
            return GenerationResponse(
                json.dumps({"condition": "solution concentration diagram", "rule": "count solute dots and compare liquid height"}),
                completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop",
            )
        if system == RULE_SYSTEM_NEG_V3:
            return GenerationResponse(
                json.dumps({"condition": "solution concentration diagram", "rule": "avoid judging density without checking liquid volume"}),
                completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop",
            )

        offset = sampling.seed % 100
        sample_idx = sampling.seed // 100
        is_v2 = offset >= 50

        if sample_idx == 0:
            # Easy unanimous sample: all 5 say A -> must NOT write rules under hard_only!
            ans = "A"
        elif sample_idx == 1:
            # First hard sample (no rules yet!): 3 A, 2 B in nomem; 4 B, 1 A in v2 -> B wins 6 vs 4 -> writes pos+neg rules!
            if not is_v2:
                ans = "A" if offset in (0, 2, 3) else "B"
            else:
                ans = "B" if offset != 54 else "A"
        elif sample_idx == 2:
            # Second hard sample with 5-5 tie -> positive_support=5 < 6 -> write_gated_low_consensus!
            if not is_v2:
                ans = "A" if offset in (0, 2, 3) else "B"
            else:
                ans = "B" if offset in (50, 51, 52) else "A"
        else:
            # Third hard sample: should receive verified visual_checklist_v3 rules from sample 1!
            if not is_v2:
                ans = "A" if offset in (0, 2, 3) else "B"
            else:
                ans = "B" if "[VISUAL VERIFICATION CHECKLIST]" in system else "A"

        # Give v2 candidates strictly lower PPL (-0.05 vs -0.1) so selected representative is a v2_* role!
        lp = [-0.05, -0.05, -0.05, -0.05] if is_v2 else [-0.1, -0.1, -0.1, -0.1]
        return GenerationResponse(
            f"Step-by-step reasoning for {ans}.\nFinal answer: \\boxed{{{ans}}}",
            completion_tokens=4, logprobs=lp, finish_reason="stop",
        )


class RuleV8ContinualTests(unittest.TestCase):
    def test_v8_hard_only_visual_checklist_pool10_and_audit(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            imgs = []
            for i in range(4):
                p = root / f"img_{i}.png"
                Image.new("RGB", (200, 200), (100 + i * 10, 120, 140)).save(p)
                imgs.append(str(p))
            samples = [
                MultimodalSample("20", "scienceqa_img", "Which beaker has higher concentration?", (imgs[0],), ("Left", "Right")),
                MultimodalSample("21", "scienceqa_img", "Compare particle density in two containers.", (imgs[1],), ("A", "B")),
                MultimodalSample("22", "scienceqa_img", "Which flask is more concentrated?", (imgs[2],), ("First", "Second")),
                MultimodalSample("23", "scienceqa_img", "Compare solution strength across jars.", (imgs[3],), ("Jar 1", "Jar 2")),
            ]
            backend = FakeV8Backend()
            ids = tuple(f"scienceqa_img:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_v8"
            RuleMemoryRunner(
                backend, FakeTextEmbedder(), samples, out, "src", "vlm-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="visual_checklist_v3",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=6,
                inject_gate="disagreement", accept_gate="always",
                fusion="pool10_hard_rule", write_scope="hard_only",
            ).run()

            rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
            # Sample 0: easy unanimous -> gated & write_gated_easy -> 0 rules written!
            self.assertTrue(rows[0]["rule_memory"]["injection_gated_confident"])
            self.assertTrue(rows[0]["rule_memory"]["write_gated_easy"])
            self.assertEqual(len(rows[0]["written_rules"]), 0)

            # Sample 1: hard, 0 rules before -> clean original image & no VISUAL_GROUNDING_CLOSED -> resolves 6/10 -> writes 2 rules!
            self.assertEqual(rows[1]["memory_size_before"], 0)
            self.assertFalse(rows[1]["rule_memory"]["pool10"]["enhanced_image_used"])
            self.assertFalse(rows[1]["rule_memory"]["pool10"]["rules_conditioned"])
            self.assertEqual(rows[1]["arms"]["tf_ttcl_mm_direct"]["answer"], "b")
            self.assertEqual(len(rows[1]["written_rules"]), 2)
            self.assertTrue(any(wr["source_role"].startswith("v2_") for wr in rows[1]["written_rules"]))
            self.assertFalse(any(VISUAL_GROUNDING_CLOSED in c["system"] for c in backend.calls))

            # Sample 2: hard, 5-5 tie -> positive_support=5 < 6 -> write_gated_low_consensus -> 0 rules written!
            self.assertEqual(rows[2]["memory_size_before"], 2)
            self.assertTrue(rows[2]["rule_memory"]["write_gated_low_consensus"])
            self.assertEqual(len(rows[2]["written_rules"]), 0)

            # Sample 3: hard, receives visual_checklist_v3 from sample 1 -> flips to B (7 vs 3) -> writes 2 rules!
            self.assertEqual(rows[3]["memory_size_before"], 2)
            self.assertTrue(rows[3]["rule_memory"]["pool10"]["rules_conditioned"])
            self.assertEqual(rows[3]["arms"]["tf_ttcl_mm_direct"]["answer"], "b")
            self.assertEqual(len(rows[3]["written_rules"]), 2)

            rep = audit(out, 4)
            self.assertEqual(rep["write_gated_easy"], 1)
            self.assertEqual(rep["write_gated_low_consensus"], 1)
            self.assertEqual(rep["rule_count"], 4)
            self.assertEqual(rep["pool10_enhanced_image"], 0)
            self.assertEqual(rep["pool10_runs"], 3)

    def test_v82_unanimous_only_high_purity_write_and_audit(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            imgs = []
            for i in range(2):
                p = root / f"img_{i}.png"
                Image.new("RGB", (200, 200), (100 + i * 10, 120, 140)).save(p)
                imgs.append(str(p))
            samples = [
                MultimodalSample("30", "scienceqa_img", "Which beaker has higher concentration?", (imgs[0],), ("Left", "Right")),
                MultimodalSample("31", "scienceqa_img", "Compare particle density in two containers.", (imgs[1],), ("A", "B")),
            ]
            backend = FakeV8Backend()
            ids = tuple(f"scienceqa_img:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_v82"
            RuleMemoryRunner(
                backend, FakeTextEmbedder(), samples, out, "src", "vlm-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="visual_checklist_v3",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=5,
                inject_gate="disagreement", accept_gate="always",
                fusion="pool10_hard_rule", write_scope="unanimous_only",
            ).run()
            rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
            # Sample 0: unanimous 5/5 -> writes 1 positive high-purity rule!
            self.assertEqual(len(rows[0]["written_rules"]), 1)
            self.assertEqual(rows[0]["written_rules"][0]["kind"], "positive")
            self.assertFalse(rows[0]["rule_memory"]["write_gated_uncertain"])
            # Sample 1: disagreement -> receives sample 0's pure positive rule, writes 0 noisy rules!
            self.assertEqual(rows[1]["memory_size_before"], 1)
            self.assertTrue(rows[1]["rule_memory"]["pool10"]["rules_conditioned"])
            self.assertTrue(rows[1]["rule_memory"]["write_gated_uncertain"])
            self.assertEqual(len(rows[1]["written_rules"]), 0)
            rep = audit(out, 2)
            self.assertEqual(rep["write_gated_uncertain"], 1)
            self.assertEqual(rep["rule_count"], 1)

    def test_decoupled_verifier_backend_isolation_and_audit(self):
        from PIL import Image
        class FakeStrongVerifier:
            model_name = "Qwen/Qwen3-VL-8B-Instruct"
            def __init__(self):
                self.calls = []
            def generate(self, system, user, images, sampling):
                self.calls.append({"system": system, "user": user, "images": list(images)})
                return GenerationResponse(
                    json.dumps({"applicable": True, "reason": "strong verifier accepted"}),
                    completion_tokens=4, logprobs=[-0.05] * 4, finish_reason="stop",
                )

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            imgs = []
            for i in range(2):
                p = root / f"img_{i}.png"
                Image.new("RGB", (200, 200), (100 + i * 10, 120, 140)).save(p)
                imgs.append(str(p))
            samples = [
                MultimodalSample("40", "scienceqa_img", "Which beaker has higher concentration?", (imgs[0],), ("Left", "Right")),
                MultimodalSample("41", "scienceqa_img", "Compare particle density in two containers.", (imgs[1],), ("A", "B")),
            ]
            solver = FakeV8Backend()
            verifier = FakeStrongVerifier()
            ids = tuple(f"scienceqa_img:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_decoupled"
            RuleMemoryRunner(
                solver, FakeTextEmbedder(), samples, out, "src", "vlm-3b-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="visual_checklist_v3",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=5,
                inject_gate="disagreement", accept_gate="always",
                fusion="pool10_hard_rule", write_scope="unanimous_only",
                verifier_backend=verifier, verifier_context_fits=lambda *a, **k: True,
                verifier_model_revision="vlm-8b-rev",
            ).run()
            # Verifier received the rule applicability call; solver did NOT receive any applicability call!
            self.assertEqual(len(verifier.calls), 1)
            self.assertFalse(any(c["system"] == VERIFIER_SYSTEM_V2 for c in solver.calls))
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["rule_verifier_model"], "Qwen/Qwen3-VL-8B-Instruct")
            self.assertEqual(manifest["rule_verifier_revision"], "vlm-8b-rev")
            self.assertEqual(manifest["rule_threshold_identity"]["verifier_model"], "Qwen/Qwen3-VL-8B-Instruct")
            self.assertEqual(manifest["rule_threshold_identity"]["verifier_revision"], "vlm-8b-rev")
            rep = audit(out, 2)
            self.assertEqual(rep["verification_true"], 1)
            self.assertEqual(rep["rule_count"], 1)


if __name__ == "__main__":
    unittest.main()
