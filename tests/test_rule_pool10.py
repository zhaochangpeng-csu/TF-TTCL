import json
import tempfile
import unittest
from pathlib import Path

from core.multimodal.rule_memory import FrozenThreshold
from core.multimodal.rule_runner import CONTENT_SYSTEM, RULE_SYSTEM_NEG_V2, RULE_SYSTEM_POS_V2, RuleMemoryRunner, VERIFIER_SYSTEM_V2, VISUAL_GROUNDING_CLOSED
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


class FakePool10Backend:
    model_name = "fake-vlm"

    def __init__(self, open_mode: bool = False):
        self.open_mode = open_mode
        self.calls: list[dict] = []

    def generate(self, system: str, user: str, images, sampling):
        self.calls.append({"system": system, "user": user, "images": list(images), "seed": sampling.seed})
        if system == VERIFIER_SYSTEM_V2:
            return GenerationResponse(json.dumps({"applicable": True, "reason": "transfers"}), completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop")
        if system == CONTENT_SYSTEM:
            return GenerationResponse(json.dumps({"contains_question": False, "reason": "general"}), completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop")
        if system in (RULE_SYSTEM_POS_V2, RULE_SYSTEM_NEG_V2):
            return GenerationResponse(json.dumps({"condition": "visual task", "rule": "verify exact labels from image"}), completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop")

        offset = sampling.seed % 100
        sample_idx = sampling.seed // 100
        is_v2 = offset >= 50
        if self.open_mode:
            if sample_idx == 0:
                text = "20"
            elif not is_v2:
                # 3 say "20", 2 say "200"
                text = "20" if offset in (0, 2, 3) else "200"
            else:
                # In enhanced view 2, 4 say "200" -> total 6 vs 4 -> "200" wins!
                text = "200" if offset != 54 else "20"
            return GenerationResponse(text, completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop")

        if sample_idx == 0:
            ans = "A"
        elif not is_v2:
            # 3 say A, 2 say B
            ans = "A" if offset in (0, 2, 3) else "B"
        else:
            # 4 say B in view 2 -> joint 10-cand total: B has 6 vs A has 4 -> B wins!
            ans = "B" if offset != 54 else "A"
        return GenerationResponse(
            f"Reasoning for {ans}.\nFinal answer: \\boxed{{{ans}}}",
            completion_tokens=4, logprobs=[-0.1, -0.1, -0.1, -0.1], finish_reason="stop",
        )


class Pool10Tests(unittest.TestCase):
    def test_pool10_visual_rule_closed_task_joint_fusion_and_audit(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            imgs = []
            for i in range(2):
                p = root / f"img_{i}.png"
                Image.new("RGB", (200, 200), (120, 130, 140)).save(p)
                imgs.append(str(p))
            samples = [
                MultimodalSample("10", "mathvista_mc", "Find angle X?", (imgs[0],), ("10", "20")),
                MultimodalSample("11", "mathvista_mc", "Find angle Y?", (imgs[1],), ("30", "40")),
            ]
            backend = FakePool10Backend(open_mode=False)
            ids = tuple(f"mathvista_mc:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_p10"
            RuleMemoryRunner(
                backend, FakeTextEmbedder(), samples, out, "src", "vlm-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="contrastive_v2",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=3,
                inject_gate="disagreement", accept_gate="always", fusion="pool10_visual_rule",
            ).run()
            rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
            self.assertTrue(rows[0]["rule_memory"]["injection_gated_confident"])
            self.assertIsNone(rows[0]["rule_memory"]["pool10"])
            self.assertEqual(rows[1]["arms"]["select_no_memory"]["answer"], "a")
            self.assertEqual(rows[1]["arms"]["tf_ttcl_mm_direct"]["answer"], "b")
            self.assertTrue(rows[1]["rule_memory"]["pool10"]["switched"])
            self.assertTrue(rows[1]["rule_memory"]["pool10"]["enhanced_image_used"])
            self.assertEqual(rows[1]["rule_memory"]["pool10"]["pool10_support"], 6)
            self.assertTrue(any(VISUAL_GROUNDING_CLOSED in c["system"] for c in backend.calls))
            rep = audit(out, 2)
            self.assertEqual(rep["injection_gated_confident"], 1)
            self.assertEqual(rep["pool10_runs"], 1)
            self.assertEqual(rep["pool10_switched"], 1)
            self.assertEqual(rep["pool10_enhanced_image"], 1)

    def test_pool10_open_and_sc10_ablation_audit(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            imgs = []
            for i in range(2):
                p = root / f"tv_{i}.png"
                Image.new("RGB", (300, 200), (200, 200, 200)).save(p)
                imgs.append(str(p))
            samples = [
                MultimodalSample("1", "textvqa", "What number?", (imgs[0],), ()),
                MultimodalSample("2", "textvqa", "What speed?", (imgs[1],), ()),
            ]
            ids = tuple(f"textvqa:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_tv"
            RuleMemoryRunner(
                FakePool10Backend(open_mode=True), FakeTextEmbedder(), samples, out, "src", "vlm-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="contrastive_v2",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=3,
                inject_gate="disagreement", accept_gate="always", fusion="pool10_visual_rule",
            ).run()
            rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(rows[1]["arms"]["select_no_memory"]["final_answer"], "20")
            self.assertEqual(rows[1]["arms"]["tf_ttcl_mm_direct"]["final_answer"], "200")
            rep = audit(out, 2)
            self.assertEqual(rep["pool10_runs"], 1)
            self.assertEqual(rep["pool10_switched"], 1)

            # Compute-matched SC@10 ablation writes no rules and uses original image
            out_sc = root / "run_sc"
            RuleMemoryRunner(
                FakePool10Backend(open_mode=True), FakeTextEmbedder(), samples, out_sc, "src", "vlm-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="contrastive_v2",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=3,
                inject_gate="disagreement", accept_gate="always", fusion="pool10_sc",
            ).run()
            rep_sc = audit(out_sc, 2)
            self.assertEqual(rep_sc["rule_count"], 0)
            self.assertEqual(rep_sc["pool10_enhanced_image"], 0)
            self.assertEqual(rep_sc["pool10_runs"], 1)


if __name__ == "__main__":
    unittest.main()
