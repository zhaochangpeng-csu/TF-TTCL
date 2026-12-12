import json
import tempfile
import unittest
from pathlib import Path

from core.multimodal.rule_memory import FrozenThreshold
from core.multimodal.rule_runner import ADJUDICATE_SYSTEM, CONTENT_SYSTEM, RULE_SYSTEM_NEG_V2, RULE_SYSTEM_POS_V2, RuleMemoryRunner, VERIFIER_SYSTEM_V2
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


class FakeAdjudicateBackend:
    """Simulates unanimous, switched-challenger, and position-biased disagreement cases."""
    model_name = "fake-vlm"

    def __init__(self, swap_verdicts: list[tuple[str, str]], open_mode: bool = False):
        self.swap_verdicts = list(swap_verdicts)
        self.open_mode = open_mode
        self.calls: list[dict] = []
        self.adj_idx = 0
        self.cand_idx = 0

    def generate(self, system: str, user: str, images, sampling):
        self.calls.append({"system": system, "user": user, "images": list(images), "seed": sampling.seed})
        if system == VERIFIER_SYSTEM_V2:
            return GenerationResponse(json.dumps({"applicable": True, "reason": "transfers"}), completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop")
        if system == CONTENT_SYSTEM:
            return GenerationResponse(json.dumps({"contains_question": False, "reason": "general"}), completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop")
        if system in (RULE_SYSTEM_POS_V2, RULE_SYSTEM_NEG_V2):
            return GenerationResponse(json.dumps({"condition": "geometry task", "rule": "verify angles from figure directly"}), completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop")
        if system == ADJUDICATE_SYSTEM:
            sample_slot = self.adj_idx // 2
            pass_slot = self.adj_idx % 2
            self.adj_idx += 1
            winner = self.swap_verdicts[sample_slot][pass_slot]
            return GenerationResponse(
                json.dumps({"winner": winner, "flaw_in_loser": "misread angle in figure", "reason": "verified against image"}),
                completion_tokens=3, logprobs=[-0.1, -0.1, -0.1], finish_reason="stop",
            )
        # Candidate calls: sample 0 unanimous A; sample 1 & 2 split 3xA vs 2xB
        sample_slot = self.cand_idx // 5
        role_slot = self.cand_idx % 5
        self.cand_idx += 1
        if self.open_mode:
            text = "200" if (sample_slot > 0 and role_slot >= 3) else "20"
            return GenerationResponse(text, completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop")
        if sample_slot == 0:
            ans = "A"
        else:
            ans = "A" if role_slot < 3 else "B"
        return GenerationResponse(
            f"Reasoning step for {ans}.\nFinal answer: \\boxed{{{ans}}}",
            completion_tokens=4, logprobs=[-0.1, -0.1, -0.1, -0.1], finish_reason="stop",
        )


class AdjudicationTests(unittest.TestCase):
    def _samples(self, root: Path) -> list[MultimodalSample]:
        imgs = []
        for i in range(3):
            p = root / f"img_{i}.png"
            p.write_bytes(f"img-bytes-{i}".encode())
            imgs.append(str(p))
        return [
            MultimodalSample("10", "mathvista_mc", "Find angle X?", (imgs[0],), ("10", "20")),
            MultimodalSample("11", "mathvista_mc", "Find angle Y?", (imgs[1],), ("30", "40")),
            MultimodalSample("12", "mathvista_mc", "Find angle Z?", (imgs[2],), ("50", "60")),
        ]

    def test_contrastive_swap_switches_only_on_order_swap_consensus_and_audits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            samples = self._samples(root)
            # Sample 0: unanimous A -> skipped
            # Sample 1: forward='B' (challenger), swapped='A' (challenger) -> SWITCH to B!
            # Sample 2: forward='B' (challenger), swapped='B' (incumbent) -> position bias -> KEEP A!
            backend = FakeAdjudicateBackend([("B", "A"), ("B", "B")])
            ids = tuple(f"mathvista_mc:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run"
            RuleMemoryRunner(
                backend, FakeTextEmbedder(), samples, out, "src", "vlm-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="contrastive_v2",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=3,
                inject_gate="disagreement", accept_gate="always", adjudicate="contrastive_swap",
            ).run()

            rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
            # Sample 0: unanimous -> gated, no adjudication
            self.assertTrue(rows[0]["rule_memory"]["injection_gated_confident"])
            self.assertIsNone(rows[0]["rule_memory"]["adjudication"])
            self.assertEqual(rows[0]["arms"]["tf_ttcl_mm_direct"]["answer"], "a")
            # Sample 1: swapped consensus -> switched to b!
            self.assertTrue(rows[1]["rule_memory"]["adjudication"]["switched"])
            self.assertTrue(rows[1]["rule_memory"]["adjudication"]["rules_conditioned"])
            self.assertEqual(rows[1]["arms"]["select_no_memory"]["answer"], "a")
            self.assertEqual(rows[1]["arms"]["tf_ttcl_mm_direct"]["answer"], "b")
            # Sample 2: position bias -> kept incumbent a!
            self.assertFalse(rows[2]["rule_memory"]["adjudication"]["switched"])
            self.assertEqual(rows[2]["rule_memory"]["adjudication"]["status"], "disagreed_keep_incumbent")
            self.assertEqual(rows[2]["arms"]["tf_ttcl_mm_direct"]["answer"], "a")

            rep = audit(out, 3)
            self.assertEqual(rep["injection_gated_confident"], 1)
            self.assertEqual(rep["adjudication_runs"], 2)
            self.assertEqual(rep["adjudication_switched"], 1)
            self.assertEqual(rep["adjudication_disagreed"], 1)

    def test_contrastive_swap_nomem_ablation_writes_no_rules_and_audits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            samples = self._samples(root)
            backend = FakeAdjudicateBackend([("B", "A"), ("A", "B")])
            ids = tuple(f"mathvista_mc:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_nomem"
            RuleMemoryRunner(
                backend, FakeTextEmbedder(), samples, out, "src", "vlm-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="contrastive_v2",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=3,
                inject_gate="disagreement", accept_gate="always", adjudicate="contrastive_swap_nomem",
            ).run()
            rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(rows[1]["arms"]["tf_ttcl_mm_direct"]["answer"], "b")
            self.assertFalse(rows[1]["rule_memory"]["adjudication"]["rules_conditioned"])
            self.assertEqual(rows[2]["rule_memory"]["adjudication"]["status"], "confirmed_incumbent")
            rep = audit(out, 3)
            self.assertEqual(rep["rule_count"], 0)
            self.assertEqual(rep["adjudication_runs"], 2)
            self.assertEqual(rep["adjudication_switched"], 1)
            self.assertEqual(rep["adjudication_confirmed"], 1)

    def test_open_task_contrastive_swap_switches_text_answer_and_audits(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            imgs = []
            for i in range(2):
                p = root / f"tv_{i}.png"
                p.write_bytes(f"tv-{i}".encode())
                imgs.append(str(p))
            samples = [
                MultimodalSample("1", "textvqa", "What number?", (imgs[0],), ()),
                MultimodalSample("2", "textvqa", "What speed?", (imgs[1],), ()),
            ]
            backend = FakeAdjudicateBackend([("B", "A")], open_mode=True)
            ids = tuple(f"textvqa:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_tv"
            RuleMemoryRunner(
                backend, FakeTextEmbedder(), samples, out, "src", "vlm-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="contrastive_v2",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=3,
                inject_gate="disagreement", accept_gate="always", adjudicate="contrastive_swap",
            ).run()
            rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["arms"]["tf_ttcl_mm_direct"]["final_answer"], "20")
            self.assertEqual(rows[1]["arms"]["select_no_memory"]["final_answer"], "20")
            self.assertEqual(rows[1]["arms"]["tf_ttcl_mm_direct"]["final_answer"], "200")
            rep = audit(out, 2)
            self.assertEqual(rep["injection_gated_confident"], 1)
            self.assertEqual(rep["adjudication_switched"], 1)

    def test_rule_gated_swap_skips_adjudication_when_no_rules_verified(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            samples = self._samples(root)
            # Sample 0 unanimous A writes 1 rule; sample 1 split with rule -> adjudicates & switches;
            # sample 2 split with verifier returning False -> skips adjudication & keeps incumbent!
            class SelectiveVerifierBackend(FakeAdjudicateBackend):
                def __init__(self):
                    super().__init__([("B", "A")])
                    self.verify_calls = 0
                def generate(self, system, user, images, sampling):
                    if system == VERIFIER_SYSTEM_V2:
                        self.verify_calls += 1
                        ok = (self.verify_calls == 1)
                        return GenerationResponse(json.dumps({"applicable": ok, "reason": "ok" if ok else "no"}), completion_tokens=2, logprobs=[-0.1, -0.1], finish_reason="stop")
                    return super().generate(system, user, images, sampling)
            backend = SelectiveVerifierBackend()
            ids = tuple(f"mathvista_mc:{s.sample_id}" for s in samples)
            th = FrozenThreshold(-1.0, "image_text", ids, "0" * 64)
            out = root / "run_rg"
            RuleMemoryRunner(
                backend, FakeTextEmbedder(), samples, out, "src", "vlm-rev", "emb-rev",
                rewrite_mode="none", rule_embedder=FakeRuleEmbedder(), rule_store="evidence",
                query_mode="image_text", phase="calibration", threshold=th, threshold_sha256="",
                context_fits=lambda *a, **k: True, rule_style="contrastive_v2",
                max_injected_per_kind=1, verifier_style="method_transfer_v2",
                evidence_injection="text_only", min_positive_support=3,
                inject_gate="disagreement", accept_gate="always", adjudicate="rule_gated_swap",
            ).run()
            rows = [json.loads(l) for l in (out / "predictions.jsonl").read_text().splitlines()]
            self.assertTrue(rows[1]["rule_memory"]["adjudication"]["switched"])
            self.assertEqual(rows[1]["arms"]["tf_ttcl_mm_direct"]["answer"], "b")
            self.assertIsNone(rows[2]["rule_memory"]["adjudication"])
            self.assertEqual(rows[2]["arms"]["tf_ttcl_mm_direct"]["answer"], "a")
            rep = audit(out, 3)
            self.assertEqual(rep["adjudication_runs"], 1)
            self.assertEqual(rep["adjudication_switched"], 1)


if __name__ == "__main__":
    unittest.main()
