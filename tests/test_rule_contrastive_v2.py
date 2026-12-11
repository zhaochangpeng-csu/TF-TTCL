import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from core.multimodal.rule_memory import FrozenThreshold, freeze_development_threshold
from core.multimodal.rule_runner import RULE_SYSTEM_NEG_V2, RULE_SYSTEM_POS_V2, RuleMemoryRunner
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


class _TextEmbedder:
    device = "cuda"
    thread_count = 4
    dtype = "torch.bfloat16"

    def encode(self, text, *, query=False):
        return (1.0, 0.0)


class _ContrastiveBackend:
    model_name = "fake-vlm"

    def __init__(self):
        self.summary_calls = []
        self.verify_calls = 0
        self.candidate_systems = []
        self._student_flip = 0

    def generate(self, system, user, images, sampling):
        if system.startswith("Rewrite only"):
            content = json.dumps({"questions": ["Q1", "Q2", "Q3", "Q4"]})
        elif system in (RULE_SYSTEM_POS_V2, RULE_SYSTEM_NEG_V2):
            self.summary_calls.append((system, user))
            if system == RULE_SYSTEM_NEG_V2:
                content = json.dumps({"condition": "Magnet polarity tasks", "rule": "Avoid assuming identical poles attract."})
            else:
                content = json.dumps({"condition": "Magnet polarity tasks", "rule": "Check whether facing poles are alike or opposite."})
        elif system.startswith("Decide if the stored material"):
            content = json.dumps({"contains_question": False, "reason": "general"})
        elif system.startswith("Determine whether the historical rule"):
            self.verify_calls += 1
            content = json.dumps({"applicable": True, "reason": "relevant strategy"})
        else:
            self.candidate_systems.append(system)
            # Create disagreement on students so BOTH positive and negative rules are written!
            self._student_flip += 1
            letter = "A" if self._student_flip % 3 != 0 else "B"
            content = f"Reasoning: Checked visual evidence step by step.\nFinal answer: \\boxed{{{letter}}}"
        return GenerationResponse(
            content,
            prompt_tokens=10,
            completion_tokens=4,
            logprobs=[-0.1, -0.1, -0.2, -0.1],
            finish_reason="stop",
            latency_seconds=0.05,
        )


class ContrastiveRuleV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.imgs = []
        for i in range(4):
            p = self.root / f"img_{i}.png"
            p.write_bytes(_png_bytes((20 * i, 80, 140)))
            self.imgs.append(str(p))

    def _samples(self, start_id=0, n=3):
        return [
            MultimodalSample(
                str(start_id + i),
                "scienceqa_img",
                f"Check item {start_id + i}.",
                (self.imgs[i % len(self.imgs)],),
                ("repel", "attract"),
                {"question_type": "multi_choice"},
            )
            for i in range(n)
        ]

    def test_contrastive_negative_prompt_and_calibration_cap(self):
        backend = _ContrastiveBackend()
        samples = self._samples(0, 3)
        out = self.root / "cal"
        th = FrozenThreshold(-1.0, "text", tuple(f"scienceqa_img:{s.sample_id}" for s in samples), "0" * 64)
        runner = RuleMemoryRunner(
            backend,
            _TextEmbedder(),
            samples,
            out,
            "in_sha",
            "mrev",
            "erev",
            rule_embedder=_RuleEmbedder(),
            rule_store="text",
            query_mode="text",
            phase="calibration",
            threshold=th,
            threshold_sha256="",
            context_fits=lambda *args: True,
            rule_style="contrastive_v2",
            max_injected_per_kind=1,
        )
        runner.run()

        # Verify negative rule summary prompt received BOTH positive and negative reasoning!
        neg_calls = [u for s, u in backend.summary_calls if s == RULE_SYSTEM_NEG_V2]
        self.assertGreaterEqual(len(neg_calls), 1)
        self.assertIn("Preferred positive reasoning (for contrast):", neg_calls[0])
        self.assertIn("Negative candidate reasoning (identify the mistake to avoid):", neg_calls[0])

        # Verify structured positive/negative headers in injected prompt
        self.assertTrue(any("[POSITIVE STRATEGIES - Apply if relevant]" in s for s in backend.candidate_systems))
        self.assertTrue(any("[NEGATIVE PITFALLS - Mistakes to AVOID]" in s for s in backend.candidate_systems))

        # Verify audit passes, injection capped at <= 1 per kind, and calibration still verified post-cap rules!
        rep = audit_rules(out, 3)
        self.assertGreaterEqual(rep["injection_capped"], 1)
        rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
        # Sample 2 sees 2 positive + 2 negative prior rules: in calibration all 4 are verified, max 2 injected!
        s2_recs = rows[2]["rule_memory"]["records"]
        self.assertEqual(sum(1 for r in s2_recs if r["verification"] is True), 4)
        self.assertEqual(sum(1 for r in s2_recs if r["injected"] and r["kind"] == "positive"), 1)
        self.assertEqual(sum(1 for r in s2_recs if r["injected"] and r["kind"] == "negative"), 1)

    def test_evaluation_cap_skips_post_cap_verifier_and_rejects_v1_threshold(self):
        cal_samples = self._samples(0, 2)
        eval_samples = self._samples(10, 3)
        # First check: a v1 threshold identity (without rule_style / max_injected_per_kind) is rejected by v2 runner!
        dummy_v1_tf = self.root / "v1_th.json"
        th_v1 = freeze_development_threshold(
            query_mode="text",
            development_ids=[f"scienceqa_img:{s.sample_id}" for s in cal_samples],
            evaluation_ids=[f"scienceqa_img:{s.sample_id}" for s in eval_samples],
            calibration_records=[
                {"sample_id": "scienceqa_img:0", "query_mode": "text", "rule_id": "r0", "similarity": 0.2, "vlm_applicable": False},
                {"sample_id": "scienceqa_img:1", "query_mode": "text", "rule_id": "r1", "similarity": 0.8, "vlm_applicable": True},
            ],
            identity={"rule_store": "text"},
            output=dummy_v1_tf,
        )
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            RuleMemoryRunner(
                _ContrastiveBackend(),
                _TextEmbedder(),
                eval_samples,
                self.root / "bad_eval",
                "in_sha",
                "mrev",
                "erev",
                rule_embedder=_RuleEmbedder(),
                rule_store="text",
                query_mode="text",
                phase="evaluation",
                threshold=th_v1,
                threshold_sha256="a" * 64,
                context_fits=lambda *args: True,
                rule_style="contrastive_v2",
                max_injected_per_kind=1,
            )

        # In smoke/evaluation phase, post-cap rules skip VLM verification!
        backend = _ContrastiveBackend()
        out = self.root / "smoke_eval"
        th = FrozenThreshold(-1.0, "text", tuple(f"scienceqa_img:{s.sample_id}" for s in eval_samples), "0" * 64)
        RuleMemoryRunner(
            backend,
            _TextEmbedder(),
            eval_samples,
            out,
            "in_sha",
            "mrev",
            "erev",
            rule_embedder=_RuleEmbedder(),
            rule_store="text",
            query_mode="text",
            phase="smoke",
            threshold=th,
            threshold_sha256="",
            context_fits=lambda *args: True,
            rule_style="contrastive_v2",
            max_injected_per_kind=1,
        ).run()
        rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
        # Sample 2 sees 2 pos + 2 neg prior rules; cap=1 per kind skips verification for the 2nd of each kind!
        s2_recs = rows[2]["rule_memory"]["records"]
        capped = [r for r in s2_recs if r["reason"] == "injection_cap"]
        self.assertEqual(len(capped), 2)
        self.assertTrue(all(r["verification_status"] == "not_checked" for r in capped))
        self.assertEqual(audit_rules(out, 3)["injection_capped"], 2)


if __name__ == "__main__":
    unittest.main()
