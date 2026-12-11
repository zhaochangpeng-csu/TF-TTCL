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


class _TextEmbedder:
    device = "cuda"
    thread_count = 4
    dtype = "torch.bfloat16"

    def encode(self, text, *, query=False):
        return (1.0, 0.0)


class _EvidenceV2Backend:
    model_name = "fake-vlm"

    def __init__(self):
        self.verify_calls = []
        self.candidate_calls = []
        self._flip = 0

    def generate(self, system, user, images, sampling):
        if system.startswith("Rewrite only"):
            content = json.dumps({"questions": ["Q1", "Q2", "Q3", "Q4"]})
        elif system in (RULE_SYSTEM_POS_V2, RULE_SYSTEM_NEG_V2):
            if system == RULE_SYSTEM_NEG_V2:
                content = json.dumps(
                    {"condition": "Geometry tasks", "rule": "Avoid swapping triangle side lengths."}
                )
            else:
                content = json.dumps(
                    {"condition": "Geometry tasks", "rule": "Identify the base and perpendicular height before multiplying."}
                )
        elif system.startswith("Decide if the stored material"):
            content = json.dumps({"contains_question": False, "reason": "general"})
        elif system == VERIFIER_SYSTEM_V2:
            self.verify_calls.append((system, user, list(images)))
            content = json.dumps({"applicable": True, "reason": "method transfers across different labels"})
        else:
            self.candidate_calls.append((system, user, list(images)))
            self._flip += 1
            letter = "A" if self._flip % 3 != 0 else "B"
            content = f"Reasoning: Checked visual evidence step by step.\nFinal answer: \\boxed{{{letter}}}"
        return GenerationResponse(
            content,
            prompt_tokens=10,
            completion_tokens=4,
            logprobs=[-0.1, -0.1, -0.2, -0.1],
            finish_reason="stop",
            latency_seconds=0.05,
        )


class DecoupledEvidenceV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.imgs = []
        for i in range(4):
            p = self.root / f"img_{i}.png"
            p.write_bytes(_png_bytes((30 * i, 90, 160)))
            self.imgs.append(str(p))

    def _samples(self, start_id=0, n=3):
        return [
            MultimodalSample(
                str(start_id + i),
                "scienceqa_img",
                f"Check item {start_id + i}.",
                (self.imgs[i % len(self.imgs)],),
                ("yes", "no"),
                {"question_type": "multi_choice"},
            )
            for i in range(n)
        ]

    def test_text_only_evidence_verifies_with_image_and_injects_no_historical_images(self):
        backend = _EvidenceV2Backend()
        samples = self._samples(0, 3)
        out = self.root / "ev_text_only"
        th = FrozenThreshold(-1.0, "text", tuple(f"scienceqa_img:{s.sample_id}" for s in samples), "0" * 64)
        RuleMemoryRunner(
            backend,
            _TextEmbedder(),
            samples,
            out,
            "in_sha",
            "mrev",
            "erev",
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
        ).run()

        # Verifier must see VERIFIER_SYSTEM_V2, rule kind, and 2 images (current + historical)!
        self.assertGreaterEqual(len(backend.verify_calls), 2)
        for sys_p, user_p, imgs in backend.verify_calls:
            self.assertEqual(sys_p, VERIFIER_SYSTEM_V2)
            self.assertIn("Rule kind:", user_p)
            self.assertIn("NOT to require matching entities", user_p)
            self.assertEqual(len(imgs), 2)

        # Solver calls must NEVER receive historical images or raw trajectories!
        rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
        self.assertEqual(rows[1]["rule_memory"]["injected_evidence_hashes"], [])
        injected_s1 = [r for r in rows[1]["rule_memory"]["records"] if r["injected"]]
        self.assertEqual(len(injected_s1), 2)
        self.assertTrue(all("image_hash" not in r and "verified_image_hash" in r for r in injected_s1))
        for call in rows[1]["arms"]["tf_ttcl_mm_direct"]["calls"]:
            if "role" in call:
                self.assertEqual(len(call["image_paths"]), 1)
                self.assertNotIn("candidate trajectory:", call["system"])
                self.assertIn("[POSITIVE STRATEGIES - Apply if relevant]", call["system"])
                self.assertIn("[NEGATIVE PITFALLS - Mistakes to AVOID]", call["system"])

        rep = audit_rules(out, 3)
        self.assertEqual(rep["injected"], 4)
        self.assertEqual(rep["injection_capped"], 2)

    def test_bounded_image_injects_at_most_one_historical_image_with_delimiter(self):
        backend = _EvidenceV2Backend()
        samples = self._samples(0, 3)
        out = self.root / "ev_bounded"
        th = FrozenThreshold(-1.0, "image_text", tuple(f"scienceqa_img:{s.sample_id}" for s in samples), "0" * 64)
        RuleMemoryRunner(
            backend,
            _TextEmbedder(),
            samples,
            out,
            "in_sha",
            "mrev",
            "erev",
            rule_embedder=_RuleEmbedder(),
            rule_store="evidence",
            query_mode="image_text",
            phase="smoke",
            threshold=th,
            threshold_sha256="",
            context_fits=lambda *args: True,
            rule_style="contrastive_v2",
            max_injected_per_kind=1,
            verifier_style="method_transfer_v2",
            evidence_injection="bounded_image",
        ).run()

        rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
        # Sample 1 injects 1 positive + 1 negative rule, but ONLY 1 historical image (the positive one)!
        self.assertEqual(len(rows[1]["rule_memory"]["injected_evidence_hashes"]), 1)
        pos_rec = next(r for r in rows[1]["rule_memory"]["records"] if r["injected"] and r["kind"] == "positive")
        neg_rec = next(r for r in rows[1]["rule_memory"]["records"] if r["injected"] and r["kind"] == "negative")
        self.assertIn("image_hash", pos_rec)
        self.assertNotIn("image_hash", neg_rec)
        self.assertIn("verified_image_hash", neg_rec)

        teacher_call = next(c for c in rows[1]["arms"]["tf_ttcl_mm_direct"]["calls"] if c.get("role") == "teacher")
        self.assertEqual(len(teacher_call["image_paths"]), 2)
        self.assertIn('<HISTORICAL_REFERENCE_IMAGE image="2" do_not_copy_entities="true">', teacher_call["system"])
        self.assertNotIn("candidate trajectory:", teacher_call["system"])

        rep = audit_rules(out, 3)
        self.assertEqual(rep["injected"], 4)

    def test_validation_and_threshold_identity_isolation(self):
        samples = self._samples(0, 2)
        eval_samples = self._samples(10, 2)
        th = FrozenThreshold(-1.0, "text", tuple(f"scienceqa_img:{s.sample_id}" for s in samples), "0" * 64)
        with self.assertRaisesRegex(ValueError, "evidence rule store"):
            RuleMemoryRunner(
                _EvidenceV2Backend(),
                _TextEmbedder(),
                samples,
                self.root / "bad_store",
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
                verifier_style="method_transfer_v2",
                evidence_injection="text_only",
            )

        # Build a valid text_only runner to extract its identity, then try to reuse it on bounded_image
        text_only_runner = RuleMemoryRunner(
            _EvidenceV2Backend(),
            _TextEmbedder(),
            samples,
            self.root / "id_probe",
            "in_sha",
            "mrev",
            "erev",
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
        )
        frozen = freeze_development_threshold(
            query_mode="text",
            development_ids=[f"scienceqa_img:{s.sample_id}" for s in samples],
            evaluation_ids=[f"scienceqa_img:{s.sample_id}" for s in eval_samples],
            calibration_records=[
                {"sample_id": "scienceqa_img:0", "query_mode": "text", "rule_id": "r0", "similarity": 0.2, "vlm_applicable": False},
                {"sample_id": "scienceqa_img:1", "query_mode": "text", "rule_id": "r1", "similarity": 0.8, "vlm_applicable": True},
            ],
            identity=text_only_runner.rule_identity,
            output=self.root / "th_text_only.json",
        )
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            RuleMemoryRunner(
                _EvidenceV2Backend(),
                _TextEmbedder(),
                eval_samples,
                self.root / "mismatch_eval",
                "in_sha",
                "mrev",
                "erev",
                rule_embedder=_RuleEmbedder(),
                rule_store="evidence",
                query_mode="text",
                phase="evaluation",
                threshold=frozen,
                threshold_sha256="b" * 64,
                context_fits=lambda *args: True,
                rule_style="contrastive_v2",
                max_injected_per_kind=1,
                verifier_style="method_transfer_v2",
                evidence_injection="bounded_image",
            )


if __name__ == "__main__":
    unittest.main()
