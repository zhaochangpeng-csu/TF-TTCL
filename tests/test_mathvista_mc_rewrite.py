import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from core.multimodal.schema import GenerationResponse, MultimodalSample
from core.multimodal.tf_ttcl_direct_runner import ARMS, DirectRunner
from scripts.audit_mathvista_mc_rewrite import REWRITE_MODES, audit_rewrite_stream
from scripts.prepare_mathvista_freeform_smoke import sha
from scripts.score_mathvista_mc_rewrite50 import evaluate


class _FakeBackend:
    model_name = "fake-vlm"

    def generate(self, system, user, images, sampling):
        if system.startswith("You are a question"):
            question = user.split("Original question: ", 1)[1].split("\n", 1)[0]
            mode = user.split("Mode: ", 1)[1].split(".", 1)[0]
            text = question if mode == "image" else question + " (paraphrased)"
            ops = [] if mode == "text" else [{"op": "contrast", "factor": 1.3}]
            content = json.dumps({"question": text, "operations": ops})
        elif system.startswith("Compare "):
            content = json.dumps({"unchanged": True, "reason": "preserved"})
        elif "<task>" in user:
            content = "Check angle labels carefully before selecting an option."
        else:
            content = "Reasoning: Checked visual evidence carefully.\nFinal answer: \\boxed{B}"
        return GenerationResponse(
            content,
            prompt_tokens=10,
            completion_tokens=4,
            logprobs=[-0.1, -0.2, -0.1, -0.1],
            finish_reason="stop",
            latency_seconds=0.05,
        )


class _FakeEmbedder:
    device = "cuda"
    thread_count = 4
    dtype = "torch.bfloat16"

    def encode(self, text, *, query=False):
        return (1.0, 0.0)


class MathVistaMCRewriteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = self.root / "fig.png"
        img = Image.new("RGB", (40, 30), (120, 80, 60))
        img.putpixel((0, 0), (200, 10, 10))
        img.save(self.image)

    def test_audit_rewrite_modes_on_mathvista_mc(self):
        sample = MultimodalSample(
            "32",
            "mathvista_mc",
            "Find angle x.",
            (str(self.image),),
            ("30", "60", "90"),
            {"question_type": "multi_choice"},
        )
        for mode in REWRITE_MODES:
            out = self.root / f"run_{mode}"
            DirectRunner(
                _FakeBackend(),
                _FakeEmbedder(),
                [sample],
                out,
                "input_sha",
                "model_rev",
                "embed_rev",
                rewrite_mode=mode,
            ).run()
            report = audit_rewrite_stream(out, count=1, expected_mode=mode)
            self.assertEqual(report["rewrite_mode"], mode)
            self.assertEqual(report["rewrite_summary"]["rewrites"], 4)
            self.assertEqual(report["rewrite_summary"]["fallback_count"], 0)
            self.assertFalse(report["rewrite_summary"]["recombined_joint_validation_performed"])
            if mode == "text":
                self.assertEqual(report["rewrite_summary"]["changed_text_count"], 4)
                self.assertEqual(report["rewrite_summary"]["changed_image_count"], 0)
            elif mode == "image":
                self.assertEqual(report["rewrite_summary"]["changed_text_count"], 0)
                self.assertEqual(report["rewrite_summary"]["changed_image_count"], 4)
            else:
                self.assertEqual(report["rewrite_summary"]["changed_text_count"], 4)
                self.assertEqual(report["rewrite_summary"]["changed_image_count"], 4)

    def test_audit_rejects_mismatched_student_question_variant(self):
        sample = MultimodalSample(
            "32",
            "mathvista_mc",
            "Find angle x.",
            (str(self.image),),
            ("30", "60"),
            {"question_type": "multi_choice"},
        )
        out = self.root / "bad_variant"
        DirectRunner(
            _FakeBackend(),
            _FakeEmbedder(),
            [sample],
            out,
            "input_sha",
            "model_rev",
            "embed_rev",
            rewrite_mode="text",
        ).run()
        pred_path = out / "predictions.jsonl"
        row = json.loads(pred_path.read_text(encoding="utf-8"))
        for call in row["arms"]["tf_ttcl_mm_direct"]["calls"]:
            if call.get("role") == "student_1":
                call["question_variant"] = "tampered question"
        pred_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "question_variant mismatch"):
            audit_rewrite_stream(out, count=1, expected_mode="text")

    def test_scorer_gate_blocks_incomplete_before_labels(self):
        root = self.root / "rw"
        base = self.root / "base"
        root.mkdir()
        base.mkdir()
        (root / "exit-code").write_text("1")
        (base / "exit-code").write_text("0")
        with patch("scripts.score_mathvista_mc_rewrite50.audit_closed", side_effect=AssertionError("called")):
            with self.assertRaisesRegex(ValueError, "not successfully"):
                evaluate(root, base, self.root, self.root / "missing.parquet", self.root / "missing.py", count=2)

    def test_scorer_paired_comparison_with_baseline(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        data = self.root / "input"
        data.mkdir()
        inputs = [
            {"id": "1", "image": "a.png", "question": "Q1?", "choices": ["10", "20"]},
            {"id": "2", "image": "b.png", "question": "Q2?", "choices": ["30", "40"]},
        ]
        raw = "".join(json.dumps(x) + "\n" for x in inputs).encode()
        (data / "inference.jsonl").write_bytes(raw)
        in_sha = hashlib.sha256(raw).hexdigest()

        source = self.root / "testmini.parquet"
        pq.write_table(
            pa.Table.from_pylist([{"pid": "1", "answer": "20"}, {"pid": "2", "answer": "40"}, {"pid": "99", "answer": "0"}]),
            source,
        )
        src_sha = sha(source)
        data_manifest = {
            "count": 2,
            "labels_read": False,
            "inference_sha256": in_sha,
            "source_sha256": src_sha,
            "ordered_ids": ["1", "2"],
            "image_sha256": ["h1", "h2"],
        }
        (data / "manifest.json").write_text(json.dumps(data_manifest))

        shared_manifest = {
            "dataset": "mathvista_mc",
            "input_sha256": in_sha,
            "ordered_ids": ["1", "2"],
            "image_hashes": [["h1"], ["h2"]],
            "model": "Qwen/Qwen2.5-VL-7B-Instruct",
            "model_revision": "rev",
            "embedding_revision": "erev",
            "prompt_sha256": "psha",
            "context_limit": 32768,
            "seed": 0,
            "candidate_max_tokens": 1024,
            "require_complete_candidates": True,
            "tutor_max_tokens": 384,
            "rule_max_tokens": 100,
            "rule_top_k_each": 30,
            "teacher_temperature": 0.0,
            "student_temperature": 0.7,
            "student_top_p": 0.9,
            "embedding_device": "cuda",
            "embedding_dtype": "torch.bfloat16",
            "labels_read": False,
        }

        def make_stream(path: Path, mode: str, full_answers: list[str], code_sha: str):
            run = path / "run"
            run.mkdir(parents=True)
            (path / "exit-code").write_text("0")
            (run / "manifest.json").write_text(json.dumps({**shared_manifest, "rewrite_mode": mode, "code_sha256": code_sha}))
            rows = []
            for inp, ans in zip(inputs, full_answers):
                arms = {a: {"final_answer": "\\boxed{A}"} for a in ARMS}
                arms["tf_ttcl_mm_direct"]["final_answer"] = ans
                rows.append({"sample_id": inp["id"], "choices": inp["choices"], "arms": arms, "written_rules": []})
            (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (run / "raw_calls.jsonl").write_text("")

        base_dir = self.root / "baseline"
        make_stream(base_dir, "baseline", ["\\boxed{B}", "\\boxed{A}"], "base_code")
        rw_root = self.root / "rewrites"
        rw_root.mkdir()
        (rw_root / "exit-code").write_text("0")
        make_stream(rw_root / "mathvista_mc_text", "text", ["\\boxed{B}", "\\boxed{\\text{B}}"], "rw_code")
        make_stream(rw_root / "mathvista_mc_image", "image", ["\\boxed{A}", "\\boxed{A}"], "rw_code")
        make_stream(rw_root / "mathvista_mc_both", "both", ["\\boxed{B}", "\\boxed{B}"], "rw_code")

        fake_rw_audit = {
            "labels_read": False,
            "stream_usage": {"actual_calls": 1, "failed_calls": 0, "input_tokens": 10, "output_tokens": 5, "call_latency_seconds": 0.1, "written_rules": {}},
            "rewrite_summary": {"rewrites": 8, "fallback_count": 0},
        }
        with (
            patch("scripts.score_mathvista_mc_rewrite50.audit_closed", return_value={"labels_read": False}),
            patch("scripts.score_mathvista_mc_rewrite50.audit_rewrite_stream", return_value=fake_rw_audit),
            patch("scripts.score_mathvista_mc_rewrite50.SOURCE_SHA", src_sha),
            patch(
                "scripts.score_mathvista_mc_rewrite50.load_official_integer_functions",
                return_value=(lambda letter, choices, *args: choices[ord(letter) - 65], lambda x, y: x == y),
            ),
        ):
            res = evaluate(rw_root, base_dir, data, source, self.root / "calc.py", count=2)

        self.assertEqual(res["mean_accuracy"]["baseline"]["tf_ttcl_mm_direct"], 0.5)
        self.assertEqual(res["mean_accuracy"]["text"]["tf_ttcl_mm_direct"], 1.0)
        self.assertEqual(res["mean_accuracy"]["image"]["tf_ttcl_mm_direct"], 0.0)
        self.assertEqual(res["mean_accuracy"]["both"]["tf_ttcl_mm_direct"], 1.0)
        self.assertEqual(res["paired_vs_baseline"]["text"]["tf_ttcl_mm_direct"]["improved_vs_baseline"], 1)
        self.assertEqual(res["paired_vs_baseline"]["image"]["tf_ttcl_mm_direct"]["worse_vs_baseline"], 1)

        # Verify partial-mode scoring skips failed stream explicitly and never scores it.
        (rw_root / "exit-code").write_text("1")
        (rw_root / "mathvista_mc_text/exit-code").write_text("1")
        (rw_root / "mathvista_mc_text/run/manifest.json").write_text(
            json.dumps({**shared_manifest, "rewrite_mode": "text", "status": "failed: ValueError: length", "processed": 1})
        )
        with self.assertRaisesRegex(ValueError, "allow_partial_modes"):
            evaluate(rw_root, base_dir, data, source, self.root / "calc.py", count=2, modes=("image", "both"))
        with (
            patch("scripts.score_mathvista_mc_rewrite50.audit_closed", return_value={"labels_read": False}),
            patch("scripts.score_mathvista_mc_rewrite50.audit_rewrite_stream", return_value=fake_rw_audit),
            patch("scripts.score_mathvista_mc_rewrite50.SOURCE_SHA", src_sha),
            patch(
                "scripts.score_mathvista_mc_rewrite50.load_official_integer_functions",
                return_value=(lambda letter, choices, *args: choices[ord(letter) - 65], lambda x, y: x == y),
            ),
        ):
            partial = evaluate(
                rw_root,
                base_dir,
                data,
                source,
                self.root / "calc.py",
                count=2,
                modes=("image", "both"),
                allow_partial_modes=True,
            )
        self.assertEqual(partial["evaluated_rewrite_modes"], ["image", "both"])
        self.assertEqual(partial["skipped_modes"]["text"]["exit_code"], "1")
        self.assertFalse(partial["skipped_modes"]["text"]["scored"])
        self.assertNotIn("text", partial["mean_accuracy"])

        # Verify explicit seed mismatch flag gates and records per-mode seeds.
        (rw_root / "mathvista_mc_text/exit-code").write_text("0")
        (rw_root / "mathvista_mc_text/run/manifest.json").write_text(
            json.dumps({**shared_manifest, "rewrite_mode": "text", "seed": 1, "code_sha256": "rw_code"})
        )
        with (
            patch("scripts.score_mathvista_mc_rewrite50.audit_closed", return_value={"labels_read": False}),
            patch("scripts.score_mathvista_mc_rewrite50.audit_rewrite_stream", return_value=fake_rw_audit),
            self.assertRaisesRegex(ValueError, "Config mismatch on seed"),
        ):
            evaluate(
                rw_root,
                base_dir,
                data,
                source,
                self.root / "calc.py",
                count=2,
                modes=("text",),
                allow_partial_modes=True,
            )
        with (
            patch("scripts.score_mathvista_mc_rewrite50.audit_closed", return_value={"labels_read": False}),
            patch("scripts.score_mathvista_mc_rewrite50.audit_rewrite_stream", return_value=fake_rw_audit),
            patch("scripts.score_mathvista_mc_rewrite50.SOURCE_SHA", src_sha),
            patch(
                "scripts.score_mathvista_mc_rewrite50.load_official_integer_functions",
                return_value=(lambda letter, choices, *args: choices[ord(letter) - 65], lambda x, y: x == y),
            ),
        ):
            seeded = evaluate(
                rw_root,
                base_dir,
                data,
                source,
                self.root / "calc.py",
                count=2,
                modes=("text",),
                allow_partial_modes=True,
                allow_seed_mismatch=True,
            )
        self.assertEqual(seeded["seeds"], {"baseline": 0, "text": 1})


if __name__ == "__main__":
    unittest.main()
