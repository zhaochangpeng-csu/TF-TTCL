import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from core.multimodal.rule_memory import FrozenThreshold, freeze_development_threshold
from core.multimodal.rule_runner import RuleMemoryRunner
from core.multimodal.schema import GenerationResponse, MultimodalSample
from core.multimodal.tf_ttcl_direct_runner import ARMS
from scripts.audit_rule_memory import audit as audit_rules
from scripts.prepare_mathvista_freeform_smoke import sha
from scripts.prepare_rule_mathvista_mc_splits import prepare_splits
from scripts.score_rule_mathvista_mc50 import NAMES, evaluate


def _png_bytes(color):
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeRuleEmbedder:
    revision = "rule-emb-rev"
    code_revision = "rule-code-rev"
    dtype = "torch.bfloat16"
    instruction = "Find reusable rules."

    def query(self, question, mode, image_path):
        return (1.0, 0.0) if mode == "text" else (0.0, 1.0)

    def rule(self, text):
        return (1.0, 0.0)


class _FakeTextEmbedder:
    device = "cuda"
    thread_count = 4
    dtype = "torch.bfloat16"

    def encode(self, text, *, query=False):
        return (1.0, 0.0)


class _FakeBackend:
    model_name = "fake-vlm"

    def generate(self, system, user, images, sampling):
        if system.startswith("Rewrite only"):
            content = json.dumps({"questions": ["Q a", "Q b", "Q c", "Q d"]})
        elif system.startswith("Summarize one general"):
            content = json.dumps({"condition": "Geometry angle tasks", "rule": "Use triangle angle sum carefully."})
        elif system.startswith("Decide if the stored material"):
            content = json.dumps({"contains_question": False, "reason": "general rule"})
        elif system.startswith("Determine whether the historical rule"):
            content = json.dumps({"applicable": True, "reason": "relevant geometry rule"})
        else:
            content = "Reasoning: Checked visual geometry carefully.\nFinal answer: \\boxed{B}"
        return GenerationResponse(
            content,
            prompt_tokens=10,
            completion_tokens=4,
            logprobs=[-0.1, -0.1, -0.2, -0.1],
            finish_reason="stop",
            latency_seconds=0.05,
        )


class MathVistaMCRuleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_prepare_splits_disjoint_and_label_free(self):
        rows = []
        for i in range(6):
            rows.append(
                {
                    "pid": str(i + 1),
                    "question": f"Find value {i + 1}.",
                    "decoded_image": {"bytes": _png_bytes((i * 30, 50, 100))},
                    "choices": ["10", "20", "30"],
                    "question_type": "multi_choice",
                    "answer_type": "text",
                    "unit": None,
                    "precision": None,
                    "answer": "20",
                }
            )
        src = self.root / "testmini.parquet"
        pq.write_table(pa.Table.from_pylist(rows), src)
        src_sha = sha(src)

        excl = self.root / "prior"
        excl.mkdir()
        prior_img_sha = hashlib.sha256(rows[0]["decoded_image"]["bytes"]).hexdigest()
        prior_raw = (json.dumps({"id": "1", "image": f"{prior_img_sha}.png", "question": "Q", "choices": ["a", "b"]}) + "\n").encode()
        (excl / "inference.jsonl").write_bytes(prior_raw)
        (excl / "manifest.json").write_text(
            json.dumps(
                {
                    "labels_read": False,
                    "source_sha256": src_sha,
                    "inference_sha256": hashlib.sha256(prior_raw).hexdigest(),
                    "ordered_ids": ["1"],
                    "image_sha256": [prior_img_sha],
                }
            )
        )

        out = self.root / "splits"
        m = prepare_splits(src, [excl], out, per_split=2, expected_sha=src_sha)
        self.assertFalse(m["labels_read"])
        self.assertFalse(m["answer_values_extracted"])
        cal_ids = m["splits"]["calibration"]["ids"]
        ev_ids = m["splits"]["evaluation"]["ids"]
        self.assertEqual(cal_ids, ["2", "3"])
        self.assertEqual(ev_ids, ["4", "5"])
        self.assertFalse(set(cal_ids) & set(ev_ids))
        for split in ("calibration", "evaluation"):
            for line in (out / split / "inference.jsonl").read_text().splitlines():
                self.assertNotIn("answer", json.loads(line))

    def test_rule_memory_runner_and_audit_on_mathvista_mc(self):
        img1 = self.root / "img1.png"
        img2 = self.root / "img2.png"
        img1.write_bytes(_png_bytes((10, 20, 30)))
        img2.write_bytes(_png_bytes((40, 50, 60)))
        samples = [
            MultimodalSample("10", "mathvista_mc", "Find angle A.", (str(img1),), ("30", "60"), {"question_type": "multi_choice"}),
            MultimodalSample("11", "mathvista_mc", "Find angle B.", (str(img2),), ("45", "90"), {"question_type": "multi_choice"}),
        ]
        for store in ("text", "evidence"):
            for query in ("text", "image_text"):
                out = self.root / f"run_{store}_{query}"
                th = FrozenThreshold(-1.0, query, ("mathvista_mc:10", "mathvista_mc:11"), "0" * 64)
                runner = RuleMemoryRunner(
                    _FakeBackend(),
                    _FakeTextEmbedder(),
                    samples,
                    out,
                    "in_sha",
                    "model_rev",
                    "emb_rev",
                    rule_embedder=_FakeRuleEmbedder(),
                    rule_store=store,
                    query_mode=query,
                    phase="smoke",
                    threshold=th,
                    threshold_sha256="",
                    context_fits=lambda *args: True,
                )
                runner.run()
                rep = audit_rules(out, 2)
                self.assertEqual(rep["samples"], 2)
                self.assertEqual(rep["rule_count"], 2)
                self.assertEqual(rep["injected"], 1)

    def test_scorer_gate_blocks_incomplete_before_labels(self):
        rw = self.root / "eval"
        rw.mkdir()
        (rw / "exit-code").write_text("1")
        with patch("scripts.score_rule_mathvista_mc50.audit_closed", side_effect=AssertionError("called")):
            with self.assertRaisesRegex(ValueError, "Not all seven"):
                evaluate(rw, self.root, self.root / "missing.parquet", self.root / "missing.py", count=2)

    def test_scorer_evaluates_all_seven_streams_after_gates(self):
        splits = self.root / "splits"
        (splits / "evaluation").mkdir(parents=True)
        inputs = [
            {"id": "10", "image": "a.png", "question": "Q1?", "choices": ["10", "20"]},
            {"id": "11", "image": "b.png", "question": "Q2?", "choices": ["30", "40"]},
        ]
        ev_raw = "".join(json.dumps(x) + "\n" for x in inputs).encode()
        (splits / "evaluation/inference.jsonl").write_bytes(ev_raw)
        ev_sha = hashlib.sha256(ev_raw).hexdigest()

        source = self.root / "testmini.parquet"
        pq.write_table(pa.Table.from_pylist([{"pid": "10", "answer": "20"}, {"pid": "11", "answer": "40"}]), source)
        src_sha = sha(source)
        (splits / "manifest.json").write_text(
            json.dumps(
                {
                    "labels_read": False,
                    "answer_values_extracted": False,
                    "source_sha256": src_sha,
                    "splits": {
                        "calibration": {"count": 2, "ids": ["1", "2"], "image_sha256": ["d1", "d2"], "inference_sha256": "x"},
                        "evaluation": {"count": 2, "ids": ["10", "11"], "image_sha256": ["e1", "e2"], "inference_sha256": ev_sha},
                    },
                }
            )
        )

        ev_root = self.root / "results"
        (ev_root / "thresholds").mkdir(parents=True)
        (ev_root / "exit-code").write_text("0")

        shared = {
            "dataset": "mathvista_mc",
            "input_sha256": ev_sha,
            "ordered_ids": ["10", "11"],
            "image_hashes": [["e1"], ["e2"]],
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
            "rewrite_mode": "baseline",
            "open_partition": "top_half",
            "embedding_device": "cuda",
            "embedding_dtype": "torch.bfloat16",
            "labels_read": False,
        }

        for name in NAMES:
            sdir = ev_root / name
            run = sdir / "run"
            run.mkdir(parents=True)
            (sdir / "exit-code").write_text("0")
            m = dict(shared)
            if name != "mathvista_mc_baseline":
                if name.startswith("mathvista_mc_ablate_"):
                    store, query = "text", "image_text"
                    tname = "mathvista_mc_text_image_text"
                else:
                    parts = name.removeprefix("mathvista_mc_").split("_", 1)
                    store, query = parts[0], parts[1]
                    tname = name
                ident = {"store": store, "query": query}
                tf = ev_root / "thresholds" / f"{tname}.json"
                if not tf.exists():
                    th = freeze_development_threshold(
                        query_mode=query,
                        development_ids=("mathvista_mc:1", "mathvista_mc:2"),
                        evaluation_ids=("mathvista_mc:10", "mathvista_mc:11"),
                        calibration_records=[
                            {"sample_id": "mathvista_mc:1", "query_mode": query, "rule_id": "r1", "similarity": 0.2, "vlm_applicable": False},
                            {"sample_id": "mathvista_mc:2", "query_mode": query, "rule_id": "r2", "similarity": 0.8, "vlm_applicable": True},
                        ],
                        identity=ident,
                        output=tf,
                    )
                else:
                    from core.multimodal.rule_memory import load_frozen_threshold
                    th = load_frozen_threshold(tf)
                m.update(
                    {
                        "code_sha256": "rule_code",
                        "rule_phase": "evaluation",
                        "rule_store": store,
                        "rule_query_mode": query,
                        "rule_threshold": th.value,
                        "rule_threshold_sha256": sha(tf),
                        "rule_threshold_identity": ident,
                        "rule_use_threshold": name != "mathvista_mc_ablate_threshold",
                        "rule_use_verifier": name != "mathvista_mc_ablate_verifier",
                        "rule_embedding_revision": "rrev",
                        "rule_embedding_code_revision": "rcrev",
                        "rule_embedding_dtype": "bfloat16",
                        "rule_query_instruction": "inst",
                        "context_budget_margin": 512,
                    }
                )
            else:
                m["code_sha256"] = "base_code"
            (run / "manifest.json").write_text(json.dumps(m))
            rows = []
            for inp in inputs:
                ans = "\\boxed{B}" if name == "mathvista_mc_evidence_image_text" else "\\boxed{A}"
                arms = {a: {"final_answer": ans, "calls": []} for a in ARMS}
                rows.append({"sample_id": inp["id"], "choices": inp["choices"], "arms": arms, "written_rules": []})
            (run / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (run / "raw_calls.jsonl").write_text("")

        class _FakeChoice:
            reason = "all_same_positive_rule"

        with (
            patch("scripts.score_rule_mathvista_mc50.audit_closed", return_value={"labels_read": False}),
            patch("scripts.score_rule_mathvista_mc50.audit_rules", return_value={"labels_read": False}),
            patch("scripts.score_rule_mathvista_mc50.validate_selection", return_value=_FakeChoice()),
            patch("scripts.score_rule_mathvista_mc50.SOURCE_SHA", src_sha),
            patch(
                "scripts.score_rule_mathvista_mc50.load_official_integer_functions",
                return_value=(lambda letter, choices, *args: choices[ord(letter) - 65], lambda x, y: x == y),
            ),
        ):
            res = evaluate(ev_root, splits, source, self.root / "calc.py", count=2)

        self.assertEqual(res["mean_score"]["mathvista_mc_evidence_image_text"]["tf_ttcl_mm_direct"], 1.0)
        self.assertEqual(res["mean_score"]["mathvista_mc_baseline"]["tf_ttcl_mm_direct"], 0.0)
        self.assertEqual(res["paired_full_vs_direct_baseline"]["mathvista_mc_evidence_image_text"]["improved"], 2)


if __name__ == "__main__":
    unittest.main()
