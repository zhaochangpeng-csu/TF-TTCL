#!/usr/bin/env python3
"""Run one independent, label-free online competitive baseline stream."""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.competitor_runners import COMPETITOR_METHODS, SCAFFOLD_MODES, CompetitorRunner
from core.multimodal.context_budget import QwenContextBudget
from core.multimodal.rule_memory import Qwen3VLRuleEmbedder
from core.multimodal.tf_ttcl_text_embedding import Qwen3TextEmbedder
from scripts.run_mm_direct import load_samples


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=list(COMPETITOR_METHODS), required=True)
    for field in ("inference", "images", "output", "embedding", "rule-model", "official-code", "vlm-model"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument(
        "--dataset",
        choices=["scienceqa_img", "textvqa", "docvqa", "mathvista_mc", "geometry3k_mc", "chartqa", "screenspot_mc", "visconv_mc"],
        required=True,
    )
    p.add_argument("--count", type=int, choices=[2, 20, 50, 100, 200, 300, 400], required=True)
    p.add_argument("--embedding-device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--vlm-name", required=True)
    p.add_argument("--vlm-revision", default="auto")
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--scaffold", choices=list(SCAFFOLD_MODES), default="sc5")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    samples = load_samples(a.inference, a.images, a.dataset, a.count)
    source_hash = sha(a.inference)
    backend = OpenAIVLMClient(a.url, a.vlm_name)
    if a.vlm_name not in [x.id for x in backend.client.models.list().data]:
        raise ValueError("Expected frozen VLM is not served: " + a.vlm_name)
    vlm_rev = a.vlm_revision
    if vlm_rev == "auto":
        manifest_sha = a.vlm_model / "model-sha256.txt"
        vlm_rev = sha(manifest_sha if manifest_sha.is_file() else (a.vlm_model / "config.json"))

    import torch

    sys.path.insert(0, str(a.official_code))
    from src.models.qwen3_vl_embedding import Qwen3VLEmbedder

    original = Qwen3VLEmbedder(model_name_or_path=str(a.rule_model), torch_dtype=torch.bfloat16)
    rule_embedder = Qwen3VLRuleEmbedder(original)
    rule_embedder.revision = sha(a.rule_model / "model.safetensors")
    candidate = Qwen3TextEmbedder(str(a.embedding), device=a.embedding_device)
    candidate_rev = sha(a.embedding / "model.safetensors")
    budget = QwenContextBudget(str(a.vlm_model), int(os.environ.get("MM_TTCL_CONTEXT_LIMIT", "32768")), margin=512)

    CompetitorRunner(
        a.method,
        backend,
        candidate,
        rule_embedder,
        samples,
        a.output,
        source_hash,
        vlm_rev,
        candidate_rev,
        budget,
        top_k=a.top_k,
        seed=a.seed,
        scaffold=a.scaffold,
    ).run()


if __name__ == "__main__":
    main()
