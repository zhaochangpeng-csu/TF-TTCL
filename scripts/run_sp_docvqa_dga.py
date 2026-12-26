#!/usr/bin/env python3
"""Run 3-arm Disagreement-Grounded Audit (A: SC@10, B: MemFree Audit, C: MM-TTCL-DGA) on SP-DocVQA.

STRICTLY LABEL-FREE (`labels_read=False`): this script NEVER accepts or opens any gold answer file.
Supports deterministic per-episode checkpointing and safe resume (truncating memory to `j < start`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.dga_runner import DGA_VERSION, ThreeArmDGARunner
from core.multimodal.rule_memory import Qwen3VLRuleEmbedder
from core.multimodal.schema import MultimodalSample


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sample_hcu_mem_info(hcu_index: int | None) -> dict[str, Any] | None:
    if hcu_index is None:
        return None
    info: dict[str, Any] = {"hcu": hcu_index}
    try:
        out = subprocess.check_output(["hy-smi", "--showmemuse"], text=True, timeout=5)
        for line in out.splitlines():
            if f"HCU[{hcu_index}]" in line:
                info["mem_pct"] = int(line.split(":")[-1].strip())
    except Exception:
        pass
    try:
        out2 = subprocess.check_output(["hy-smi", "--showmeminfo", "vram"], text=True, timeout=5)
        for line in out2.splitlines():
            if f"HCU[{hcu_index}]" in line and "total used memory" in line.lower():
                info["vram_used_mib"] = int(line.split(":")[-1].strip())
            elif f"HCU[{hcu_index}]" in line and "total memory" in line.lower():
                info["vram_total_mib"] = int(line.split(":")[-1].strip())
    except Exception:
        pass
    return info if len(info) > 1 else None


def main() -> None:
    p = argparse.ArgumentParser(description="Run label-free 3-arm DGA stream on SP-DocVQA.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--inference-file", type=str, required=True, help="e.g. smoke20_inference.jsonl or dev100_inference.jsonl")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--vlm-name", required=True)
    p.add_argument("--rule-model", type=Path, required=True)
    p.add_argument("--official-code", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--min-cosine", type=float, default=0.25)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--hcu-index", type=int, default=None, help="VLM server HCU index for VRAM tracking")
    p.add_argument("--emb-hcu-index", type=int, default=None, help="Embedder HCU index for VRAM tracking")
    a = p.parse_args()

    inf_path = a.data_dir / a.inference_file
    if not inf_path.is_file():
        raise FileNotFoundError(inf_path)

    rows = [json.loads(l) for l in inf_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        for bad_k in ("answer", "answers", "gold", "gold_answer", "target", "label"):
            if bad_k in r:
                raise ValueError(f"Label field '{bad_k}' forbidden in inference file {inf_path}")

    backend = OpenAIVLMClient(a.url, a.vlm_name)
    served = [m.id for m in backend.client.models.list().data]
    if a.vlm_name not in served:
        raise ValueError(f"Expected VLM '{a.vlm_name}' not served; available: {served}")

    import torch
    sys.path.insert(0, str(a.official_code))
    from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
    embedder = Qwen3VLRuleEmbedder(
        Qwen3VLEmbedder(model_name_or_path=str(a.rule_model), torch_dtype=torch.bfloat16)
    )

    runner = ThreeArmDGARunner(
        backend,
        embedder,
        seed=a.seed,
        candidate_max_tokens=a.max_tokens,
        min_cosine=a.min_cosine,
        top_k_retrieve=a.top_k,
        max_verified_rules=1,
    )

    a.output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = a.output_dir / "predictions.jsonl"
    mem_path = a.output_dir / "memory.jsonl"
    manifest_path = a.output_dir / "manifest.json"

    done_rows = [json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()] if pred_path.exists() else []
    start = len(done_rows)
    memory: list[dict[str, Any]] = []
    if mem_path.exists():
        memory = [json.loads(l) for l in mem_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        memory = [m for m in memory if int(m["sample_index"]) < start]

    t0 = time.time()
    vlm_peak_pct: int | None = None
    vlm_peak_mib: int | None = None
    emb_peak_pct: int | None = None
    emb_peak_mib: int | None = None

    def _update_peaks() -> None:
        nonlocal vlm_peak_pct, vlm_peak_mib, emb_peak_pct, emb_peak_mib
        vinfo = sample_hcu_mem_info(a.hcu_index)
        if vinfo:
            if "mem_pct" in vinfo and (vlm_peak_pct is None or vinfo["mem_pct"] > vlm_peak_pct):
                vlm_peak_pct = vinfo["mem_pct"]
            if "vram_used_mib" in vinfo and (vlm_peak_mib is None or vinfo["vram_used_mib"] > vlm_peak_mib):
                vlm_peak_mib = vinfo["vram_used_mib"]
        einfo = sample_hcu_mem_info(a.emb_hcu_index)
        if einfo:
            if "mem_pct" in einfo and (emb_peak_pct is None or einfo["mem_pct"] > emb_peak_pct):
                emb_peak_pct = einfo["mem_pct"]
            if "vram_used_mib" in einfo and (emb_peak_mib is None or einfo["vram_used_mib"] > emb_peak_mib):
                emb_peak_mib = einfo["vram_used_mib"]

    _update_peaks()

    for idx in range(start, len(rows)):
        r = rows[idx]
        img_full = str(a.data_dir / r["image_paths"][0])
        sample = MultimodalSample(
            sample_id=str(r["sample_id"]),
            dataset="sp_docvqa",
            question=str(r["question"]),
            choices=(),
            image_paths=(img_full,),
            metadata={"doc_id": r["doc_id"], "block": r["block"]},
        )
        rec, new_rule = runner.run_episode(
            sample=sample,
            sample_index=idx,
            doc_id=str(r["doc_id"]),
            block=str(r["block"]),
            memory=memory,
        )
        with pred_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fp.flush()
        if new_rule is not None:
            with mem_path.open("a", encoding="utf-8") as fm:
                fm.write(json.dumps(new_rule, ensure_ascii=False) + "\n")
                fm.flush()
            memory.append(new_rule)

        _update_peaks()

        if (idx + 1) % 5 == 0 or (idx + 1) == len(rows):
            elapsed = time.time() - t0
            c_info = rec["arms"]["C_mm_ttcl_dga"]
            print(
                f"[{idx+1:3d}/{len(rows)}] id={sample.sample_id} blk={r['block']} "
                f"r1_sup={rec['r1_support']}/5 inj={c_info['injected']} fbB={c_info['fallback_to_B']} "
                f"mem={len(memory)} elapsed={elapsed:.1f}s vlm_hcu={vlm_peak_pct}% emb_hcu={emb_peak_pct}%",
                flush=True,
            )

    wall_sec = round(time.time() - t0, 2)
    manifest = {
        "version": DGA_VERSION,
        "labels_read": False,
        "inference_file": str(inf_path),
        "inference_sha256": sha256_file(inf_path),
        "vlm_name": a.vlm_name,
        "rule_model": str(a.rule_model),
        "seed": a.seed,
        "max_tokens": a.max_tokens,
        "min_cosine": a.min_cosine,
        "top_k": a.top_k,
        "completed": len(rows),
        "memory_size_final": len(memory),
        "wall_seconds": wall_sec,
        "peak_vlm_hcu_mem_pct": vlm_peak_pct,
        "peak_vlm_vram_gib": round(vlm_peak_mib / 1024.0, 2) if vlm_peak_mib is not None else None,
        "peak_emb_hcu_mem_pct": emb_peak_pct,
        "peak_emb_vram_gib": round(emb_peak_mib / 1024.0, 2) if emb_peak_mib is not None else None,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("DONE:", json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
