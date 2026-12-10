#!/usr/bin/env python3
"""Run an ordered label-free direct-transfer stream."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.schema import MultimodalSample
from core.multimodal.tf_ttcl_direct_runner import DirectRunner
from core.multimodal.tf_ttcl_text_embedding import Qwen3TextEmbedder

FORBIDDEN = {'answer', 'answers', 'label', 'labels', 'output', 'gold', 'annotation',
             'solution', 'lecture', 'rationale', 'explanation', 'response'}

def reject_labels(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in FORBIDDEN:
                raise ValueError('Label-bearing input field: ' + key)
            reject_labels(item)
    elif isinstance(value, list):
        for item in value:
            reject_labels(item)

def load_samples(path, image_root, dataset, count):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        reject_labels(row)
    if len(rows) < count:
        raise ValueError('Not enough inference rows')
    root = image_root.resolve()
    samples = []
    for row in rows[:count]:
        image = (root / Path(row['image']).name).resolve()
        if image.parent != root or not image.is_file():
            raise ValueError('Missing or invalid image: ' + str(image))
        metadata = {'question_type': row.get('question_type', '')}
        samples.append(MultimodalSample(str(row['id']), dataset, row['question'],
                                         (str(image),), tuple(row.get('choices', [])), metadata))
    if len({s.sample_id for s in samples}) != count:
        raise ValueError('Duplicate sample ID')
    return samples

def main():
    from core.multimodal.client import OpenAIVLMClient
    p = argparse.ArgumentParser()
    p.add_argument('--inference', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--embedding', type=Path, required=True)
    p.add_argument('--dataset', choices=['scienceqa_img', 'textvqa', 'docvqa', 'mathvista_freeform', 'mathvista_mc'], required=True)
    p.add_argument('--count', type=int, choices=[20, 50, 100, 400], required=True)
    p.add_argument('--url', required=True)
    p.add_argument('--embedding-device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--rewrite-mode', choices=['baseline', 'text', 'image', 'both'], default='baseline')
    p.add_argument('--open-partition', choices=['top_half', 'cosine_0_5'], default='top_half')
    args = p.parse_args()
    samples = load_samples(args.inference, args.images, args.dataset, args.count)
    source_hash = hashlib.sha256(args.inference.read_bytes()).hexdigest()
    model = 'Qwen/Qwen2.5-VL-7B-Instruct'
    backend = OpenAIVLMClient(args.url, model)
    if model not in [x.id for x in backend.client.models.list().data]:
        raise ValueError('Expected frozen VLM is not served')
    embedding_sha = hashlib.sha256((args.embedding / 'model.safetensors').read_bytes()).hexdigest()
    embedder = Qwen3TextEmbedder(str(args.embedding), device=args.embedding_device)
    DirectRunner(backend, embedder, samples, args.output, source_hash,
                 'cc594898137f460bfe9f0759e9844b3ce807cfb5', embedding_sha,
                 rewrite_mode=args.rewrite_mode, open_partition=args.open_partition).run()

if __name__ == '__main__':
    main()
