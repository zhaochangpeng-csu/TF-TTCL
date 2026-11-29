#!/usr/bin/env python3
"""Answer-blind DocVQA-2026 single-page smoke runner; no scoring or labels.

Select 20 questions by sorted category and question ID in round-robin order.
Each worker processes its deterministic slice; output is exclusive-create JSONL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.schema import SamplingConfig

FIELDS = {"id", "dataset", "question", "image_paths", "choices", "doc_id", "doc_category", "page_count"}
SYSTEM = ("Answer questions using the provided document image. "
          "If the answer cannot be determined from the image, answer Unknown. "
          "Format dates as YYYY-MM-DD, use a period for decimal numbers and no thousands separators. "
          "Abbreviate units and separate them from numbers with a space; put % directly after the number. "
          "List multiple answers in their document order separated by comma and space. "
          "Give your final response on a line starting exactly with FINAL ANSWER: followed by the answer.")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_and_select(source: Path, count: int = 20):
    raw = source.read_bytes()
    buckets = {}
    seen = set()
    for lineno, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            raise ValueError(f"blank line {lineno}")
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != FIELDS:
            raise ValueError(f"unexpected fields at line {lineno}; refuse possible labels")
        if row['dataset'] != 'docvqa2026' or not isinstance(row['id'], str) or not row['id'] or row['id'] in seen:
            raise ValueError(f"invalid or duplicate ID at line {lineno}")
        seen.add(row['id'])
        if (not isinstance(row['question'], str) or not row['question'].strip()
                or not isinstance(row['doc_id'], str) or not row['doc_id']
                or not isinstance(row['doc_category'], str) or not row['doc_category']
                or row['choices'] != [] or not isinstance(row['image_paths'], list)
                or type(row['page_count']) is not int or row['page_count'] != len(row['image_paths'])
                or row['page_count'] < 1):
            raise ValueError(f"invalid input at line {lineno}")
        if row['page_count'] == 1:
            buckets.setdefault(row['doc_category'], []).append((row, digest(line)))
    for category in buckets:
        buckets[category].sort(key=lambda pair: pair[0]['id'])
    if count <= 0 or sum(map(len, buckets.values())) < count:
        raise ValueError(f"insufficient single-page questions: requested {count}, available {sum(map(len, buckets.values()))}")
    selected = []
    while len(selected) < count:
        for category in sorted(buckets):
            if buckets[category] and len(selected) < count:
                selected.append(buckets[category].pop(0))
    return digest(raw), selected


def safe_images(source: Path, row: dict):
    root = (source.parent / 'images').resolve()
    paths, hashes = [], []
    for value in row['image_paths']:
        if not isinstance(value, str) or not value:
            raise ValueError('invalid image path')
        path = (source.parent / value).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('image path missing or outside public/images')
        image_hash = digest(path.read_bytes())
        if path.name != image_hash + '.png':
            raise ValueError('image filename/hash mismatch')
        paths.append(str(path))
        hashes.append(image_hash)
    return paths, hashes


def make_manifest(source: Path, count: int = 20):
    input_hash, rows = read_and_select(source, count)
    selected = []
    for index, (row, row_hash) in enumerate(rows):
        _, hashes = safe_images(source, row)
        selected.append({'index': index, 'id': row['id'], 'doc_id': row['doc_id'],
                         'doc_category': row['doc_category'], 'input_row_sha256': row_hash,
                         'image_paths': row['image_paths'], 'image_hashes': hashes})
    return {'input_sha256': input_hash, 'selection': 'sorted category round robin, sorted ID within category, single-page only',
            'selected': selected}


def run(source, output, backend, worker=0, workers=1, count=20, max_tokens=512, manifest=None):
    if not 0 <= worker < workers or max_tokens <= 0:
        raise ValueError('invalid worker or token limit')
    input_hash, rows = read_and_select(source, count)
    manifest_hash = None
    if manifest is not None:
        raw_manifest = manifest.read_bytes()
        if json.loads(raw_manifest) != make_manifest(source, count):
            raise ValueError('preflight manifest mismatch')
        manifest_hash = digest(raw_manifest)
    sampling = SamplingConfig(temperature=0.0, max_tokens=max_tokens, seed=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    errors = 0
    with output.open('x', encoding='utf-8') as out:
        for index, (row, row_hash) in enumerate(rows):
            if index % workers != worker:
                continue
            user = 'Question: ' + row['question']
            record = {'sample_index': index, 'sample_id': row['id'], 'doc_id': row['doc_id'],
                      'doc_category': row['doc_category'], 'input_sha256': input_hash,
                      'input_row_sha256': row_hash, 'manifest_sha256': manifest_hash, 'image_paths': row['image_paths'],
                      'image_hashes': [], 'system_prompt': SYSTEM, 'user_prompt': user,
                      'sampling': asdict(sampling), 'model': backend.model_name,
                      'labels_read': False, 'response': None, 'status': 'error'}
            started = time.monotonic()
            try:
                paths, record['image_hashes'] = safe_images(source, row)
                if manifest is not None and record['image_hashes'] != json.loads(raw_manifest)['selected'][index]['image_hashes']:
                    raise ValueError('image changed after manifest validation')
                response = backend.generate(SYSTEM, user, paths, sampling)
                record['response'] = asdict(response)
                if response.finish_reason == 'length':
                    raise ValueError('generation hit token limit')
                if not response.content.strip():
                    raise ValueError('empty model response')
                if 'FINAL ANSWER:' not in response.content:
                    raise ValueError('missing required FINAL ANSWER: marker')
                record['status'] = 'success'
            except Exception as exc:
                errors += 1
                record['error_type'] = type(exc).__name__
                record['error'] = str(exc)
            record['wall_seconds'] = time.monotonic() - started
            out.write(json.dumps(record, ensure_ascii=False) + '\n')
            out.flush()
            print(json.dumps({'sample_index': index, 'sample_id': row['id'], 'status': record['status']}), flush=True)
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inference', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--manifest-only', action='store_true', help='write preflight selection manifest without contacting a model')
    p.add_argument('--manifest', type=Path, help='preflight selection manifest to verify before inference')
    p.add_argument('--base-url', default=None)
    p.add_argument('--model', default='Qwen/Qwen2.5-VL-7B-Instruct')
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--max-tokens', type=int, default=512)
    args = p.parse_args()
    if args.manifest_only:
        manifest = make_manifest(args.inference)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as out:
            json.dump(manifest, out, ensure_ascii=False, sort_keys=True, indent=2)
            out.write('\n')
        return
    if not args.base_url or not args.manifest:
        p.error('--base-url and --manifest are required for inference')
    backend = OpenAIVLMClient(args.base_url, args.model)
    failures = run(args.inference, args.output, backend, args.worker, args.workers, max_tokens=args.max_tokens, manifest=args.manifest)
    if failures:
        raise SystemExit(f'{failures} requests failed; inspect output')


if __name__ == '__main__':
    main()
