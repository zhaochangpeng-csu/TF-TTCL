#!/usr/bin/env python3
"""Optional label-free JPEG/PNG comparison through local model processor.

This checks PIL RGB images passed directly to the pinned Hugging Face image
processor. It does not inspect the model server's independent decoder or
prove its output tensors have the same values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.image_ops import sha256_file


def _array(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def compare_pair(image_processor, jpeg, png):
    with Image.open(jpeg) as source, Image.open(png) as encoded:
        a, b = source.convert('RGB'), encoded.convert('RGB')
        if a.size != b.size or ImageChops.difference(a, b).getbbox() is not None:
            raise ValueError('JPEG/PNG decoded RGB pixels differ')
        left = image_processor(images=[a], return_tensors='pt')
        right = image_processor(images=[b], return_tensors='pt')
    summary = {}
    for key in ('pixel_values', 'image_grid_thw'):
        if key not in left or key not in right:
            raise ValueError('Processor does not expose ' + key)
        x, y = _array(left[key]), _array(right[key])
        if x.shape != y.shape or x.dtype != y.dtype or not np.array_equal(x, y):
            raise ValueError('Local processor tensor mismatch: ' + key)
        summary[key] = {'shape': list(x.shape), 'dtype': str(x.dtype),
                        'sha256': hashlib.sha256(x.tobytes()).hexdigest()}
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'audit-report', 'model-path', 'weight-manifest', 'report'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--audit-report-sha256', required=True)
    p.add_argument('--limit', type=int, default=20)
    a = p.parse_args()
    if a.report.exists(): raise FileExistsError(a.report)
    if sha256_file(a.audit_report) != a.audit_report_sha256:
        raise ValueError('Audit report hash mismatch')
    audited = json.loads(a.audit_report.read_text())
    count, shards = audited.get('count'), audited.get('shard_count')
    if (audited.get('status'), audited.get('labels_read'), audited.get('memory_enabled')) != ('passed', False, False):
        raise ValueError('Expected a completed label-free audit')
    if not isinstance(count, int) or not isinstance(shards, int) or not 0 < a.limit <= count or not 0 < shards <= count:
        raise ValueError('Invalid sample limit or shard count')
    from scripts.run_hygon_scienceqa_parallel import verify_weights
    verify_weights(a.model_path, a.weight_manifest)
    if audited['common_config'].get('weight_manifest_sha256') != sha256_file(a.weight_manifest):
        raise ValueError('Processor model does not match audited model manifest')
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(str(a.model_path), local_files_only=True)
    examples = []
    for index in range(a.limit):
        path = a.output / f'shard-{index % shards:03d}-of-{shards:03d}' / f'row-{index:06d}.json'
        if sha256_file(path) != audited['row_sha256'].get(str(index)):
            raise ValueError('Audited row changed')
        row = json.loads(path.read_text())
        if len(row['candidates']['greedy']['image_paths']) != len(row['candidates']['png_1']['image_paths']) or len(row['images']) != len(row['candidates']['png_1']['image_paths']):
            raise ValueError('Audited image list lengths differ')
        for number, (jpeg, png) in enumerate(zip(row['candidates']['greedy']['image_paths'],
                                                  row['candidates']['png_1']['image_paths'])):
            if sha256_file(jpeg) != row['images'][number]['source_sha256'] or sha256_file(png) != row['images'][number]['views']['png']['file_sha256']:
                raise ValueError('Audited image changed')
            examples.append({'sample_id': row['sample_id'], 'image_index': number,
                             'tensors': compare_pair(processor.image_processor, jpeg, png)})
    report = {'status': 'passed', 'labels_read': False, 'examples': examples,
              'audit_report_sha256': a.audit_report_sha256, 'weight_manifest_sha256': sha256_file(a.weight_manifest),
              'note': 'PIL RGB inputs through local AutoProcessor only; vLLM server decoder/tensors were not inspected.'}
    a.report.parent.mkdir(parents=True, exist_ok=True)
    with a.report.open('x', encoding='utf-8') as handle: json.dump(report, handle, indent=2); handle.write('\n')
    print(json.dumps({'status': 'passed', 'pairs': len(examples), 'labels_read': False}))


if __name__ == '__main__': main()
