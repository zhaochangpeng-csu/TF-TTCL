#!/usr/bin/env python3
"""CPU-only, label-free local image-processor sizing for flattened DocVQA.

The report is not a vLLM request audit. The server may decode, resize or
tokenize differently, and visual tokens plus reserved generation omit the
chat template and question. Only a lower-bound overflow is conclusive.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HIP_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, __version__ as pillow_version
from scripts.inspect_baseline_io import require_label_free
from scripts.run_docvqa2026_greedy_smoke import make_manifest, read_and_select


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def image_tokens(grid, merge_size):
    if (len(grid) != 3 or any(type(x) is not int or x <= 0 for x in grid)
            or type(merge_size) is not int or merge_size <= 0):
        raise ValueError('Invalid image grid or merge size')
    if grid[1] % merge_size or grid[2] % merge_size:
        raise ValueError('Image grid is not divisible by spatial merge size')
    return grid[0] * (grid[1] // merge_size) * (grid[2] // merge_size)


def preflight_image(path, processor, max_pixels):
    path = Path(path)
    digest = sha256_file(path)
    with Image.open(path) as image:
        size = list(image.size)
        if size[0] * size[1] > max_pixels:
            raise ValueError('Image exceeds configured CPU preflight pixel cap')
        rgb = image.convert('RGB')
        result = processor(images=[rgb], return_tensors='pt')
        grids = result['image_grid_thw'].tolist()
        if len(grids) != 1:
            raise ValueError('Expected exactly one image grid')
        grid = [int(x) for x in grids[0]]
        tokens = image_tokens(grid, int(processor.merge_size))
        del result, rgb
    gc.collect()
    return {'path': str(path), 'sha256': digest, 'original_size_wh': size,
            'image_grid_thw': grid, 'image_tokens': tokens}


def inspect_rows(rows, input_dir, processor, context_limit, reserve, max_pixels):
    if context_limit <= 0 or reserve < 0 or max_pixels <= 0:
        raise ValueError('Invalid context, reserve or pixel cap')
    result, ids, cache = [], set(), {}
    for row in rows:
        require_label_free(row)
        identifier = str(row['id'])
        if identifier in ids:
            raise ValueError('Duplicate question ID')
        ids.add(identifier)
        if not isinstance(row.get('question'), str) or not row['question']:
            raise ValueError('Missing question')
        paths = row.get('image_paths')
        if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
            raise ValueError('Expected a nonempty ordered image_paths list')
        entry = {'id': identifier, 'pages': [], 'status': 'ok'}
        for value in paths:
            path = Path(value)
            if not path.is_absolute():
                path = input_dir / path
            path = path.resolve()
            try:
                # Verify the bytes even for pages repeated across questions.
                digest = sha256_file(path)
                key = (str(path), digest)
                if key not in cache:
                    cache[key] = preflight_image(path, processor, max_pixels)
                    if cache[key]['sha256'] != digest:
                        raise ValueError('Image changed while processing')
                entry['pages'].append(cache[key])
            except Exception as exc:
                entry['status'] = 'preflight_error'
                entry['pages'].append({'path': str(path), 'error': type(exc).__name__ + ': ' + str(exc)})
        if entry['status'] == 'ok':
            total = sum(page['image_tokens'] for page in entry['pages'])
            entry.update(image_tokens=total, generation_reserve=reserve,
                         image_plus_reserve=total + reserve,
                         capacity='lower_bound_overflow' if total + reserve > context_limit else 'unknown')
        else:
            entry['capacity'] = 'unknown_preflight_error'
        result.append(entry)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'selection-manifest', 'model-path', 'report'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--input-sha256', required=True)
    parser.add_argument('--context-limit', type=int, default=32768)
    parser.add_argument('--generation-reserve', type=int, default=512)
    parser.add_argument('--max-image-pixels', type=int, default=30000000)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(args.report)
    if sha256_file(args.input) != args.input_sha256:
        raise ValueError('Frozen label-free input SHA256 mismatch')
    if args.threads < 1:
        raise ValueError('threads must be positive')
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    os.environ['MKL_NUM_THREADS'] = str(args.threads)
    selection = json.loads(args.selection_manifest.read_text())
    if selection != make_manifest(args.input):
        raise ValueError('Smoke manifest does not match fixed source selection and image hashes')
    _, selected = read_and_select(args.input)
    rows = [row for row, _ in selected]
    for row in rows:
        require_label_free(row)
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(args.threads)
    processor = AutoProcessor.from_pretrained(str(args.model_path), local_files_only=True)
    config_path = args.model_path / 'preprocessor_config.json'
    config = json.loads(config_path.read_text())
    checked = inspect_rows(rows, args.input.parent, processor.image_processor,
                           args.context_limit, args.generation_reserve, args.max_image_pixels)
    report = {'labels_read': False, 'input_sha256': args.input_sha256,
              'selection_manifest_sha256': sha256_file(args.selection_manifest),
              'model_path': str(args.model_path.resolve()), 'processor_config': config,
              'processor_config_sha256': sha256_file(config_path),
              'transformers_version': importlib.metadata.version('transformers'),
              'pillow_version': pillow_version, 'context_limit': args.context_limit,
              'generation_reserve': args.generation_reserve,
              'max_image_pixels': args.max_image_pixels, 'rows': checked,
              'note': ('Local PIL RGB and AutoProcessor only. This is not the server decoder or a '
                       'complete prompt token count; unknown capacity is not evidence of a fit.')}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
    print(json.dumps({'rows': len(checked), 'errors': sum(x['status'] != 'ok' for x in checked),
                      'lower_bound_overflow': sum(x['capacity'] == 'lower_bound_overflow' for x in checked)}))


if __name__ == '__main__':
    main()
