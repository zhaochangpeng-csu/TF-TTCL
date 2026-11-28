"""No-memory, fixed-question TextVQA image controls with resumable shards.

Input objects contain no targets. Each item is paired on one backend/device.
The PNG check concerns PIL-decoded RGB pixels, not the serving engine's
internal image tensors; byte format and MIME remain different.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import PIL
from PIL import Image, ImageChops, ImageEnhance, ImageFilter

from .answers import extract_final_answer, normalize_answer
from .image_ops import sha256_file
from .prompts import format_question
from .replay import ResponseTraceBackend
from .schema import SamplingConfig
from .text_only_runner import choose_vote
from .textvqa_text_runner import TEXTVQA_SUFFIX, TEXTVQA_SYSTEM, textvqa_format_ok
from .tf_ttcl_direct_runner import _digest

VERSION = 'textvqa_view_control_v1'
VIEWS = ('jpeg', 'png', 'unsharp', 'contrast')
ARMS = ('jpeg', 'png', 'unsharp', 'contrast', 'mixed')
PROMPT_SHA = _digest([TEXTVQA_SYSTEM, TEXTVQA_SUFFIX])


def _pixel_sha(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def _changed_pixels(left, right):
    channels = ImageChops.difference(left, right).split()
    mask = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2])
    return left.width * left.height - mask.histogram()[0]


def make_control_views(image_paths, output_dir, sample_id, *, require_existing=False):
    """Preserve decoded geometry and verify each deterministic output pixel."""
    if not image_paths or not sample_id:
        raise ValueError('Need image(s) and sample identity')
    output_dir = Path(output_dir)
    if not require_existing:
        output_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(sample_id.encode()).hexdigest()[:20]
    paths = {name: [] for name in VIEWS}
    images = []
    for index, raw in enumerate(image_paths):
        source_path = Path(raw).resolve(strict=True)
        with Image.open(source_path) as opened:
            if opened.format != 'JPEG':
                raise ValueError('This controlled protocol requires JPEG source images')
            orientation = opened.getexif().get(274)
            if orientation is not None:
                orientation = int(orientation)
            icc_present = 'icc_profile' in opened.info
            icc = opened.info.get('icc_profile')
            if icc is not None and not isinstance(icc, bytes):
                raise ValueError('Unexpected source ICC profile type')
            metadata = {'source_format': opened.format, 'source_mode': opened.mode,
                        'exif_orientation': orientation, 'icc_present': icc_present,
                        'icc_sha256': hashlib.sha256(icc).hexdigest() if icc is not None else None}
            source = opened.convert('RGB')
            expected = {'png': source.copy(),
                'unsharp': source.filter(ImageFilter.UnsharpMask(radius=1, percent=60, threshold=3)),
                'contrast': ImageEnhance.Contrast(source).enhance(1.08)}
        paths['jpeg'].append(str(source_path))
        rec = {**metadata, 'source_sha256': sha256_file(source_path), 'width': source.width,
               'height': source.height, 'source_rgb_sha256': _pixel_sha(source), 'views': {}}
        for name, image in expected.items():
            target = output_dir / f'{key}_{index}_{name}.png'
            if not target.exists():
                if require_existing:
                    raise FileNotFoundError(target)
                temporary = target.with_name(f'.{target.name}.{os.getpid()}.tmp')
                image.save(temporary, format='PNG', optimize=False)
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    pass
                finally:
                    temporary.unlink()
            with Image.open(target) as actual:
                if actual.format != 'PNG' or actual.mode != 'RGB' or actual.size != source.size:
                    raise ValueError(f'Unexpected format, mode or size: {target}')
                if ImageChops.difference(actual, image).getbbox() is not None:
                    raise ValueError(f'Image differs from deterministic view: {target}')
                changed = _changed_pixels(source, actual)
                if name == 'png' and changed:
                    raise ValueError('PNG must preserve all decoded RGB pixels')
                rec['views'][name] = {'file_sha256': sha256_file(target),
                    'rgb_sha256': _pixel_sha(actual), 'changed_pixels': changed}
            paths[name].append(str(target.resolve()))
        images.append(rec)
    return paths, images


def vote(candidates):
    """Use original vote; identify a deterministic raw-answer representative."""
    answer = choose_vote(candidates)
    valid = [c for c in candidates if c['format_ok']]
    choices = valid if valid else [candidates[0]]
    chosen = next(c for c in choices if c['answer'] == answer)
    return {'answer': answer, 'selected_name': chosen['name'],
            'candidate_names': [c['name'] for c in candidates]}


def _call(backend, sample, index, name, images, seed, offset, *, greedy=False):
    system = TEXTVQA_SYSTEM
    user = format_question(sample.question, sample.choices, sample.metadata) + '\n\n' + TEXTVQA_SUFFIX
    sampling = SamplingConfig(temperature=0.0 if greedy else 0.7,
        top_p=None if greedy else 0.9, max_tokens=384, seed=seed + 100 * index + offset)
    response = backend.generate(system, user, images, sampling)
    raw = extract_final_answer(response.content)
    answer = normalize_answer(raw, 'textvqa')
    return {'name': name, 'system': system, 'user': user, 'sampling': asdict(sampling),
            'image_paths': list(images), 'image_hashes': [sha256_file(p) for p in images],
            'raw_answer': raw, 'answer': answer,
            'format_ok': textvqa_format_ok(response, answer), 'response': asdict(response)}


def run_item(backend, sample, index, views_root, seed=0):
    if sample.dataset != 'textvqa':
        raise ValueError('TextVQA samples required')
    sample.validate_images()
    views, images = make_control_views(sample.image_paths, views_root, sample.sample_id)
    greedy = _call(backend, sample, index, 'greedy', views['jpeg'], seed, 10, greedy=True)
    candidates = {'greedy': greedy}
    for view in VIEWS:
        for number in (1, 2):
            name = f'{view}_{number}'
            candidates[name] = _call(backend, sample, index, name, views[view], seed, 19 + number)
    arms = {view: vote([greedy, candidates[view+'_1'], candidates[view+'_2']]) for view in VIEWS}
    arms['mixed'] = vote([greedy, candidates['unsharp_1'], candidates['contrast_2']])
    return {'sample_index': index, 'sample_id': sample.sample_id, 'question': sample.question,
            'images': images, 'candidates': candidates, 'arms': arms,
            'labels_read': False, 'memory_enabled': False}


def atomic_json(path, value):
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with temporary.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    os.link(temporary, path)
    temporary.unlink()


def run_shard(backend, samples, output, config):
    required = ('input_sha256', 'model', 'model_revision', 'source_fingerprint', 'stack_id',
                'weight_manifest_sha256', 'seed', 'limit', 'shard_count', 'shard_index', 'device_id',
                'pillow_version')
    if any(key not in config for key in required):
        raise ValueError('Incomplete shard identity')
    if config['model'] != backend.model_name or config['pillow_version'] != PIL.__version__:
        raise ValueError('Backend model or Pillow version mismatch')
    limit, count, shard = config['limit'], config['shard_count'], config['shard_index']
    if not (0 < limit <= len(samples) and 0 < count <= limit and 0 <= shard < count):
        raise ValueError('Invalid shard bounds')
    config = {**config, 'version': VERSION, 'prompt_sha256': PROMPT_SHA,
              'arms': list(ARMS), 'labels_read': False, 'memory_enabled': False}
    root = Path(output) / f'shard-{shard:03d}-of-{count:03d}'
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / 'config.json'
        if manifest.exists():
            if json.loads(manifest.read_text()) != config:
                raise ValueError('Refusing incompatible shard resume')
        else:
            atomic_json(manifest, config)
        trace = ResponseTraceBackend(backend, root / 'response_trace', config, 'record')
        for index in range(shard, limit, count):
            path = root / f'row-{index:06d}.json'
            if path.exists():
                old = json.loads(path.read_text())
                if (old.get('config_sha256'), old.get('sample_index'), old.get('sample_id'),
                    set(old.get('arms', {})), old.get('labels_read')) != (
                    _digest(config), index, samples[index].sample_id, set(ARMS), False):
                    raise ValueError('Existing row identity mismatch')
                continue
            row = run_item(trace, samples[index], index, root / 'image_views', config['seed'])
            row['config_sha256'] = _digest(config)
            atomic_json(path, row)
            print(json.dumps({'index': index, 'sample_id': samples[index].sample_id,
                              'labels_read': False}), flush=True)
        return trace.trace_stats
