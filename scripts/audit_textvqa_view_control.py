#!/usr/bin/env python3
"""Audit a complete sharded view-control run without opening labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
import PIL

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer, normalize_answer
from core.multimodal.image_ops import sha256_file
from core.multimodal.prompts import format_question
from core.multimodal.schema import GenerationResponse, SamplingConfig
from core.multimodal.textvqa_text_runner import TEXTVQA_SUFFIX, TEXTVQA_SYSTEM, textvqa_format_ok
from core.multimodal.textvqa_view_control import ARMS, PROMPT_SHA, VERSION, VIEWS, make_control_views, vote
from core.multimodal.tf_ttcl_direct_runner import _digest


def audit_shards(output, samples, limit, shard_count):
    if not (0 < limit <= len(samples) and 0 < shard_count <= limit):
        raise ValueError('Invalid audit bounds')
    if len({s.sample_id for s in samples[:limit]}) != limit:
        raise ValueError('Duplicate sample IDs')
    root = Path(output)
    common = None
    devices = {}
    rows = [None] * limit
    logical = {a: {'prompt_tokens': 0, 'completion_tokens': 0, 'latency_seconds': 0.0} for a in ARMS}
    physical = {'stored_unique_requests': 0, 'prompt_tokens': 0,
                'completion_tokens': 0, 'latency_seconds': 0.0}
    changes = {'png': 0, 'unsharp': 0, 'contrast': 0, 'pixels': 0,
               'exif_orientation_present': 0, 'exif_orientation_nontrivial': 0,
               'icc_profile_present': 0}
    row_hashes = {}
    for shard in range(shard_count):
        directory = root / f'shard-{shard:03d}-of-{shard_count:03d}'
        config = json.loads((directory / 'config.json').read_text())
        if (config.get('version'), config.get('prompt_sha256'), config.get('shard_index'),
            config.get('shard_count'), config.get('limit'), config.get('arms'),
            config.get('labels_read'), config.get('memory_enabled')) != (
                VERSION, PROMPT_SHA, shard, shard_count, limit, list(ARMS), False, False):
            raise ValueError('Shard identity/config mismatch')
        if config.get('pillow_version') != PIL.__version__:
            raise ValueError('Pillow version differs from the recorded transforms')
        device = config.get('device_id')
        if not isinstance(device, int) or not 0 <= device < 8 or device in devices.values():
            raise ValueError('Invalid or repeated shard device')
        devices[shard] = device
        identity = {k: v for k, v in config.items() if k not in ('shard_index', 'device_id')}
        if common is None: common = identity
        elif common != identity: raise ValueError('Incompatible shard configurations')
        indices = list(range(shard, limit, shard_count))
        if {p.name for p in directory.glob('row-*.json')} != {f'row-{i:06d}.json' for i in indices}:
            raise ValueError('Missing or unexpected committed row')
        expected_traces = {}
        for index in indices:
            sample = samples[index]
            path = directory / f'row-{index:06d}.json'
            row = json.loads(path.read_text())
            if (row.get('sample_index'), row.get('sample_id'), row.get('question'),
                row.get('config_sha256'), row.get('labels_read'), row.get('memory_enabled')) != (
                    index, sample.sample_id, sample.question, _digest(config), False, False):
                raise ValueError('Row identity or label boundary mismatch')
            views, images = make_control_views(sample.image_paths, directory / 'image_views',
                                               sample.sample_id, require_existing=True)
            if row.get('images') != images:
                raise ValueError('Source/view hash or pixel statistics mismatch')
            for image in images:
                changes['pixels'] += image['width'] * image['height']
                changes['exif_orientation_present'] += image['exif_orientation'] is not None
                changes['exif_orientation_nontrivial'] += image['exif_orientation'] not in (None, 1)
                changes['icc_profile_present'] += image['icc_present']
                for name in ('png', 'unsharp', 'contrast'):
                    changes[name] += image['views'][name]['changed_pixels']
            candidates = row.get('candidates', {})
            expected_names = {'greedy'} | {f'{v}_{n}' for v in VIEWS for n in (1, 2)}
            if set(candidates) != expected_names or set(row.get('arms', {})) != set(ARMS):
                raise ValueError('Incomplete candidates or arms')
            user = format_question(sample.question, sample.choices, sample.metadata) + '\n\n' + TEXTVQA_SUFFIX
            for name, call in candidates.items():
                greedy = name == 'greedy'
                view = 'jpeg' if greedy else name.rsplit('_', 1)[0]
                offset = 10 if greedy else 19 + int(name.rsplit('_', 1)[1])
                sampling = asdict(SamplingConfig(temperature=0.0 if greedy else 0.7,
                    top_p=None if greedy else 0.9, max_tokens=384,
                    seed=config['seed'] + index * 100 + offset))
                hashes = [sha256_file(p) for p in views[view]]
                if (call.get('name'), call.get('system'), call.get('user'), call.get('image_paths'),
                    call.get('image_hashes'), call.get('sampling')) != (
                        name, TEXTVQA_SYSTEM, user, views[view], hashes, sampling):
                    raise ValueError(f'Candidate request mismatch: {index}/{name}')
                response = GenerationResponse(**call['response'])
                if any(not isinstance(getattr(response, key), (int, float)) or
                       not math.isfinite(getattr(response, key)) or getattr(response, key) < 0
                       for key in ('prompt_tokens', 'completion_tokens', 'latency_seconds')):
                    raise ValueError('Nonfinite or negative response cost')
                raw = extract_final_answer(response.content)
                answer = normalize_answer(raw, 'textvqa')
                if (call.get('raw_answer'), call.get('answer'), call.get('format_ok')) != (
                        raw, answer, textvqa_format_ok(response, answer)):
                    raise ValueError(f'Candidate output mismatch: {index}/{name}')
                trace_sampling = dict(sampling)
                if trace_sampling.get('output_schema') is None: trace_sampling.pop('output_schema', None)
                request = {'namespace': config, 'model': config['model'], 'system_prompt': TEXTVQA_SYSTEM,
                           'user_text': user, 'image_hashes': hashes, 'sampling': trace_sampling}
                key = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                trace = json.loads((directory / 'response_trace' / (key + '.json')).read_text())
                if trace != {'request': request, 'response': call['response']}:
                    raise ValueError('Immutable trace mismatch')
                expected_traces[key] = response
            greedy = candidates['greedy']
            for arm in ARMS:
                names = ([arm+'_1', arm+'_2'] if arm != 'mixed' else ['unsharp_1', 'contrast_2'])
                group = [greedy, *(candidates[name] for name in names)]
                if row['arms'][arm] != vote(group):
                    raise ValueError('Recomputed vote mismatch')
                for c in group:
                    for key in logical[arm]: logical[arm][key] += c['response'][key]
            rows[index] = row
            row_hashes[str(index)] = sha256_file(path)
        trace_names = {p.stem for p in (directory / 'response_trace').glob('*.json')}
        if trace_names != set(expected_traces): raise ValueError('Orphan or missing traces')
        physical['stored_unique_requests'] += len(expected_traces)
        for response in expected_traces.values():
            for key in ('prompt_tokens', 'completion_tokens', 'latency_seconds'):
                physical[key] += getattr(response, key)
    if any(row is None for row in rows): raise ValueError('Incomplete ordered sample stream')
    return ({'status': 'passed', 'count': limit, 'shard_count': shard_count,
             'labels_read': False, 'memory_enabled': False, 'common_config': common, 'devices': devices,
             'row_sha256': row_hashes, 'logical_per_arm': logical,
             'physical_stored_unique_requests': physical, 'changed_pixels': changes,
             'note': 'Decoded RGB equality does not prove equality of tensors in the model server.'}, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'inference', 'subset-manifest', 'model-path', 'weight-manifest', 'report'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--subset-manifest-sha256', required=True)
    p.add_argument('--excluded-inference', type=Path, action='append', required=True)
    p.add_argument('--count', type=int, choices=(20, 400), required=True)
    p.add_argument('--shard-count', type=int, required=True)
    p.add_argument('--stack-id', required=True)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if a.report.exists(): raise FileExistsError(a.report)
    from scripts.run_hygon_scienceqa_parallel import verify_weights
    from scripts.run_hygon_textvqa_rule_control_online import load_rule_fresh
    from scripts.run_hygon_textvqa_view_control import (EXPECTED_INFERENCE, EXPECTED_MANIFEST,
                                                       MODEL, MODEL_REVISION, view_source_fingerprint)
    from core.multimodal.textvqa_view_control import atomic_json
    if a.subset_manifest_sha256 != EXPECTED_MANIFEST or sha256_file(a.inference) != EXPECTED_INFERENCE:
        raise ValueError('Unexpected frozen development input')
    samples, meta = load_rule_fresh(a.inference, a.subset_manifest, a.subset_manifest_sha256,
                                    a.excluded_inference, a.count)
    verify_weights(a.model_path, a.weight_manifest)
    report, _ = audit_shards(a.output, samples, a.count, a.shard_count)
    expected = {'input_sha256': meta['inference_sha256'], 'subset_manifest_sha256': EXPECTED_MANIFEST,
                'model': MODEL, 'model_revision': MODEL_REVISION, 'seed': a.seed,
                'source_fingerprint': view_source_fingerprint(Path(__file__).resolve().parents[1]),
                'stack_id': a.stack_id, 'weight_manifest_sha256': sha256_file(a.weight_manifest)}
    if any(report['common_config'].get(k) != v for k, v in expected.items()):
        raise ValueError('Completed shards differ from frozen source/model/input identity')
    a.report.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(a.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
