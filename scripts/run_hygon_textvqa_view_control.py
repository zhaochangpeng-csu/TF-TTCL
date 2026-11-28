#!/usr/bin/env python3
"""Run one label-free fixed-view TextVQA shard on its own model service."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.create_label_isolated_subset import sha256_file
from scripts.run_hygon_scienceqa_parallel import verify_weights
from scripts.run_hygon_textvqa_rule_control_online import load_rule_fresh
from scripts.run_hygon_tf_ttcl_direct import MODEL_REVISION, source_fingerprint

EXPECTED_MANIFEST = 'bdcda110fe725732fa4072ab4cc87b067d6d93c7c3696bdb354510adbdcb01fd'
EXPECTED_INFERENCE = 'e2a66a58040d117248024bfa06ebb489b3513261551d53dd9768269649dbcf1e'
MODEL = 'Qwen/Qwen2.5-VL-7B-Instruct'


def view_source_fingerprint(project: Path) -> str:
    return hashlib.sha256((source_fingerprint(project) +
        sha256_file(project / 'scripts/run_hygon_textvqa_view_control.py')).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inference', 'subset-manifest', 'output', 'model-path', 'weight-manifest'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--subset-manifest-sha256', required=True)
    parser.add_argument('--excluded-inference', action='append', type=Path, required=True)
    parser.add_argument('--count', type=int, choices=(20, 400), required=True)
    parser.add_argument('--shard-count', type=int, required=True)
    parser.add_argument('--shard-index', type=int, required=True)
    parser.add_argument('--device-id', type=int, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--base-url', default='http://127.0.0.1:19000/v1')
    parser.add_argument('--stack-id', required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if (args.subset_manifest_sha256 != EXPECTED_MANIFEST or sha256_file(args.inference) != EXPECTED_INFERENCE
            or not 1 <= args.shard_count <= min(8, args.count)
            or not 0 <= args.shard_index < args.shard_count
            or not 0 <= args.device_id < 8 or not args.stack_id.strip()):
        raise ValueError('Expected the frozen scored development stream and valid shard identity')
    output = args.output.resolve()
    if any(path.resolve().is_relative_to(output) or output.is_relative_to(path.resolve())
           for path in (args.inference.parent, args.subset_manifest.parent, args.model_path)):
        raise ValueError('Output must be separate from source data and model')
    samples, meta = load_rule_fresh(args.inference, args.subset_manifest,
        args.subset_manifest_sha256, args.excluded_inference, args.count)
    verify_weights(args.model_path, args.weight_manifest)
    from PIL import __version__ as pillow_version
    config = {'input_sha256': meta['inference_sha256'], 'subset_manifest_sha256': args.subset_manifest_sha256,
              'model': MODEL, 'model_revision': MODEL_REVISION,
              'source_fingerprint': view_source_fingerprint(Path(__file__).resolve().parents[1]),
              'stack_id': args.stack_id, 'weight_manifest_sha256': sha256_file(args.weight_manifest),
              'pillow_version': pillow_version,
              'seed': args.seed, 'limit': args.count, 'shard_count': args.shard_count,
              'shard_index': args.shard_index, 'device_id': args.device_id,
              'labels_read': False, 'memory_enabled': False}
    if args.check_only:
        print(json.dumps({'status': 'passed', **config}, indent=2)); return
    from core.multimodal.client import OpenAIVLMClient
    from core.multimodal.textvqa_view_control import run_shard
    client = OpenAIVLMClient(args.base_url, MODEL)
    if MODEL not in [m.id for m in client.client.models.list().data]:
        raise ValueError('Wrong served model')
    trace = run_shard(client, samples, output, config)
    print(json.dumps({'status': 'completed', 'labels_read': False, 'trace_stats': trace, **config}, indent=2))


if __name__ == '__main__':
    main()
