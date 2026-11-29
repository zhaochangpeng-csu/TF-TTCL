#!/usr/bin/env python3
"""Post-hoc surface-alignment groups for the audited TextVQA greedy output.

Grouping uses no labels and does not change predictions. Exact contiguous token
containment is only a lexical property, not proof that an answer is grounded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.datasets import _extract_answers
from scripts.audit_textvqa_view_control import audit_shards
from scripts.create_label_isolated_subset import sha256_file
from scripts.rescore_textvqa_mmf import load_evaluator, score_one, MMF_REVISION, MMF_SHA256
from scripts.run_hygon_scienceqa_parallel import verify_weights
from scripts.run_hygon_textvqa_rule_control_online import load_rule_fresh
from scripts.run_hygon_textvqa_view_control import (EXPECTED_INFERENCE, EXPECTED_MANIFEST,
    MODEL, MODEL_REVISION, view_source_fingerprint)

VERSION = 'textvqa_greedy_observed_lexical_alignment_v1'
REFERENCE_AUDIT_SHA = 'ff91f6c88ff5f94104f961fd1c3101a17dc9b06ec44a5cc5ddf6d12881fd8c2e'
_OBS = re.compile(r'(?ims)^\s*Observed:\s*(.*?)\s*^\s*Reasoning\s*:')
_FINAL = re.compile(r'(?im)^\s*Final answer\s*:\s*(.*?)\s*$')
_TOKENS = re.compile(r'[^\W_]+', re.UNICODE)
_NUMBER = re.compile(r'^[+-]?(?:\d+(?:[.,]\d+)*|\.\d+)$')


def tokens(text):
    """NFKC+casefold and Unicode alphanumeric runs; contiguous tokens only."""
    return _TOKENS.findall(unicodedata.normalize('NFKC', text).casefold())


def classify(content):
    if not isinstance(content, str):
        raise TypeError('Expected model output text')
    obs, final = list(_OBS.finditer(content)), list(_FINAL.finditer(content))
    if len(obs) != 1 or len(final) != 1 or obs[0].end() > final[0].start():
        return 'unparseable'
    observed, answer = obs[0].group(1).strip(), final[0].group(1).strip()
    if not observed or not answer or not tokens(answer):
        return 'unparseable'
    normalized = unicodedata.normalize('NFKC', answer).casefold().strip(' \t\r\n.!?"\'')
    if normalized in ('yes', 'no'):
        return 'yes_no'
    if _NUMBER.fullmatch(normalized):
        return 'numeric'
    source, query = tokens(observed), tokens(answer)
    present = any(source[i:i+len(query)] == query for i in range(len(source)-len(query)+1))
    return 'answer_in_observed' if present else 'answer_not_in_observed'


def grouped_records(rows):
    if len(rows) != 400:
        raise ValueError('Expected the completed 400-item stream')
    result = []
    for index, row in enumerate(rows):
        if row.get('sample_index') != index or row.get('labels_read') is not False:
            raise ValueError('Invalid order or label boundary')
        candidate = row['candidates']['greedy']
        raw = candidate['response']['content']
        result.append({'sample_index': index, 'sample_id': str(row['sample_id']),
                       'group': classify(raw),
                       'response_sha256': hashlib.sha256(raw.encode()).hexdigest()})
    return result


def audit_and_group(args):
    if args.subset_manifest_sha256 != EXPECTED_MANIFEST or sha256_file(args.inference) != EXPECTED_INFERENCE:
        raise ValueError('Wrong pinned input')
    if sha256_file(args.reference_audit) != REFERENCE_AUDIT_SHA:
        raise ValueError('Wrong original pre-scoring audit hash')
    reference = json.loads(args.reference_audit.read_text())
    if (reference.get('status'), reference.get('count'), reference.get('labels_read')) != ('passed', 400, False):
        raise ValueError('Original pre-scoring audit is incomplete')
    samples, data = load_rule_fresh(args.inference, args.subset_manifest,
        args.subset_manifest_sha256, args.excluded_inference, 400)
    verify_weights(args.model_path, args.weight_manifest)
    report, rows = audit_shards(args.output_root, samples, 400, args.shard_count)
    if (report['row_sha256'] != reference.get('row_sha256') or
            report['common_config'] != reference.get('common_config')):
        raise ValueError('Rows differ from the original audited scoring source')
    cfg = report['common_config']
    expected = {'input_sha256': EXPECTED_INFERENCE, 'subset_manifest_sha256': EXPECTED_MANIFEST,
                'model': MODEL, 'model_revision': MODEL_REVISION, 'seed': args.seed,
                'stack_id': args.stack_id, 'weight_manifest_sha256': sha256_file(args.weight_manifest),
                'source_fingerprint': view_source_fingerprint(Path(__file__).resolve().parents[1])}
    if (report['status'], report['labels_read'], report['memory_enabled']) != ('passed', False, False) or any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('Audit or frozen model/input/source identity mismatch')
    records = grouped_records(rows)
    if [r['sample_id'] for r in records] != [str(x) for x in data['selected_ids']]:
        raise ValueError('Frozen IDs differ from grouped rows')
    for i in range(400):
        p = args.output_root / f'shard-{i % args.shard_count:03d}-of-{args.shard_count:03d}' / f'row-{i:06d}.json'
        if sha256_file(p) != report['row_sha256'][str(i)]:
            raise ValueError('Audited row changed')
    result = {'protocol': VERSION, 'labels_read': False, 'input_sha256': EXPECTED_INFERENCE,
              'original_audit_sha256': REFERENCE_AUDIT_SHA,
              'manifest_sha256': EXPECTED_MANIFEST, 'source_fingerprint': cfg['source_fingerprint'],
              'row_sha256': report['row_sha256'], 'groups': dict(Counter(x['group'] for x in records)),
              'records': records, 'note': 'Lexical containment is not a semantic or visual verifier.'}
    return result, rows, data


def summarize(records, rows, targets, evaluator):
    if len(records) != len(rows) or len(rows) != len(targets) or not rows:
        raise ValueError('Unequal or empty inputs')
    scores = defaultdict(list)
    for record, row, target in zip(records, rows, targets):
        if (record['sample_index'], record['sample_id']) != (row['sample_index'], str(row['sample_id'])):
            raise ValueError('Misaligned records')
        raw = row['candidates']['greedy']['raw_answer']
        scores[record['group']].append(score_one(evaluator, raw, target))
    return {k: {'n': len(v), 'mmf_mean': sum(v)/len(v)} for k, v in sorted(scores.items())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('group', 'score'))
    for name in ('output-root', 'inference', 'subset-manifest', 'model-path', 'weight-manifest', 'reference-audit', 'output'):
        p.add_argument('--'+name, required=True, type=Path)
    p.add_argument('--subset-manifest-sha256', required=True)
    p.add_argument('--excluded-inference', type=Path, action='append', required=True)
    p.add_argument('--shard-count', type=int, required=True)
    p.add_argument('--stack-id', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--groups', type=Path)
    p.add_argument('--labels', type=Path)
    p.add_argument('--mmf-evaluator', type=Path)
    args = p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    grouped, rows, data = audit_and_group(args)
    if args.stage == 'group':
        if any(x is not None for x in (args.groups, args.labels, args.mmf_evaluator)):
            raise ValueError('Group stage cannot access label or evaluator paths')
        result = grouped
    else:
        if any(x is None for x in (args.groups, args.labels, args.mmf_evaluator)):
            raise ValueError('Score stage requires groups, labels and pinned evaluator')
        if json.loads(args.groups.read_text()) != grouped:
            raise ValueError('Grouping differs from recomputed label-free source')
        evaluator = load_evaluator(args.mmf_evaluator)
        # Open isolated targets only after the complete source and grouping audits.
        raw = args.labels.read_bytes()
        if hashlib.sha256(raw).hexdigest() != data['labels_sha256']:
            raise ValueError('Isolated label hash mismatch')
        labels = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if [str(x.get('id')) for x in labels] != [r['sample_id'] for r in grouped['records']]:
            raise ValueError('Isolated labels differ from source order')
        targets = [_extract_answers(x, x.get('choices', x.get('options', []))) for x in labels]
        result = {'protocol': VERSION, 'n': 400, 'source_group_sha256': sha256_file(args.groups),
                  'labels_sha256': data['labels_sha256'], 'upstream_revision': MMF_REVISION,
                  'upstream_sha256': MMF_SHA256,
                  'by_group': summarize(grouped['records'], rows, targets, evaluator),
                  'note': 'Post-hoc development association; lexical containment is not semantic grounding. '
                          'No prediction or memory is changed; EvalAI parity is unverified.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2); handle.write('\n')
    print(json.dumps({'status': 'completed', 'stage': args.stage, 'n': 400, 'output': str(args.output)}))


if __name__ == '__main__': main()
