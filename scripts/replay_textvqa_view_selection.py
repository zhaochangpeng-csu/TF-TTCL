#!/usr/bin/env python3
"""Post-hoc seven-candidate selection; never generates model responses.

`select` is label-free. `score` first repeats all source/image/trace checks and
replays the immutable selection before reading any isolated labels. This is an
exploratory analysis of a previously scored development set, not confirmation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.textvqa_view_control import vote
from core.multimodal.datasets import _extract_answers
from scripts.audit_textvqa_view_control import audit_shards
from scripts.compare_textvqa_format_memory import contrast
from scripts.create_label_isolated_subset import sha256_file
from scripts.rescore_textvqa_mmf import load_evaluator, score_one, MMF_REVISION, MMF_SHA256
from scripts.run_hygon_scienceqa_parallel import verify_weights
from scripts.run_hygon_textvqa_rule_control_online import load_rule_fresh
from scripts.run_hygon_textvqa_view_control import EXPECTED_INFERENCE, EXPECTED_MANIFEST, MODEL, MODEL_REVISION

VERSION = 'textvqa_fixed_seven_candidate_replay_v1'
EXPECTED_SOURCE = '868c8d8ea17f396b673a1b86eadb06506753b97d3daddc1011a9177d2bf1ce2e'
EXPECTED_STACK = 'hygon_dtk2604_vllm0210_torch210_transformers550_ctx32768_view_control_v1'
SEVEN = ('greedy', 'jpeg_1', 'jpeg_2', 'unsharp_1', 'unsharp_2', 'contrast_1', 'contrast_2')
JPEG = SEVEN[:3]
NINE = SEVEN + ('png_1', 'png_2')
METHODS = ('greedy', 'jpeg3_vote', 'seven_vote', 'cross_view_gate')


def selections(candidates):
    """Frozen rules: view count, then votes, then earliest 7-candidate order.

    Only valid non-greedy normalized answers supported by >=2 of JPEG, unsharp,
    contrast may override greedy. A valid greedy candidate contributes JPEG
    support. When no alternative qualifies, return greedy even if invalid.
    PNG is deliberately excluded because it decodes to the same RGB pixels.
    """
    if not set(NINE).issubset(candidates):
        raise ValueError('Missing candidates')
    greedy = candidates['greedy']
    votes3 = vote([candidates[name] for name in JPEG])
    votes7 = vote([candidates[name] for name in SEVEN])
    count, views, first = Counter(), defaultdict(set), {}
    for i, name in enumerate(SEVEN):
        item = candidates[name]
        if not item['format_ok']:
            continue
        answer = item['answer']
        count[answer] += 1
        views[answer].add('jpeg' if name == 'greedy' else name.rsplit('_', 1)[0])
        first.setdefault(answer, (i, name))
    alternatives = [answer for answer in count if answer != greedy['answer'] and len(views[answer]) >= 2]
    if alternatives:
        best = min(alternatives, key=lambda answer: (-len(views[answer]), -count[answer], first[answer][0]))
        gate = first[best][1]
    else:
        gate = 'greedy'
    selected = {'greedy': 'greedy', 'jpeg3_vote': votes3['selected_name'],
                'seven_vote': votes7['selected_name'], 'cross_view_gate': gate}
    return {'roles': selected,
            'answers': {method: candidates[role]['answer'] for method, role in selected.items()},
            'view_counts': {key: sorted(value) for key, value in views.items()},
            'vote_counts': dict(count), 'gate_overrode_greedy': gate != 'greedy'}


def checked_replay(a):
    if a.count != 400 or a.shard_count != 8:
        raise ValueError('Only the complete audited 400-item eight-shard run is supported')
    if sha256_file(a.inference) != EXPECTED_INFERENCE or sha256_file(a.subset_manifest) != EXPECTED_MANIFEST:
        raise ValueError('Unexpected frozen data or manifest')
    samples, meta = load_rule_fresh(a.inference, a.subset_manifest, EXPECTED_MANIFEST,
                                    a.excluded_inference, 400)
    verify_weights(a.model_path, a.weight_manifest)
    audit, rows = audit_shards(a.source, samples, 400, 8)
    cfg = audit['common_config']
    expected = {'input_sha256': EXPECTED_INFERENCE, 'subset_manifest_sha256': EXPECTED_MANIFEST,
                'source_fingerprint': EXPECTED_SOURCE, 'stack_id': EXPECTED_STACK,
                'model': MODEL, 'model_revision': MODEL_REVISION, 'seed': 0,
                'weight_manifest_sha256': sha256_file(a.weight_manifest)}
    if audit['status'] != 'passed' or audit['labels_read'] is not False or any(cfg.get(k) != v for k,v in expected.items()):
        raise ValueError('Audit or frozen source/model identity mismatch')
    if [str(r['sample_id']) for r in rows] != [str(i) for i in meta['selected_ids']]:
        raise ValueError('Ordered IDs differ')
    for i in range(400):
        path = a.source / f'shard-{i%8:03d}-of-008' / f'row-{i:06d}.json'
        if sha256_file(path) != audit['row_sha256'].get(str(i)):
            raise ValueError('Source row changed after audit')
    records = [{'sample_index': i, 'sample_id': row['sample_id'], **selections(row['candidates'])}
               for i, row in enumerate(rows)]
    logical = {}
    for name, pool in (('greedy', SEVEN[:1]), ('jpeg3', JPEG), ('seven', SEVEN)):
        logical[name] = {k: sum(row['candidates'][n]['response'][k] for row in rows for n in pool)
                         for k in ('prompt_tokens', 'completion_tokens', 'latency_seconds')}
    result = {'protocol': VERSION, 'count': 400, 'labels_read': False, 'model_calls': 0,
              'source_fingerprint': EXPECTED_SOURCE, 'input_sha256': EXPECTED_INFERENCE,
              'source_row_sha256': audit['row_sha256'], 'logical_candidate_costs': logical,
              'physical_original_run_cost': audit['physical_stored_unique_requests'],
              'note': 'Seven-vote and gate share the same seven recorded candidates; greedy and JPEG3 have smaller budgets. '
                      'The original nine-request run generated both redundant PNG and photometric views.',
              'records': records}
    return result, rows, meta


def score_records(records, rows, targets, evaluator):
    if not records or len(records) != len(rows) or len(rows) != len(targets):
        raise ValueError('Paired lengths differ')
    scores = {m: [] for m in METHODS}
    oracle7, oracle9 = [], []
    for i, (record, row, target) in enumerate(zip(records, rows, targets)):
        if record['sample_index'] != i or record['sample_id'] != row['sample_id']:
            raise ValueError('Record order differs')
        c = row['candidates']
        for method in METHODS:
            scores[method].append(score_one(evaluator, c[record['roles'][method]]['raw_answer'], target))
        def best(pool):
            valid = [score_one(evaluator, c[name]['raw_answer'], target) for name in pool if c[name]['format_ok']]
            return max(valid) if valid else score_one(evaluator, c['greedy']['raw_answer'], target)
        oracle7.append(best(SEVEN)); oracle9.append(best(NINE))
    pairs = {'gate_minus_seven_vote': ('seven_vote', 'cross_view_gate'),
             'gate_minus_greedy': ('greedy', 'cross_view_gate'),
             'seven_vote_minus_greedy': ('greedy', 'seven_vote'),
             'seven_vote_minus_jpeg3': ('jpeg3_vote', 'seven_vote')}
    comparisons = {}
    for key, (old, new) in pairs.items():
        delta = [y-x for x,y in zip(scores[old], scores[new])]
        comparisons[key] = {**contrast(delta), 'improved_items': sum(x>1e-12 for x in delta),
                            'worsened_items': sum(x < -1e-12 for x in delta)}
    return {'means': {k: sum(v)/len(v) for k,v in scores.items()}, 'comparisons': comparisons,
            'gate_override_count': sum(r['gate_overrode_greedy'] for r in records),
            'oracle_upper_bound_label_dependent_not_deployable': {
                'seven_mean': sum(oracle7)/len(oracle7), 'nine_mean': sum(oracle9)/len(oracle9),
                'seven_better_than_greedy': sum(o > g+1e-12 for o,g in zip(oracle7,scores['greedy'])),
                'nine_better_than_greedy': sum(o > g+1e-12 for o,g in zip(oracle9,scores['greedy']))}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('select', 'score'))
    for name in ('source', 'inference', 'subset-manifest', 'model-path', 'weight-manifest', 'selection'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--excluded-inference', type=Path, action='append', required=True)
    p.add_argument('--count', type=int, default=400); p.add_argument('--shard-count', type=int, default=8)
    p.add_argument('--labels', type=Path); p.add_argument('--mmf-evaluator', type=Path); p.add_argument('--score-output', type=Path)
    a = p.parse_args()
    if a.stage == 'select' and (a.labels or a.mmf_evaluator or a.score_output):
        raise ValueError('Label/evaluator/score arguments forbidden during selection')
    if a.stage == 'select' and a.selection.exists(): raise FileExistsError(a.selection)
    if a.stage == 'score' and (not a.labels or not a.mmf_evaluator or not a.score_output):
        raise ValueError('Scoring needs isolated labels, evaluator and output')
    if a.stage == 'score' and a.score_output.exists(): raise FileExistsError(a.score_output)
    result, rows, meta = checked_replay(a)
    if a.stage == 'select':
        a.selection.parent.mkdir(parents=True, exist_ok=True)
        with a.selection.open('x', encoding='utf-8') as f: json.dump(result, f, ensure_ascii=False, indent=2); f.write('\n')
        print(json.dumps({'status':'passed', 'count':400, 'labels_read':False, 'model_calls':0}))
        return
    if json.loads(a.selection.read_text()) != result:
        raise ValueError('Selection or its source changed since label-free replay')
    evaluator = load_evaluator(a.mmf_evaluator)
    raw = a.labels.read_bytes()  # First target access; both complete audits precede it.
    if hashlib.sha256(raw).hexdigest() != meta['labels_sha256']:
        raise ValueError('Isolated labels hash mismatch')
    labels = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if [str(x.get('id', '')) for x in labels] != [str(r['sample_id']) for r in rows]:
        raise ValueError('Labels and source IDs differ')
    targets = [_extract_answers(row, row.get('choices', row.get('options', []))) for row in labels]
    scores = score_records(result['records'], rows, targets, evaluator)
    payload = {'protocol':VERSION, 'n':400, 'selection_sha256':sha256_file(a.selection),
        'input_sha256':EXPECTED_INFERENCE, 'labels_sha256':meta['labels_sha256'],
        'upstream_revision':MMF_REVISION, 'upstream_sha256':MMF_SHA256,
        'results':scores, 'logical_candidate_costs':result['logical_candidate_costs'],
        'physical_original_run_cost':result['physical_original_run_cost'],
        'interpretation':'Post-hoc exploratory re-selection on already scored development data; '
             'seven-vote and cross-view gate use the same seven fixed candidates. '
             'Greedy and JPEG3 have smaller generation budgets. Oracle depends on labels and is not deployable. '
             'Multiple comparisons and potential fidelity violations preclude confirmation. '
             'Pinned Meta MMF; EvalAI parity unverified.'}
    a.score_output.parent.mkdir(parents=True, exist_ok=True)
    with a.score_output.open('x', encoding='utf-8') as f: json.dump(payload, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == '__main__': main()
