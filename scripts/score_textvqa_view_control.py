#!/usr/bin/env python3
"""Score audited fixed-question TextVQA image controls, never the smoke run.

The selected candidate's original extracted answer is the primary prediction;
the historically normalized answer is reported separately for diagnosis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.datasets import _extract_answers
from core.multimodal.textvqa_view_control import ARMS
from scripts.audit_textvqa_view_control import audit_shards
from scripts.compare_textvqa_format_memory import contrast
from scripts.create_label_isolated_subset import sha256_file
from scripts.rescore_textvqa_mmf import load_evaluator, score_one, MMF_REVISION, MMF_SHA256
from scripts.run_hygon_scienceqa_parallel import verify_weights
from scripts.run_hygon_tf_ttcl_direct import MODEL_REVISION
from scripts.run_hygon_textvqa_rule_control_online import load_rule_fresh

INPUT_SHA = 'e2a66a58040d117248024bfa06ebb489b3513261551d53dd9768269649dbcf1e'
MANIFEST_SHA = 'bdcda110fe725732fa4072ab4cc87b067d6d93c7c3696bdb354510adbdcb01fd'
MODEL = 'Qwen/Qwen2.5-VL-7B-Instruct'


def score_records(rows, targets, evaluator):
    if not rows or len(rows) != len(targets):
        raise ValueError('Unequal or empty paired inputs')
    conditions = ('greedy', *ARMS)
    choices = {key: [] for key in conditions}
    fallbacks = {key: 0 for key in ARMS}
    for index, row in enumerate(rows):
        if row.get('sample_index') != index or row.get('labels_read') is not False:
            raise ValueError('Rows not ordered or not label-free')
        candidates = row['candidates']
        choices['greedy'].append(candidates['greedy'])
        for arm in ARMS:
            selected = row['arms'][arm]
            names = selected['candidate_names']
            if selected['selected_name'] not in names or len(names) != 3:
                raise ValueError('Invalid selected candidate')
            call = candidates[selected['selected_name']]
            if call['answer'] != selected['answer']:
                raise ValueError('Vote and selected candidate answers differ')
            choices[arm].append(call)
            fallbacks[arm] += not any(candidates[name]['format_ok'] for name in names)
    scores, metrics = {}, {}
    for mode, answer_key in (('raw_extracted', 'raw_answer'), ('recorded_normalized', 'answer')):
        scores[mode], metrics[mode] = {}, {}
        for name in conditions:
            calls = choices[name]
            vals = [score_one(evaluator, c[answer_key], target) for c, target in zip(calls, targets)]
            scores[mode][name] = vals
            metrics[mode][name] = {'mean': sum(vals) / len(vals),
                'selected_format_ok_rate': sum(c['format_ok'] for c in calls) / len(calls),
                'mean_answer_words': sum(len(c[answer_key].split()) for c in calls) / len(calls),
                'all_candidates_invalid_fallbacks': fallbacks.get(name, 0)}
    pairs = {'jpeg_minus_greedy': ('greedy', 'jpeg'), 'png_minus_jpeg': ('jpeg', 'png'),
             'unsharp_minus_png': ('png', 'unsharp'), 'contrast_minus_png': ('png', 'contrast'),
             'mixed_minus_jpeg': ('jpeg', 'mixed')}
    comparisons = {}
    for mode, groups in scores.items():
        comparisons[mode] = {}
        for key, (old, new) in pairs.items():
            difference = [b-a for a,b in zip(groups[old], groups[new])]
            comparisons[mode][key] = {**contrast(difference),
                'improved_items': sum(d > 1e-12 for d in difference),
                'worsened_items': sum(d < -1e-12 for d in difference),
                'unchanged_items': sum(abs(d) <= 1e-12 for d in difference)}
    return metrics, comparisons


def score(a, samples, data, evaluator, *, audit_fn=audit_shards, expected_fingerprint):
    if a.count != 400 or len(samples) != 400:
        raise ValueError('Only the complete 400-item run may be scored; smoke stays unscored')
    if data.get('inference_sha256') != INPUT_SHA or sha256_file(a.inference) != INPUT_SHA:
        raise ValueError('Wrong frozen inference data')
    if sha256_file(a.subset_manifest) != MANIFEST_SHA or a.subset_manifest_sha256 != MANIFEST_SHA:
        raise ValueError('Wrong frozen subset manifest')
    report, rows = audit_fn(a.output_root, samples, 400, a.shard_count)
    cfg = report.get('common_config', {})
    if (report.get('status'), report.get('count'), report.get('labels_read'), report.get('memory_enabled')) != ('passed', 400, False, False):
        raise ValueError('Label-free audit did not pass')
    if (cfg.get('input_sha256'), cfg.get('subset_manifest_sha256'), cfg.get('model'), cfg.get('model_revision'),
        cfg.get('source_fingerprint'), cfg.get('weight_manifest_sha256'), cfg.get('stack_id'),
        cfg.get('seed'), cfg.get('shard_count')) != (
            INPUT_SHA, MANIFEST_SHA, MODEL, MODEL_REVISION, expected_fingerprint,
            sha256_file(a.weight_manifest), a.stack_id, a.seed, a.shard_count):
        raise ValueError('Recorded source, model, weight, seed or stack identity mismatch')
    ids = [str(row['sample_id']) for row in rows]
    if ids != [str(i) for i in data.get('selected_ids', [])] or len(set(ids)) != 400:
        raise ValueError('Audited IDs differ from frozen ordered selection')
    # Verify committed rows again after the audit and before opening labels.
    for i in range(400):
        path = a.output_root / f'shard-{i % a.shard_count:03d}-of-{a.shard_count:03d}' / f'row-{i:06d}.json'
        if report['row_sha256'].get(str(i)) != sha256_file(path):
            raise ValueError('A committed row changed after audit')
    raw = a.labels.read_bytes()
    if hashlib.sha256(raw).hexdigest() != data['labels_sha256']:
        raise ValueError('Isolated labels SHA mismatch')
    labels = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(labels) != 400 or [str(x.get('id', '')) for x in labels] != ids:
        raise ValueError('Labels differ from frozen IDs')
    targets = [_extract_answers(row, row.get('choices', row.get('options', []))) for row in labels]
    metrics, comparisons = score_records(rows, targets, evaluator)
    greedy_cost = {key: sum(row['candidates']['greedy']['response'][key] for row in rows)
                   for key in ('prompt_tokens', 'completion_tokens', 'latency_seconds')}
    costs = {'greedy': greedy_cost, **report['logical_per_arm']}
    budget = {}
    for arm in ('png', 'unsharp', 'contrast', 'mixed'):
        base = sum(costs['jpeg'][k] for k in ('prompt_tokens', 'completion_tokens'))
        amount = sum(costs[arm][k] for k in ('prompt_tokens', 'completion_tokens'))
        budget[f'{arm}_vs_jpeg'] = {'ratio': amount / base if base else None,
                                   'within_5_percent': abs(amount-base) <= .05*base if base else False}
    return {'protocol': 'textvqa_view_control_v1', 'n': 400, 'metrics': metrics,
            'comparisons': comparisons, 'cost_logical_per_arm': costs,
            'cost_physical_stored_unique': report['physical_stored_unique_requests'],
            'cost_matching': budget, 'audit': report, 'input_sha256': INPUT_SHA,
            'labels_sha256': data['labels_sha256'], 'upstream_revision': MMF_REVISION,
            'upstream_sha256': MMF_SHA256,
            'note': 'Post-hoc exploratory development experiment on a previously scored stream; '
                    'voting uses normalized answers while primary scoring uses the selected raw extraction. '
                    'same-vote token costs are logical and share requests. Physical totals exclude '
                    'failed attempts without a stored response. Pinned MMF evaluator; EvalAI server '
                    'parity unverified. Equal decoded RGB pixels do not establish model tensor equality.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('output-root', 'inference', 'subset-manifest', 'labels', 'model-path',
                 'weight-manifest', 'mmf-evaluator', 'score-output'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--subset-manifest-sha256', required=True)
    p.add_argument('--excluded-inference', type=Path, action='append', required=True)
    p.add_argument('--count', type=int, required=True)
    p.add_argument('--shard-count', type=int, required=True)
    p.add_argument('--stack-id', required=True)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if a.count != 400:
        raise ValueError('Smoke runs cannot be scored')
    if a.score_output.exists():
        raise FileExistsError(a.score_output)
    if not a.stack_id.strip() or not re.fullmatch(r'[0-9a-f]{64}', a.subset_manifest_sha256):
        raise ValueError('Missing immutable stack or manifest identity')
    samples, data = load_rule_fresh(a.inference, a.subset_manifest, a.subset_manifest_sha256,
                                    a.excluded_inference, 400)
    verify_weights(a.model_path, a.weight_manifest)
    from scripts.run_hygon_textvqa_view_control import view_source_fingerprint
    fingerprint = view_source_fingerprint(Path(__file__).resolve().parents[1])
    result = score(a, samples, data, load_evaluator(a.mmf_evaluator), expected_fingerprint=fingerprint)
    a.score_output.parent.mkdir(parents=True, exist_ok=True)
    with a.score_output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2); handle.write('\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
