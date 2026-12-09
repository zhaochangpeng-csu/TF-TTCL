#!/usr/bin/env python3
"""Offline paired scoring, gated on all six completed, audited label-free runs."""
import argparse
import collections
import json
import re
import sys
import tempfile
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer, normalize_answer
from core.multimodal.tf_ttcl_direct_runner import ARMS, raw_final_answer
from scripts.audit_mm_smoke import audit
from scripts.score_dev400 import load_mmf, sha, SCIENCE_LABEL_SHA256, MMF_SHA256

DATASETS = {'scienceqa_img': 'scienceqa', 'textvqa': 'textvqa'}
MODES = ('text', 'image', 'both')
FIELDS = ('input_sha256', 'model', 'model_revision', 'embedding_revision', 'prompt_sha256', 'context_limit', 'seed', 'candidate_max_tokens', 'tutor_max_tokens', 'rule_max_tokens', 'rule_top_k_each', 'teacher_temperature', 'student_temperature', 'student_top_p')

def audit_capped(stream, count):
    marker = json.loads((stream / 'stopped-at-100.json').read_text())
    if marker.get('reason') != 'user_requested_cap' or marker.get('target') != count:
        raise ValueError(f'Missing intentional stop marker: {stream}')
    if (stream / 'exit-code').read_text().strip() != '143':
        raise ValueError(f'Unexpected worker exit status: {stream}')
    source = stream / 'run'
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest.get('processed') != count or manifest.get('status') != 'running':
        raise ValueError(f'Invalid source manifest at requested cap: {stream}')
    rows = (source / 'predictions.jsonl').read_text().splitlines()
    if len(rows) != count:
        raise ValueError(f'Prediction count differs from cap: {stream}')
    # Project only the committed prefix into a temporary audit view. Never modify
    # the original 400-item manifest or claim the original run completed.
    with tempfile.TemporaryDirectory() as tmp:
        view = Path(tmp)
        projected = dict(manifest, status='completed', processed=count)
        (view / 'manifest.json').write_text(json.dumps(projected))
        shutil.copyfile(source / 'predictions.jsonl', view / 'predictions.jsonl')
        result = audit(view, count)
    return manifest, [json.loads(s) for s in rows], result

def gate(root, baseline):
    if not (root / 'exit-code').exists() or (baseline / 'exit-code').read_text().strip() != '0':
        raise ValueError('Wait for the intentionally stopped run and completed baseline')
    runs, audits = {}, {}
    for dataset, base_name in DATASETS.items():
        base = baseline / base_name
        audit(base, 400)
        base_manifest = json.loads((base / 'manifest.json').read_text())
        if base_manifest.get('labels_read') is not False:
            raise ValueError('Baseline labels were not isolated')
        runs[(dataset, 'baseline')] = [json.loads(s) for s in (base / 'predictions.jsonl').read_text().splitlines()][:100]
        for mode in MODES:
            stream = root / f'{dataset}_{mode}'
            m, rows, report = audit_capped(stream, 100)
            if m.get('labels_read') is not False or m.get('rewrite_mode') != mode:
                raise ValueError(f'Invalid mode or label isolation: {stream}')
            if any(m.get(f) != base_manifest.get(f) for f in FIELDS):
                raise ValueError(f'Configuration mismatch: {stream}')
            if m['ordered_ids'] != base_manifest['ordered_ids'] or m['image_hashes'] != base_manifest['image_hashes']:
                raise ValueError(f'Full planned sample pairing mismatch: {stream}')
            runs[(dataset, mode)] = rows
            audits[f'{dataset}_{mode}'] = report
    return runs, audits

def summarize_prefix(root, runs):
    summaries = {}
    for dataset in DATASETS:
        for mode in MODES:
            name = f'{dataset}_{mode}'
            rows = runs[(dataset, mode)]
            rewrites = [item for row in rows for item in row['rewrites']]
            attempts = [a for item in rewrites for a in item['attempts']]
            raw = [json.loads(s) for s in (root / name / 'run/raw_calls.jsonl').read_text().splitlines()]
            committed = [c for c in raw if c.get('sample_index', 100) < 100]
            responses = [c['response'] for c in committed if 'response' in c]
            summaries[name] = {'rewrites': len(rewrites), 'attempts': len(attempts),
                'fallback_reasons': dict(collections.Counter(x['fallback'] for x in rewrites)),
                'verification_results_per_attempt': {key: dict(collections.Counter(str(a[key]['unchanged']) for a in attempts if a[key])) for key in ('text_validation','image_validation')},
                'actual_calls_for_committed_prefix': len(committed), 'failed_calls': len(committed)-len(responses),
                'input_tokens': sum(x['prompt_tokens'] for x in responses),
                'output_tokens': sum(x['completion_tokens'] for x in responses),
                'call_latency_seconds': sum(x['latency_seconds'] for x in responses),
                'later_uncommitted_calls_excluded': len(raw)-len(committed),
                'joint_recombined_validation_performed': False}
    return summaries

def evaluate(a):
    # This gate must finish before any label file is opened, including hashing.
    runs, audits = gate(a.root, a.baseline)
    meta = json.loads(a.text_manifest.read_text())
    if sha(a.science_labels) != SCIENCE_LABEL_SHA256 or sha(a.text_labels) != meta['labels_sha256']:
        raise ValueError('Label hash mismatch')
    evaluator = load_mmf(a.mmf)
    labels = {'scienceqa_img': [json.loads(s) for s in a.science_labels.read_text().splitlines()],
              'textvqa': [json.loads(s) for s in a.text_labels.read_text().splitlines()]}
    result = {'status': 'exploratory_scored_after_all_predictions', 'n_per_stream': 100, 'prefix_of_planned_400': True, 'audits': audits,
              'textvqa_metric': 'Pinned local MMF evaluator; official EvalAI agreement unverified',
              'mmf_sha256': MMF_SHA256, 'rewrite_statistics': summarize_prefix(a.root, runs), 'datasets': {}}
    for dataset in DATASETS:
        truth = labels[dataset][:100]
        values = {}
        for mode in ('baseline',) + MODES:
            rows = runs[(dataset, mode)]
            if len(truth) != 100 or [str(x['id']) for x in truth] != [x['sample_id'] for x in rows]:
                raise ValueError(f'Label order mismatch: {dataset}/{mode}')
            values[mode] = {arm: [] for arm in ARMS}
            for row, target in zip(rows, truth):
                for arm in ARMS:
                    full = row['arms'][arm]['final_answer']
                    answer = raw_final_answer(full) or extract_final_answer(full)
                    answer = re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}', r'\1', answer)
                    if dataset == 'scienceqa_img':
                        idx = target['answer']
                        if not isinstance(idx, int) or not 0 <= idx < len(target['choices']):
                            raise ValueError('Unexpected ScienceQA label')
                        value = float(normalize_answer(answer, dataset) == chr(97 + idx))
                    else:
                        answers = target['answers']
                        if len(answers) != 10 or any(not isinstance(x, str) for x in answers):
                            raise ValueError('Expected ten TextVQA answers')
                        value = float(evaluator.eval_pred_list([{'pred_answer': answer, 'gt_answers': answers}]))
                    values[mode][arm].append(value)
        means = {mode: {arm: sum(v) / len(v) for arm, v in arms.items()} for mode, arms in values.items()}
        paired = {mode: {arm: sum(x-y for x,y in zip(values[mode][arm], values['baseline'][arm])) / 100 for arm in ARMS} for mode in MODES}
        result['datasets'][dataset] = {'mean_score': means, 'paired_delta_vs_baseline': paired,
            'labels_sha256': sha(a.science_labels if dataset == 'scienceqa_img' else a.text_labels)}
    return result

def main():
    p = argparse.ArgumentParser()
    for name in ('root', 'baseline', 'science-labels', 'text-labels', 'text-manifest', 'mmf', 'output'):
        p.add_argument('--' + name, required=True, type=Path)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    result = evaluate(a)
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False); f.write('\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))
if __name__ == '__main__': main()
