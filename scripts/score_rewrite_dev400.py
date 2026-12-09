#!/usr/bin/env python3
"""Offline paired scoring, gated on all six completed, audited label-free runs."""
import argparse
import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer, normalize_answer
from core.multimodal.tf_ttcl_direct_runner import ARMS, raw_final_answer
from scripts.audit_mm_smoke import audit
from scripts.score_dev400 import load_mmf, sha, SCIENCE_LABEL_SHA256, MMF_SHA256

DATASETS = {'scienceqa_img': 'scienceqa', 'textvqa': 'textvqa'}
MODES = ('text', 'image', 'both')
FIELDS = ('input_sha256', 'model', 'model_revision', 'embedding_revision', 'prompt_sha256', 'context_limit', 'seed', 'candidate_max_tokens', 'tutor_max_tokens', 'rule_max_tokens', 'rule_top_k_each', 'teacher_temperature', 'student_temperature', 'student_top_p')

def gate(root, baseline):
    if (root / 'exit-code').read_text().strip() != '0' or (baseline / 'exit-code').read_text().strip() != '0':
        raise ValueError('Both complete parent runs are required')
    runs = {}
    for dataset, base_name in DATASETS.items():
        base = baseline / base_name
        audit(base, 400)
        base_manifest = json.loads((base / 'manifest.json').read_text())
        if base_manifest.get('labels_read') is not False:
            raise ValueError('Baseline labels were not isolated')
        runs[(dataset, 'baseline')] = [json.loads(s) for s in (base / 'predictions.jsonl').read_text().splitlines()]
        for mode in MODES:
            stream = root / f'{dataset}_{mode}'
            if (stream / 'exit-code').read_text().strip() != '0':
                raise ValueError(f'Incomplete stream: {stream}')
            p = stream / 'run'
            audit(p, 400)
            m = json.loads((p / 'manifest.json').read_text())
            if m.get('labels_read') is not False or m.get('rewrite_mode') != mode:
                raise ValueError(f'Invalid mode or label isolation: {stream}')
            if any(m.get(f) != base_manifest.get(f) for f in FIELDS):
                raise ValueError(f'Configuration mismatch: {stream}')
            if m['ordered_ids'] != base_manifest['ordered_ids'] or m['image_hashes'] != base_manifest['image_hashes']:
                raise ValueError(f'Full sample pairing mismatch: {stream}')
            runs[(dataset, mode)] = [json.loads(s) for s in (p / 'predictions.jsonl').read_text().splitlines()]
    return runs

def evaluate(a):
    # This gate must finish before any label file is opened, including hashing.
    runs = gate(a.root, a.baseline)
    meta = json.loads(a.text_manifest.read_text())
    if sha(a.science_labels) != SCIENCE_LABEL_SHA256 or sha(a.text_labels) != meta['labels_sha256']:
        raise ValueError('Label hash mismatch')
    evaluator = load_mmf(a.mmf)
    labels = {'scienceqa_img': [json.loads(s) for s in a.science_labels.read_text().splitlines()],
              'textvqa': [json.loads(s) for s in a.text_labels.read_text().splitlines()]}
    result = {'status': 'exploratory_scored_after_all_predictions', 'n_per_stream': 400,
              'textvqa_metric': 'Pinned local MMF evaluator; official EvalAI agreement unverified',
              'mmf_sha256': MMF_SHA256, 'datasets': {}}
    for dataset in DATASETS:
        truth = labels[dataset]
        values = {}
        for mode in ('baseline',) + MODES:
            rows = runs[(dataset, mode)]
            if len(truth) != 400 or [str(x['id']) for x in truth] != [x['sample_id'] for x in rows]:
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
        paired = {mode: {arm: sum(x-y for x,y in zip(values[mode][arm], values['baseline'][arm])) / 400 for arm in ARMS} for mode in MODES}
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
