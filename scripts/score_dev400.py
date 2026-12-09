#!/usr/bin/env python3
"""Score only fully completed, audited exploratory paired development streams."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer, normalize_answer
from core.multimodal.tf_ttcl_direct_runner import ARMS, raw_final_answer
from scripts.audit_mm_smoke import audit

MMF_SHA256 = 'e10a99e15c4658f8d0d83a05cc536c835922e701171fce0016718bec021b8c0a'
SCIENCE_LABEL_SHA256 = '009cff0b2f94a472311dfb6f112558bfecbb81477f11ae100c15de4c0c451fb7'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_mmf(path):
    if sha(path) != MMF_SHA256:
        raise ValueError('Pinned MMF evaluator hash mismatch')
    spec = importlib.util.spec_from_file_location('pinned_mmf', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TextVQAAccuracyEvaluator()

def evaluate(root, science_labels, text_labels, text_manifest, mmf_path):
    # All gates precede opening either label file.
    if (root / 'exit-code').read_text().strip() != '0':
        raise ValueError('Development inference has not completed successfully')
    audit(root / 'scienceqa', 400)
    audit(root / 'textvqa', 400)
    runs = {name: [json.loads(line) for line in (root / name / 'predictions.jsonl').read_text().splitlines()]
            for name in ('scienceqa', 'textvqa')}
    text_meta = json.loads(text_manifest.read_text())
    if sha(science_labels) != SCIENCE_LABEL_SHA256 or sha(text_labels) != text_meta['labels_sha256']:
        raise ValueError('Label hash mismatch')
    evaluator = load_mmf(mmf_path)
    targets = {name: [json.loads(line) for line in path.read_text().splitlines()]
               for name, path in [('scienceqa', science_labels), ('textvqa', text_labels)]}
    output = {'status': 'exploratory_scored_after_complete_inference', 'n': 400,
              'textvqa_metric': 'Pinned local MMF evaluator with deterministic answer extraction; agreement with official EvalAI unverified',
              'mmf_sha256': MMF_SHA256, 'datasets': {}}
    for name in ('scienceqa', 'textvqa'):
        rows, truth = runs[name], targets[name]
        if len(truth) != 400 or [str(x['id']) for x in truth] != [x['sample_id'] for x in rows]:
            raise ValueError('Labels do not match prediction order')
        values = {arm: [] for arm in ARMS}
        for row, label in zip(rows, truth):
            for arm in ARMS:
                full_output = row['arms'][arm]['final_answer']
                answer = raw_final_answer(full_output) or extract_final_answer(full_output)
                answer = re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}', r'\1', answer)
                if name == 'scienceqa':
                    target = label['answer']
                    if not isinstance(target, int) or not 0 <= target < len(label['choices']):
                        raise ValueError('Unexpected ScienceQA label')
                    value = float(normalize_answer(answer, 'scienceqa_img') == chr(97 + target))
                else:
                    answers = label['answers']
                    if len(answers) != 10 or any(not isinstance(a, str) for a in answers):
                        raise ValueError('Expected ten TextVQA answers')
                    value = float(evaluator.eval_pred_list([{'pred_answer': answer, 'gt_answers': answers}]))
                values[arm].append(value)
        means = {arm: sum(x) / len(x) for arm, x in values.items()}
        output['datasets'][name] = {'mean_score': means,
            'paired_delta_vs_select_no_memory': {arm: means[arm] - means['select_no_memory'] for arm in ARMS},
            'labels_sha256': sha(science_labels if name == 'scienceqa' else text_labels)}
    return output

def main():
    p = argparse.ArgumentParser()
    for name in ('root', 'science-labels', 'text-labels', 'text-manifest', 'mmf', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    result = evaluate(a.root, a.science_labels, a.text_labels, a.text_manifest, a.mmf)
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))
if __name__ == '__main__': main()
