#!/usr/bin/env python3
"""Audit a completed label-free smoke stream without opening evaluation targets."""
from __future__ import annotations
import argparse
import json
import math
import re
from pathlib import Path

ARMS = ('greedy', 'vote_no_rewrite', 'select_no_memory', 'tf_ttcl_mm_direct')

def boxed_spans(text):
    spans = []
    for match in re.finditer(r'\\boxed\{', text):
        depth = 1
        for pos in range(match.end(), len(text)):
            if text[pos] == '{': depth += 1
            elif text[pos] == '}':
                depth -= 1
                if depth == 0:
                    if pos > match.end(): spans.append((match.start(), pos + 1))
                    break
    return spans

def audit(directory: Path, count: int = 20):
    manifest = json.loads((directory / 'manifest.json').read_text())
    rows = [json.loads(line) for line in (directory / 'predictions.jsonl').read_text().splitlines()]
    if manifest['status'] != 'completed' or len(rows) != count or manifest['processed'] != count:
        raise ValueError('Incomplete smoke stream')
    missing_box = []
    truncated_calls = []
    counts = {a: {'prompt_tokens': 0, 'completion_tokens': 0, 'call_latency_seconds': 0.0} for a in ARMS}
    for index, row in enumerate(rows):
        if row['sample_index'] != index or row['sample_id'] != manifest['ordered_ids'][index] or row['labels_read'] is not False:
            raise ValueError('Sample order or label boundary mismatch')
        if set(row['arms']) != set(ARMS): raise ValueError('Missing arm')
        for bucket in row['retrieved_rules'].values():
            if any(rule['sample_index'] >= index for rule in bucket):
                raise ValueError('Current or future rule was retrieved')
        if any(rule['sample_index'] != index for rule in row['written_rules']):
            raise ValueError('Incorrect rule source')
        for arm in ARMS:
            final = row['arms'][arm].get('final_answer', '')
            if manifest['dataset'] in ('textvqa','docvqa','mathvista_freeform'):
                role = 'teacher' if arm == 'greedy' else row['arms'][arm]['positive_role']
                selected = [call['response']['content'] for call in row['arms'][arm]['calls']
                            if call.get('role') == role]
                if len(selected) != 1 or not final.strip() or final != selected[0]:
                    raise ValueError('Open-task output differs from selected full response')
            elif (0, len(final)) not in boxed_spans(final):
                raise ValueError('Final answer is missing or not boxed')
            for call in row['arms'][arm]['calls']:
                response = call['response']
                usage = counts[arm]
                usage['prompt_tokens'] += response['prompt_tokens']
                usage['completion_tokens'] += response['completion_tokens']
                usage['call_latency_seconds'] += response['latency_seconds']
                if 'role' not in call: continue
                if manifest.get('require_complete_candidates') and response.get('finish_reason')!='stop':
                    raise ValueError('Incomplete candidate generation')
                values = response['logprobs']; n = response['completion_tokens']
                if n <= 0 or len(values) != n or any(not math.isfinite(v) or v > 0 for v in values):
                    raise ValueError('Missing or invalid generated-token logprob')
                if not math.isclose(call['ppl'], math.exp(-sum(values)/n), rel_tol=1e-9):
                    raise ValueError('PPL mismatch')
                expected = row['image_hashes']
                role = call['role']
                if manifest.get('rewrite_mode', 'baseline') != 'baseline' and arm in ('select_no_memory', 'tf_ttcl_mm_direct') and role.startswith('student_'):
                    expected = [row['rewrites'][int(role.split('_')[1])-1]['image_hash']]
                if call['image_hashes'] != expected:
                    raise ValueError('Candidate image differs from its recorded input')
                if not boxed_spans(response['content']):
                    missing_box.append({'index': index, 'arm': arm, 'role': call['role']})
                if response.get('finish_reason') == 'length':
                    truncated_calls.append({'index': index, 'arm': arm, 'role': call['role']})
    return {'samples': count, 'labels_read': False, 'raw_candidate_missing_box': missing_box,
            'truncated_candidate_calls': truncated_calls,
            'usage_per_arm_includes_shared_calls': counts}

def main():
    p = argparse.ArgumentParser(); p.add_argument('directory', type=Path); p.add_argument('--count', type=int, default=20)
    args = p.parse_args(); result = audit(args.directory, args.count)
    print(json.dumps(result, indent=2, ensure_ascii=False))
if __name__ == '__main__': main()
