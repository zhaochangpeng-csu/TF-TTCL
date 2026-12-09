#!/usr/bin/env python3
"""Summarize logged model judgments, not ground truth semantic correctness."""
import collections
import json
import sys
from pathlib import Path
root=Path(sys.argv[1]); rows=[json.loads(x) for x in (root/'predictions.jsonl').read_text().splitlines()]
items=[x for row in rows for x in row['rewrites']]
count=int(sys.argv[2]) if len(sys.argv)>2 else 20
if len(rows)!=count or len(items)!=4*count: raise ValueError(f'Expected {count} samples and {4*count} rewrites')
attempts=[a for x in items for a in x['attempts']]
verdicts={}
for key in ('text_validation','image_validation'):
    counts=collections.Counter(str(a[key]['unchanged']) for a in attempts if a[key])
    verdicts[key]=dict(counts)
raw=[json.loads(x) for x in (root/'raw_calls.jsonl').read_text().splitlines()]
responses=[x['response'] for x in raw if 'response' in x]
print(json.dumps({'samples':len(rows),'rewrites':len(items),'attempts':len(attempts),
 'fallback_reasons':dict(collections.Counter(x['fallback'] for x in items)),
 'verification_results_per_attempt':verdicts,
 'recombined_joint_validation_performed':False,
 'interpretation':'Frozen VLM judgments; not proof of semantic preservation.',
 'actual_calls':len(raw),'failed_calls':len(raw)-len(responses),
 'input_tokens':sum(x['prompt_tokens'] for x in responses),
 'output_tokens':sum(x['completion_tokens'] for x in responses),
 'call_latency_seconds':sum(x['latency_seconds'] for x in responses)},ensure_ascii=False,indent=2))
