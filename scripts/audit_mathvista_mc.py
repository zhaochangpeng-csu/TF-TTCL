#!/usr/bin/env python3
"""Recompute closed candidate partitions without opening answer labels."""
import argparse,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.multimodal.schema import GenerationResponse
from core.multimodal.answers import normalize_answer
from core.multimodal.tf_ttcl_direct_runner import raw_final_answer
from core.multimodal.tf_ttcl_direct_selection import ScoredCandidate,select_closed
from scripts.audit_mm_smoke import audit

ROLES=('teacher','student_1','student_2','student_3','student_4')
ARMS=('vote_no_rewrite','select_no_memory','tf_ttcl_mm_direct')
def validate_selection(part, choices=None):
    calls={}
    for call in part['calls']:
        role=call.get('role')
        if role in ROLES:
            if role in calls:raise ValueError('Duplicate candidate role')
            calls[role]=call
    if set(calls)!=set(ROLES):raise ValueError('Missing candidate role')
    if choices is not None:
        valid={chr(97+i) for i in range(len(choices))}
        for role,call in calls.items():
            raw=raw_final_answer(call['response']['content'])
            plain=re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}',r'\1',raw)
            normalized=normalize_answer(plain,'mathvista_mc',{'choices':choices}) if raw else ''
            if normalized not in valid:normalized='__unparsed_'+role+'__'
            if normalized!=call['normalized_answer']:raise ValueError('Candidate answer normalization mismatch')
    candidates=[ScoredCandidate.from_response(role,calls[role]['normalized_answer'],GenerationResponse(**calls[role]['response'])) for role in ROLES]
    result=select_closed(candidates)
    expected={'positive_roles':list(result.positive_roles),'negative_roles':list(result.negative_roles),
              'positive_role':result.positive.role,'negative_role':result.negative.role if result.negative else None,
              'positive_ppl':result.positive.ppl,'negative_ppl':result.negative.ppl if result.negative else None,'reason':result.reason}
    for key,value in expected.items():
        if part.get(key)!=value:raise ValueError('Closed selection differs: '+key)
    return result

def audit_closed(directory,count):
    result=audit(directory,count);m=json.loads((directory/'manifest.json').read_text())
    if m['dataset']!='mathvista_mc' or m['labels_read'] is not False:raise ValueError('Invalid dataset or label isolation')
    rows=[json.loads(x) for x in (directory/'predictions.jsonl').read_text().splitlines() if x.strip()];reasons={}
    for row in rows:
        for arm in ARMS:
            choice=validate_selection(row['arms'][arm],row['choices']);reasons[choice.reason]=reasons.get(choice.reason,0)+1
            if arm=='tf_ttcl_mm_direct':
                kinds={r['kind'] for r in row['written_rules']}
                if not choice.summarize_positive and 'positive' in kinds:raise ValueError('Unexpected positive rule')
                if not choice.summarize_negative and 'negative' in kinds:raise ValueError('Unexpected negative rule')
    result['selection_reasons_across_arms']=reasons
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--count',type=int,default=20);a=p.parse_args()
    print(json.dumps(audit_closed(a.directory,a.count),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
