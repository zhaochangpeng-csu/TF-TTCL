#!/usr/bin/env python3
"""Audit completed paired MathVista streams without accessing any targets."""
import argparse, hashlib, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.schema import GenerationResponse
from core.multimodal.tf_ttcl_direct_selection import ScoredCandidate, select_open, select_open_fixed_threshold
from scripts.audit_mm_smoke import audit
from scripts.run_mm_direct import reject_labels
from scripts.score_threshold50 import FIELDS

ROLES=('teacher','student_1','student_2','student_3','student_4')
ARMS=('vote_no_rewrite','select_no_memory','tf_ttcl_mm_direct')
def validate_selection(part, partition):
    calls={}
    for call in part['calls']:
        role=call.get('role')
        if role in ROLES:
            if role in calls: raise ValueError('Duplicate candidate role')
            calls[role]=call
    if set(calls)!=set(ROLES): raise ValueError('Missing candidate role')
    candidates=[ScoredCandidate.from_response(role,calls[role]['normalized_answer'],GenerationResponse(**calls[role]['response'])) for role in ROLES]
    ranking=part['similarity_ranking']
    similarities=dict(ranking)
    if len(ranking)!=4 or set(similarities)!=set(ROLES[1:]): raise ValueError('Invalid similarity ranking')
    selected=(select_open if partition=='top_half' else select_open_fixed_threshold)(candidates,[similarities[x] for x in ROLES[1:]])
    expected={'positive_roles':list(selected.positive_roles),'negative_roles':list(selected.negative_roles),
              'positive_role':selected.positive.role,'negative_role':selected.negative.role if selected.negative else None,
              'reason':selected.reason,'positive_ppl':selected.positive.ppl,'negative_ppl':selected.negative.ppl if selected.negative else None,
              'similarity_ranking':[list(x) for x in selected.similarity_ranking]}
    for key,value in expected.items():
        if part.get(key)!=value: raise ValueError('Selection differs: '+key)

def gate(root, data, count=20):
    source=json.loads((data/'manifest.json').read_text()); raw=(data/'inference.jsonl').read_bytes()
    subsets={20:'first 20 integer free-form questions without unit or precision',50:'50 integer free-form questions disjoint from prior smoke'}
    if count not in subsets or source['labels_read'] is not False or source['count']!=count or source['subset']!=subsets[count] or hashlib.sha256(raw).hexdigest()!=source['inference_sha256']:
        raise ValueError('Invalid input manifest')
    for line in raw.splitlines(): reject_labels(json.loads(line))
    reference=None; streams={}; output={}
    for name in ('top_half','cosine_0_5'):
        folder=root/name
        if (folder/'exit-code').read_text().strip()!='0': raise ValueError('Worker failed: '+name)
        run=folder/'run'; report=audit(run,count); m=json.loads((run/'manifest.json').read_text())
        if m['labels_read'] is not False or m['dataset']!='mathvista_freeform' or m['open_partition']!=name or m['open_similarity_threshold']!=(0.5 if name=='cosine_0_5' else None): raise ValueError('Invalid partition or isolation')
        if m['candidate_max_tokens']!=1024 or m['require_complete_candidates'] is not True: raise ValueError('Invalid completion policy')
        if m['input_sha256']!=source['inference_sha256'] or m['ordered_ids']!=source['ordered_ids'] or [x[0] for x in m['image_hashes']]!=source['image_sha256']: raise ValueError('Input differs')
        config={k:m.get(k) for k in FIELDS}; config.update({k:m.get(k) for k in ('require_complete_candidates','ordered_ids','image_hashes')})
        if reference is None: reference=config
        elif config!=reference: raise ValueError('Paired configuration mismatch')
        rows=[json.loads(line) for line in (run/'predictions.jsonl').read_text().splitlines()]
        for row in rows:
            for arm in ARMS: validate_selection(row['arms'][arm],name)
            if not row['arms']['tf_ttcl_mm_direct']['negative_roles'] and any(r['kind']=='negative' for r in row['written_rules']): raise ValueError('Negative rule without negative candidates')
        streams[name]=rows; output[name]=report
    output['paired_greedy_different']=sum(a['arms']['greedy']['final_answer']!=b['arms']['greedy']['final_answer'] for a,b in zip(streams['top_half'],streams['cosine_0_5']))
    output['labels_read']=False
    return output

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('data',type=Path);p.add_argument('--count',type=int,choices=(20,50),default=20);a=p.parse_args()
    print(json.dumps(gate(a.root,a.data,a.count),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
