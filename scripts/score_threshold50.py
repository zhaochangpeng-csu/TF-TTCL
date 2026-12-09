#!/usr/bin/env python3
"""Label-isolated, paired offline scoring for 50-sample threshold experiments."""
import argparse
import collections
import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer, normalize_answer
from core.multimodal.tf_ttcl_direct_runner import ARMS, raw_final_answer
from scripts.audit_mm_smoke import audit
from scripts.score_dev400 import load_mmf, sha, SCIENCE_LABEL_SHA256, MMF_SHA256

NAMES=('scienceqa_img_cosine_0_5','textvqa_top_half','textvqa_cosine_0_5')
FIELDS=('dataset','input_sha256','model','model_revision','embedding_revision','prompt_sha256','context_limit','seed','candidate_max_tokens','tutor_max_tokens','rule_max_tokens','rule_top_k_each','teacher_temperature','student_temperature','student_top_p','rewrite_mode','embedding_device','embedding_cpu_threads','embedding_dtype','code_sha256')

def gate(root):
    if (root/'exit-code').read_text().strip()!='0': raise ValueError('Predictions not all completed')
    rows={}; manifests={}; audits={}
    for name in NAMES:
        stream=root/name
        if (stream/'exit-code').read_text().strip()!='0': raise ValueError('Worker failed: '+name)
        run=stream/'run'; audits[name]=audit(run,50)
        m=json.loads((run/'manifest.json').read_text())
        if m.get('labels_read') is not False or m.get('embedding_device')!='cuda' or m.get('embedding_cpu_threads')!=4:
            raise ValueError('Invalid isolation or embedding configuration: '+name)
        expected='top_half' if name=='textvqa_top_half' else 'cosine_0_5'
        if m.get('open_partition')!=expected or m.get('open_similarity_threshold')!=(None if expected=='top_half' else 0.5):
            raise ValueError('Partition mismatch: '+name)
        rows[name]=[json.loads(s) for s in (run/'predictions.jsonl').read_text().splitlines()]
        manifests[name]=m
    a,b=manifests['textvqa_top_half'],manifests['textvqa_cosine_0_5']
    if any(a.get(k)!=b.get(k) for k in FIELDS) or a['ordered_ids']!=b['ordered_ids'] or a['image_hashes']!=b['image_hashes']:
        raise ValueError('TextVQA paired inputs or shared configuration differ')
    return rows,audits

def evaluate(a):
    rows,audits=gate(a.root) # No label file or label metadata opened before all streams pass.
    meta=json.loads(a.text_manifest.read_text())
    if sha(a.science_labels)!=SCIENCE_LABEL_SHA256 or sha(a.text_labels)!=meta['labels_sha256']:
        raise ValueError('Label hash mismatch')
    evaluator=load_mmf(a.mmf)
    labels={'scienceqa_img':[json.loads(s) for s in a.science_labels.read_text().splitlines()][:50],
            'textvqa':[json.loads(s) for s in a.text_labels.read_text().splitlines()][:50]}
    values={}; statistics={}
    for name in NAMES:
        ds='scienceqa_img' if name.startswith('scienceqa_img_') else 'textvqa'
        truth=labels[ds]
        if len(truth)!=50 or [str(t['id']) for t in truth]!=[r['sample_id'] for r in rows[name]]:
            raise ValueError('Label order mismatch: '+name)
        values[name]={arm:[] for arm in ARMS}
        for row,label in zip(rows[name],truth):
            for arm in ARMS:
                full=row['arms'][arm]['final_answer']; answer=raw_final_answer(full) or extract_final_answer(full)
                answer=re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}', r'\1',answer)
                if ds=='scienceqa_img':
                    idx=label['answer']
                    if not isinstance(idx,int) or not 0<=idx<len(label['choices']): raise ValueError('Unexpected ScienceQA label')
                    value=float(normalize_answer(answer,ds)==chr(97+idx))
                else:
                    ans=label['answers']
                    if len(ans)!=10 or any(not isinstance(x,str) for x in ans): raise ValueError('Expected ten TextVQA answers')
                    value=float(evaluator.eval_pred_list([{'pred_answer':answer,'gt_answers':ans}]))
                values[name][arm].append(value)
        raw=[json.loads(x) for x in (a.root/name/'run'/'raw_calls.jsonl').read_text().splitlines()]
        responses=[x['response'] for x in raw if 'response' in x]
        statistics[name]={
          'actual_calls':len(raw),'failed_calls':len(raw)-len(responses),
          'input_tokens':sum(x['prompt_tokens'] for x in responses),
          'output_tokens':sum(x['completion_tokens'] for x in responses),
          'call_latency_seconds':sum(x['latency_seconds'] for x in responses),
          'no_negative_full_selection':sum(not r['arms']['tf_ttcl_mm_direct']['negative_roles'] for r in rows[name]),
          'written_rules':dict(collections.Counter(rule['kind'] for r in rows[name] for rule in r['written_rules']))}
    means={name:{arm:sum(v)/len(v) for arm,v in arms.items()} for name,arms in values.items()}
    a1,a2=values['textvqa_top_half'],values['textvqa_cosine_0_5']
    delta={arm:sum(x-y for x,y in zip(a2[arm],a1[arm]))/50 for arm in ARMS}
    return {'status':'exploratory_after_all_predictions','samples_per_stream':50,'mean_score':means,
            'textvqa_paired_delta_threshold_minus_top_half':delta,'partition_statistics':statistics,
            'audits':audits,'mmf_sha256':MMF_SHA256,
            'textvqa_metric':'Pinned local MMF evaluator; official EvalAI agreement unverified'}

def main():
    p=argparse.ArgumentParser()
    for name in ('root','science-labels','text-labels','text-manifest','mmf','output'): p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    result=evaluate(a)
    with a.output.open('x',encoding='utf-8') as f: json.dump(result,f,ensure_ascii=False,indent=2); f.write('\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
