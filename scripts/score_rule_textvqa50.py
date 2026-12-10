#!/usr/bin/env python3
"""Score only after all seven label-free paired streams and audits complete."""
import argparse,collections,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer
from core.multimodal.rule_memory import load_frozen_threshold
from core.multimodal.tf_ttcl_direct_runner import ARMS,raw_final_answer
from scripts.audit_mm_smoke import audit as audit_direct
from scripts.audit_rule_memory import audit as audit_rules
from scripts.score_dev400 import load_mmf,sha,MMF_SHA256

NAMES=('textvqa_text_text','textvqa_text_image_text','textvqa_evidence_text','textvqa_evidence_image_text',
       'textvqa_ablate_threshold','textvqa_ablate_verifier','textvqa_baseline')
FIELDS=('dataset','input_sha256','model','model_revision','embedding_revision','prompt_sha256','context_limit','seed',
        'candidate_max_tokens','require_complete_candidates','tutor_max_tokens','rule_max_tokens','rule_top_k_each','teacher_temperature',
        'student_temperature','student_top_p','rewrite_mode','open_partition','embedding_device','embedding_dtype')

def gate(root: Path, splits: Path):
    if (root/'exit-code').read_text().strip()!='0':raise ValueError('Not all evaluation streams completed')
    manifest=json.loads((splits/'manifest.json').read_text());dev=manifest['splits']['calibration'];ev=manifest['splits']['evaluation']
    if manifest.get('labels_read') is not False or dev['count']!=50 or ev['count']!=50:raise ValueError('Invalid split manifest')
    for field in ('ids','image_ids','image_sha256'):
        if set(dev[field]) & set(ev[field]):raise ValueError('Development and evaluation overlap')
    results={};audits={};runs={}
    for name in NAMES:
        p=root/name
        if (p/'exit-code').read_text().strip()!='0':raise ValueError('Unsuccessful stream: '+name)
        run=p/'run';m=json.loads((run/'manifest.json').read_text());rows=[json.loads(s) for s in (run/'predictions.jsonl').read_text().splitlines()]
        audits[name]=audit_direct(run,50) if name=='textvqa_baseline' else audit_rules(run,50)
        if m['labels_read'] is not False or m['ordered_ids']!=ev['ids'] or [x[0] for x in m['image_hashes']]!=ev['image_sha256']:
            raise ValueError('Evaluation data changed: '+name)
        if m['input_sha256']!=ev['inference_sha256']:raise ValueError('Evaluation input hash differs')
        if name!='textvqa_baseline':
            if m['rule_phase']!='evaluation':raise ValueError('Unexpected experiment phase')
            if name.startswith('textvqa_ablate_'):
                tname='textvqa_text_image_text';expect_store='text';expect_query='image_text'
                flags=(name!='textvqa_ablate_threshold',name!='textvqa_ablate_verifier')
            else:
                tname=name; expect_store=m['rule_store'];expect_query=m['rule_query_mode'];flags=(True,True)
                if name!=f'textvqa_{expect_store}_{expect_query}':raise ValueError('Rule configuration does not match name')
            tf=root/'thresholds'/f'{tname}.json';threshold=load_frozen_threshold(tf)
            if sha(tf)!=m['rule_threshold_sha256'] or threshold.value!=m['rule_threshold'] or dict(threshold.identity)!=m['rule_threshold_identity']:
                raise ValueError('Frozen threshold or identity differs')
            threshold.require_disjoint(['textvqa:'+x for x in ev['ids']])
            if set(threshold.development_ids)!={'textvqa:'+x for x in dev['ids']}:raise ValueError('Threshold development split differs')
            if m['rule_store']!=expect_store or m['rule_query_mode']!=expect_query or (m['rule_use_threshold'],m['rule_use_verifier'])!=flags:
                raise ValueError('Incorrect ablation configuration')
        runs[name]=m;results[name]=rows
    baseline=runs['textvqa_baseline']
    if any(any(runs[name].get(key)!=baseline.get(key) for key in FIELDS) for name in NAMES if name!='textvqa_baseline'):
        raise ValueError('Paired model, input or prompt settings differ')
    reference=runs['textvqa_text_image_text']
    shared=('code_sha256','rule_embedding_revision','rule_embedding_code_revision','rule_embedding_dtype','rule_query_instruction','context_budget_margin')
    if any(any(runs[name].get(key)!=reference.get(key) for key in shared) for name in NAMES if name!='textvqa_baseline'):
        raise ValueError('Rule-source or multimodal embedding settings differ')
    return manifest,results,audits

def evaluate(a):
    manifest,rows,audits=gate(a.root,a.splits)  # No gold targets opened before this line completes.
    source_sha=sha(a.source)
    if source_sha!=manifest['expected_source_sha256']:raise ValueError('Pinned TextVQA source hash differs')
    import pyarrow.parquet as pq
    # Targets are read only after every stream has completed and passed the audit.
    table=pq.read_table(a.source,columns=['question_id','answers'])
    desired=set(manifest['splits']['evaluation']['ids']);truth={}
    for row in table.to_pylist():
        qid=str(row['question_id'])
        if qid in desired:
            if qid in truth:raise ValueError('Duplicate target ID')
            ans=row['answers']
            if len(ans)!=10 or any(not isinstance(x,str) for x in ans):raise ValueError('Expected ten TextVQA answers')
            truth[qid]=ans
    if set(truth)!=desired:raise ValueError('Missing evaluation targets')
    evaluator=load_mmf(a.mmf);values={};stats={}
    for name in NAMES:
        values[name]={arm:[] for arm in ARMS}
        raw=[json.loads(s) for s in (a.root/name/'run/raw_calls.jsonl').read_text().splitlines()];responses=[x['response'] for x in raw if 'response' in x]
        for row in rows[name]:
            for arm in ARMS:
                full=row['arms'][arm]['final_answer'];answer=raw_final_answer(full) or extract_final_answer(full)
                answer=re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}',r'\1',answer)
                values[name][arm].append(float(evaluator.eval_pred_list([{'pred_answer':answer,'gt_answers':truth[row['sample_id']]}])))
        stats[name]={'actual_calls':len(raw),'failed_calls':len(raw)-len(responses),
                     'input_tokens':sum(x['prompt_tokens'] for x in responses),
                     'output_tokens':sum(x['completion_tokens'] for x in responses),
                     'call_latency_seconds':sum(x['latency_seconds'] for x in responses)}
    means={name:{arm:sum(vals)/len(vals) for arm,vals in arms.items()} for name,arms in values.items()}
    reference=values['textvqa_baseline']['tf_ttcl_mm_direct'];ref_ablation=values['textvqa_text_image_text']['tf_ttcl_mm_direct']
    def contrast(x,y):
        diffs=[u-v for u,v in zip(x,y)]
        return {'mean_delta':sum(diffs)/len(diffs),'improved':sum(d>1e-12 for d in diffs),
                'worsened':sum(d< -1e-12 for d in diffs),'unchanged':sum(abs(d)<=1e-12 for d in diffs)}
    paired={name:contrast(values[name]['tf_ttcl_mm_direct'],reference) for name in NAMES if name!='textvqa_baseline'}
    ablation={name:contrast(values[name]['tf_ttcl_mm_direct'],ref_ablation) for name in ('textvqa_ablate_threshold','textvqa_ablate_verifier')}
    return {'status':'exploratory_after_all_predictions','n':50,'mean_score':means,'paired_full_vs_direct_baseline':paired,
            'paired_ablation_vs_text_image_text':ablation,'resource_statistics':stats,'audits':audits,
            'source_sha256':source_sha,'mmf_sha256':MMF_SHA256,
            'metric':'Pinned local MMF evaluator; official EvalAI agreement unverified'}

def main():
    p=argparse.ArgumentParser()
    for name in ('root','splits','source','mmf','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=evaluate(a)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
