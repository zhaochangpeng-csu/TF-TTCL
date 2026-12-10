#!/usr/bin/env python3
"""Score only after all seven label-free paired streams and audits complete."""
import argparse,collections,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer, normalize_answer
from core.multimodal.rule_memory import load_frozen_threshold
from core.multimodal.tf_ttcl_direct_runner import ARMS,raw_final_answer
from scripts.audit_mm_smoke import audit as audit_direct
from scripts.audit_rule_memory import audit as audit_rules
from scripts.score_dev400 import sha

NAMES=('scienceqa_img_text_text','scienceqa_img_text_image_text','scienceqa_img_evidence_text','scienceqa_img_evidence_image_text',
       'scienceqa_img_ablate_threshold','scienceqa_img_ablate_verifier','scienceqa_img_baseline')
FIELDS=('dataset','input_sha256','model','model_revision','embedding_revision','prompt_sha256','context_limit','seed',
        'candidate_max_tokens','require_complete_candidates','tutor_max_tokens','rule_max_tokens','rule_top_k_each','teacher_temperature',
        'student_temperature','student_top_p','rewrite_mode','open_partition','embedding_device','embedding_dtype')

def gate(root: Path, splits: Path, *, allow_recorded_empty_box: bool = False):
    overall=(root/'exit-code').read_text().strip()
    if overall!='0' and not (allow_recorded_empty_box and overall=='1'):
        raise ValueError('Not all evaluation streams completed')
    if allow_recorded_empty_box and overall!='1': raise ValueError('Expected the documented original audit failure')
    manifest=json.loads((splits/'manifest.json').read_text());dev=manifest['splits']['calibration'];ev=manifest['splits']['evaluation']
    if manifest.get('answer_values_extracted') is not False or dev['count']!=50 or ev['count']!=50:raise ValueError('Invalid split manifest')
    for field in ('ids','image_sha256'):
        if set(dev[field]) & set(ev[field]):raise ValueError('Development and evaluation overlap')
    results={};audits={};runs={}
    for name in NAMES:
        p=root/name
        code=(p/'exit-code').read_text().strip()
        recorded_failure=allow_recorded_empty_box and name=='scienceqa_img_ablate_verifier' and code=='1'
        if allow_recorded_empty_box and name=='scienceqa_img_ablate_verifier' and not recorded_failure:
            raise ValueError('Documented abstention failure is not present')
        if code!='0' and not recorded_failure:raise ValueError('Unsuccessful stream: '+name)
        if recorded_failure and 'ValueError: Closed answer missing box' not in (p/'worker.log').read_text():
            raise ValueError('Failure does not match the documented audit condition')
        run=p/'run';m=json.loads((run/'manifest.json').read_text());rows=[json.loads(s) for s in (run/'predictions.jsonl').read_text().splitlines()]
        audits[name]=(audit_direct(run,50) if name=='scienceqa_img_baseline' else
                      audit_rules(run,50,allow_empty_box_abstention=recorded_failure))
        if recorded_failure:
            abstentions=audits[name]['explicit_empty_box_abstentions']
            if len(abstentions)!=1 or abstentions[0]['arm']!='tf_ttcl_mm_direct':
                raise ValueError('Unexpected number or type of empty-box abstentions')
        if m['labels_read'] is not False or m['ordered_ids']!=ev['ids'] or [x[0] for x in m['image_hashes']]!=ev['image_sha256']:
            raise ValueError('Evaluation data changed: '+name)
        if m['input_sha256']!=ev['inference_sha256']:raise ValueError('Evaluation input hash differs')
        if name!='scienceqa_img_baseline':
            if m['rule_phase']!='evaluation':raise ValueError('Unexpected experiment phase')
            if name.startswith('scienceqa_img_ablate_'):
                tname='scienceqa_img_text_image_text';expect_store='text';expect_query='image_text'
                flags=(name!='scienceqa_img_ablate_threshold',name!='scienceqa_img_ablate_verifier')
            else:
                tname=name; expect_store=m['rule_store'];expect_query=m['rule_query_mode'];flags=(True,True)
                if name!=f'scienceqa_img_{expect_store}_{expect_query}':raise ValueError('Rule configuration does not match name')
            tf=root/'thresholds'/f'{tname}.json';threshold=load_frozen_threshold(tf)
            if sha(tf)!=m['rule_threshold_sha256'] or threshold.value!=m['rule_threshold'] or dict(threshold.identity)!=m['rule_threshold_identity']:
                raise ValueError('Frozen threshold or identity differs')
            threshold.require_disjoint(['scienceqa_img:'+x for x in ev['ids']])
            if set(threshold.development_ids)!={'scienceqa_img:'+x for x in dev['ids']}:raise ValueError('Threshold development split differs')
            if m['rule_store']!=expect_store or m['rule_query_mode']!=expect_query or (m['rule_use_threshold'],m['rule_use_verifier'])!=flags:
                raise ValueError('Incorrect ablation configuration')
        runs[name]=m;results[name]=rows
    baseline=runs['scienceqa_img_baseline']
    if any(any(runs[name].get(key)!=baseline.get(key) for key in FIELDS) for name in NAMES if name!='scienceqa_img_baseline'):
        raise ValueError('Paired model, input or prompt settings differ')
    reference=runs['scienceqa_img_text_image_text']
    shared=('code_sha256','rule_embedding_revision','rule_embedding_code_revision','rule_embedding_dtype','rule_query_instruction','context_budget_margin')
    if any(any(runs[name].get(key)!=reference.get(key) for key in shared) for name in NAMES if name!='scienceqa_img_baseline'):
        raise ValueError('Rule-source or multimodal embedding settings differ')
    return manifest,results,audits

def evaluate(a):
    allow=getattr(a,'allow_recorded_empty_box',False)
    manifest,rows,audits=gate(a.root,a.splits,allow_recorded_empty_box=allow)  # No targets opened before the gate.
    if allow:
        audits['scienceqa_img_ablate_verifier']['scoring_treatment']='Explicit empty boxed answer is counted as incorrect; original audit exit remains 1.'
    source_sha=sha(a.source)
    if source_sha!=manifest['source_sha256']:raise ValueError('Pinned ScienceQA source hash differs')
    import pyarrow as pa
    import pyarrow.json as paj
    # Project targets only after every stream has completed and passed its audit.
    schema=pa.schema([('id',pa.string()),('answer',pa.int64())])
    table=paj.read_json(a.source,parse_options=paj.ParseOptions(explicit_schema=schema,unexpected_field_behavior='ignore'))
    desired=set(manifest['splits']['evaluation']['ids']);truth={}
    for item in table.to_pylist():
        qid=str(item['id'])
        if qid in desired:
            if qid in truth:raise ValueError('Duplicate target ID')
            if type(item['answer']) is not int or not 0<=item['answer']<26:raise ValueError('Invalid ScienceQA target')
            truth[qid]=chr(97+item['answer'])
    if set(truth)!=desired:raise ValueError('Missing evaluation targets')
    inference=[json.loads(x) for x in (a.splits/'evaluation'/'inference.jsonl').read_text().splitlines()]
    choices={str(x['id']):x['choices'] for x in inference}
    if set(choices)!=desired or any(ord(truth[k])-97>=len(choices[k]) for k in desired):raise ValueError('Target outside choices')
    values={};stats={}
    for name in NAMES:
        values[name]={arm:[] for arm in ARMS}
        raw=[json.loads(s) for s in (a.root/name/'run/raw_calls.jsonl').read_text().splitlines()];responses=[x['response'] for x in raw if 'response' in x]
        for row in rows[name]:
            for arm in ARMS:
                full=row['arms'][arm]['final_answer'];answer=raw_final_answer(full) or extract_final_answer(full)
                answer=re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}',r'\1',answer)
                values[name][arm].append(float(normalize_answer(answer,'scienceqa_img')==truth[row['sample_id']]))
        stats[name]={'actual_calls':len(raw),'failed_calls':len(raw)-len(responses),
                     'input_tokens':sum(x['prompt_tokens'] for x in responses),
                     'output_tokens':sum(x['completion_tokens'] for x in responses),
                     'call_latency_seconds':sum(x['latency_seconds'] for x in responses)}
    means={name:{arm:sum(vals)/len(vals) for arm,vals in arms.items()} for name,arms in values.items()}
    reference=values['scienceqa_img_baseline']['tf_ttcl_mm_direct'];ref_ablation=values['scienceqa_img_text_image_text']['tf_ttcl_mm_direct']
    def contrast(x,y):
        diffs=[u-v for u,v in zip(x,y)]
        return {'mean_delta':sum(diffs)/len(diffs),'improved':sum(d>1e-12 for d in diffs),
                'worsened':sum(d< -1e-12 for d in diffs),'unchanged':sum(abs(d)<=1e-12 for d in diffs)}
    paired={name:contrast(values[name]['tf_ttcl_mm_direct'],reference) for name in NAMES if name!='scienceqa_img_baseline'}
    ablation={name:contrast(values[name]['tf_ttcl_mm_direct'],ref_ablation) for name in ('scienceqa_img_ablate_threshold','scienceqa_img_ablate_verifier')}
    return {'status':('exploratory_with_documented_empty_box_abstention' if allow else 'exploratory_after_all_predictions'),'n':50,'mean_score':means,'paired_full_vs_direct_baseline':paired,
            'paired_ablation_vs_text_image_text':ablation,'resource_statistics':stats,'audits':audits,
            'source_sha256':source_sha,'metric':'Exact ScienceQA option-letter accuracy after boxed-answer extraction'}

def main():
    p=argparse.ArgumentParser()
    for name in ('root','splits','source','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--allow-recorded-empty-box',action='store_true',help='Accept the documented model abstention as incorrect without altering predictions')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=evaluate(a)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
