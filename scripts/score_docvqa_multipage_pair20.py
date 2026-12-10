#!/usr/bin/env python3
"""Offline-only DocVQA scoring after both 20-item streams pass label-free audit."""
import argparse, collections, hashlib, importlib.util, json, re, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer
from core.multimodal.tf_ttcl_direct_runner import ARMS, raw_final_answer
from scripts.audit_docvqa_multipage_pair import gate

EVALUATOR_SHA='3081f538386e76a79de27af30de18cee36a48188a0832c3e858359a11d404ea1'

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def short_answer(full):
    answer=raw_final_answer(full) or extract_final_answer(full)
    return re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}',r'\1',answer).strip()
def load_target_subset(path, ordered_ids):
    # The pinned exporter sorts keys (answers then id); decode only selected rows.
    expected=set(ordered_ids);result={}
    prefix=re.compile(r'^\s*\{\s*"id"\s*:\s*("(?:\\.|[^"\\])*")\s*,')
    suffix=re.compile(r',\s*"id"\s*:\s*("(?:\\.|[^"\\])*")\s*\}\s*$')
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():continue
            match=prefix.match(line) or suffix.search(line)
            if not match:raise ValueError('Unexpected target row layout')
            sample_id=str(json.loads(match.group(1)))
            if sample_id not in expected:continue
            row=json.loads(line)
            if sample_id in result:raise ValueError('Duplicate target ID')
            result[sample_id]=row['answers']
    if set(result)!=expected:raise ValueError('Target IDs do not match inputs')
    return result

def load_evaluator(path):
    if sha(path)!=EVALUATOR_SHA: raise ValueError('Official evaluator source differs from pinned revision')
    spec=importlib.util.spec_from_file_location('docvqa_pinned_evaluator',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.evaluate_docvqa_prediction

def evaluate(root,data,source_manifest,targets,evaluator_path):
    if (root/'exit-code').read_text().strip()!='0': raise ValueError('Both streams have not passed')
    audits=gate(root,data) # No target file or target metadata touched until both audits pass.
    evaluator=load_evaluator(evaluator_path)
    input_manifest=json.loads((data/'manifest.json').read_text())
    if sha(source_manifest)!=input_manifest['source_manifest_sha256']: raise ValueError('Source manifest hash mismatch')
    source=json.loads(source_manifest.read_text())
    if sha(targets)!=source['targets_sha256']: raise ValueError('Target hash mismatch')
    by_id=load_target_subset(targets,input_manifest['ordered_ids'])
    values={};stat={};details={}
    for name in ('top_half','cosine_0_5'):
        folder=root/name/'run';rows=[json.loads(x) for x in (folder/'predictions.jsonl').read_text().splitlines() if x.strip()]
        values[name]={arm:[] for arm in ARMS};details[name]=[]
        for row in rows:
            target=by_id[row['sample_id']];result={'sample_id':row['sample_id'],'arms':{}}
            for arm in ARMS:
                full=row['arms'][arm]['final_answer'];answer=short_answer(full)
                correct=False if not answer else bool(evaluator('FINAL ANSWER: '+answer,target)[0])
                values[name][arm].append(int(correct));result['arms'][arm]={'extracted_answer':answer,'correct':correct,'raw_contains_official_marker':'FINAL ANSWER:' in full}
            details[name].append(result)
        calls=[json.loads(x) for x in (folder/'raw_calls.jsonl').read_text().splitlines() if x.strip()]
        response=[x['response'] for x in calls if 'response' in x]
        stat[name]={'actual_calls':len(calls),'failed_calls':len(calls)-len(response),
                    'input_tokens':sum(x['prompt_tokens'] for x in response),'output_tokens':sum(x['completion_tokens'] for x in response),
                    'call_latency_seconds':sum(x['latency_seconds'] for x in response),
                    'no_negative_full_selection':sum(not r['arms']['tf_ttcl_mm_direct']['negative_roles'] for r in rows),
                    'written_rules':dict(collections.Counter(x['kind'] for r in rows for x in r['written_rules'])),
                    'empty_answers':{arm:sum(not r['arms'][arm]['extracted_answer'] for r in details[name]) for arm in ARMS},
                    'long_extractions_over_10_words':{arm:sum(len(r['arms'][arm]['extracted_answer'].split())>10 for r in details[name]) for arm in ARMS},
                    'raw_official_marker_count':{arm:sum(r['arms'][arm]['raw_contains_official_marker'] for r in details[name]) for arm in ARMS}}
    means={n:{a:sum(v)/len(v) for a,v in arms.items()} for n,arms in values.items()}
    delta={a:sum(x-y for x,y in zip(values['cosine_0_5'][a],values['top_half'][a]))/20 for a in ARMS}
    return {'status':'exploratory_offline_score_after_both_audits','samples_per_stream':20,'documents':input_manifest['documents'],
            'mean_accuracy':means,'paired_delta_cosine_minus_top_half':delta,'statistics':stat,'audits':audits,
            'official_evaluator_sha256':EVALUATOR_SHA,'target_sha256':source['targets_sha256'],
            'scoring_adapter':'Offline extract boxed answer or existing fallback, then prepend FINAL ANSWER: for pinned evaluator; raw model outputs unchanged.',
            'limitations':'Previously viewed context-filtered multi-page validation subset; not the full benchmark or an official leaderboard score. Extraction may be wrong.',
            'per_sample':details}

def main():
    p=argparse.ArgumentParser()
    for name in ('root','data','source-manifest','targets','evaluator','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=evaluate(a.root,a.data,a.source_manifest,a.targets,a.evaluator)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='per_sample'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
