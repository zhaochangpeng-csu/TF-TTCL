#!/usr/bin/env python3
"""Offline scoring for completed, audited MathVista multiple-choice exploration."""
import argparse,collections,hashlib,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.multimodal.tf_ttcl_direct_runner import ARMS,raw_final_answer
from scripts.audit_mathvista_mc import audit_closed
from scripts.prepare_mathvista_freeform_smoke import SOURCE_SHA,sha
from scripts.run_mm_direct import reject_labels
from scripts.score_mathvista_pair20 import load_official_integer_functions,OFFICIAL_REVISION,OFFICIAL_SHA

def evaluate(root,data,source,official):
    if (root/'exit-code').read_text().strip()!='0':raise ValueError('Inference is not successfully completed')
    audit=audit_closed(root/'run',50)
    manifest=json.loads((data/'manifest.json').read_text());run=json.loads((root/'run/manifest.json').read_text());raw=(data/'inference.jsonl').read_bytes()
    if manifest['count']!=50 or manifest['labels_read'] is not False or hashlib.sha256(raw).hexdigest()!=manifest['inference_sha256'] or run['input_sha256']!=manifest['inference_sha256'] or run['ordered_ids']!=manifest['ordered_ids'] or [x[0] for x in run['image_hashes']]!=manifest['image_sha256']:raise ValueError('Input provenance mismatch')
    inputs=[json.loads(line) for line in raw.splitlines()]
    for row in inputs:reject_labels(row)
    if manifest['source_sha256']!=SOURCE_SHA or sha(source)!=SOURCE_SHA:raise ValueError('Source hash mismatch')
    normalize,equal=load_official_integer_functions(official)
    # No answer data are queried before completed inference and all checks above.
    import pyarrow.parquet as pq
    labels=pq.read_table(source,columns=['pid','answer'],filters=[('pid','in',manifest['ordered_ids'])]).to_pylist()
    targets={str(x['pid']):x['answer'] for x in labels}
    if len(targets)!=len(labels) or set(targets)!=set(manifest['ordered_ids']):raise ValueError('Targets do not match inputs')
    rows=[json.loads(x) for x in (root/'run/predictions.jsonl').read_text().splitlines() if x.strip()];values={a:[] for a in ARMS};details=[]
    for row,inp in zip(rows,inputs):
        if row['sample_id']!=inp['id'] or row['choices']!=inp['choices']:raise ValueError('Sample mismatch')
        target=targets[row['sample_id']];entry={'sample_id':row['sample_id'],'arms':{}}
        if not isinstance(target,str):raise ValueError('Unexpected target type')
        for arm in ARMS:
            full=row['arms'][arm]['final_answer'];letter=re.sub(r'\\(?:text|mathrm)\{([^{}]*)\}',r'\1',raw_final_answer(full)).strip().upper();allowed=[chr(65+i) for i in range(len(inp['choices']))]
            # Do not use the official scorer's fuzzy fallback for missing or malformed output.
            prediction=normalize(letter,inp['choices'],'multi_choice','text',None) if letter in allowed else None
            correct=bool(equal(prediction,target)) if prediction is not None else False
            values[arm].append(int(correct));entry['arms'][arm]={'extracted_option':letter,'normalized':prediction,'correct':correct}
        details.append(entry)
    calls=[json.loads(x) for x in (root/'run/raw_calls.jsonl').read_text().splitlines() if x.strip()];responses=[x['response'] for x in calls if 'response' in x]
    means={a:sum(v)/len(v) for a,v in values.items()};base=values['tf_ttcl_mm_direct']
    comparisons={a:{'improved_vs_full':sum(x>y for x,y in zip(v,base)),'worse_vs_full':sum(x<y for x,y in zip(v,base))} for a,v in values.items()}
    stats={'actual_calls':len(calls),'failed_calls':len(calls)-len(responses),'input_tokens':sum(x['prompt_tokens'] for x in responses),
           'output_tokens':sum(x['completion_tokens'] for x in responses),'call_latency_seconds':sum(x['latency_seconds'] for x in responses),
           'written_rules':dict(collections.Counter(x['kind'] for row in rows for x in row['written_rules'])),
           'unparsed':{a:sum(x['arms'][a]['normalized'] is None for x in details) for a in ARMS}}
    return {'status':'exploratory_after_label_free_audit','samples':50,'mean_accuracy':means,'paired_compared_to_full':comparisons,
            'statistics':stats,'audit':audit,'official_revision':OFFICIAL_REVISION,'official_scoring_source_sha256':OFFICIAL_SHA,
            'protocol':'Boxed option letter mapped by official normalization; malformed option counted wrong without fuzzy matching.',
            'limitations':'Exploratory 2-5 option subset; testmini labels were previously loaded in memory by an earlier scorer. Official GPT extractor not used.',
            'per_sample':details}

def main():
    p=argparse.ArgumentParser()
    for name in ('root','data','source','official','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=evaluate(a.root,a.data,a.source,a.official)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_sample','audit')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
