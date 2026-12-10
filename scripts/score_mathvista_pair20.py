#!/usr/bin/env python3
"""Offline MathVista integer scoring after both paired streams pass their audits."""
import argparse,ast,collections,hashlib,json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.multimodal.answers import extract_final_answer
from core.multimodal.tf_ttcl_direct_runner import ARMS,raw_final_answer
from scripts.audit_mathvista_pair import gate
from scripts.prepare_mathvista_freeform_smoke import SOURCE_SHA,sha

OFFICIAL_SHA='21762f6dbec098557a48dd70cbcb85d596a465726bebc9970c2f1049d55324f1'
OFFICIAL_REVISION='6d11ee18e98ee92e83763df7d6b1aad2e54c4de7'

def load_official_integer_functions(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=OFFICIAL_SHA:raise ValueError('Official scoring source hash mismatch')
    tree=ast.parse(raw,filename=str(path));wanted={'normalize_extracted_answer','safe_equal'}
    funcs=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in wanted]
    if {f.name for f in funcs}!=wanted or len(funcs)!=2:raise ValueError('Unexpected official scoring source')
    module=ast.Module(body=funcs,type_ignores=[]);namespace={'re':re};exec(compile(module,str(path),'exec'),namespace)
    return namespace['normalize_extracted_answer'],namespace['safe_equal']

def evaluate(root,data,source,evaluator_path):
    if (root/'exit-code').read_text().strip()!='0':raise ValueError('Both streams have not passed')
    input_manifest=json.loads((data/'manifest.json').read_text())
    count=input_manifest['count']
    audits=gate(root,data,count) # Never read answer values until both prediction streams pass audits.
    if input_manifest['source_sha256']!=SOURCE_SHA or sha(source)!=SOURCE_SHA:raise ValueError('Source hash mismatch')
    normalize,equal=load_official_integer_functions(evaluator_path)
    import pyarrow.parquet as pq
    requested_ids=input_manifest['ordered_ids']
    labels=pq.read_table(source,columns=['pid','answer'],filters=[('pid','in',requested_ids)]).to_pylist()
    targets={str(row['pid']):row['answer'] for row in labels}
    if len(targets)!=len(labels) or set(targets)!=set(requested_ids):raise ValueError('Target IDs do not match requested subset')
    results={};values={};statistics={}
    for name in ('top_half','cosine_0_5'):
        folder=root/name/'run';rows=[json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines() if line.strip()]
        values[name]={arm:[] for arm in ARMS};results[name]=[]
        for row in rows:
            target=targets[row['sample_id']];record={'sample_id':row['sample_id'],'arms':{}}
            if not isinstance(target,str):raise ValueError('Unexpected answer type')
            for arm in ARMS:
                raw=row['arms'][arm]['final_answer'];extraction=(raw_final_answer(raw) or extract_final_answer(raw)).strip()
                normalized=normalize(extraction,[],'free_form','integer',None)
                correct=bool(equal(normalized,target)) if normalized is not None else False
                values[name][arm].append(int(correct));record['arms'][arm]={'extraction':extraction,'normalized':normalized,'correct':correct,'raw_differs_from_extraction':raw.strip()!=extraction}
            results[name].append(record)
        calls=[json.loads(line) for line in (folder/'raw_calls.jsonl').read_text().splitlines() if line.strip()];response=[x['response'] for x in calls if 'response' in x]
        statistics[name]={'actual_calls':len(calls),'failed_calls':len(calls)-len(response),'input_tokens':sum(x['prompt_tokens'] for x in response),
                          'output_tokens':sum(x['completion_tokens'] for x in response),'call_latency_seconds':sum(x['latency_seconds'] for x in response),
                          'no_negative_full_selection':sum(not r['arms']['tf_ttcl_mm_direct']['negative_roles'] for r in rows),
                          'written_rules':dict(collections.Counter(x['kind'] for r in rows for x in r['written_rules'])),
                          'unparsed':{a:sum(x['arms'][a]['normalized'] is None for x in results[name]) for a in ARMS},
                          'changed_by_extraction':{a:sum(x['arms'][a]['raw_differs_from_extraction'] for x in results[name]) for a in ARMS}}
    mean={n:{a:sum(v)/len(v) for a,v in arms.items()} for n,arms in values.items()}
    delta={a:sum(x-y for x,y in zip(values['cosine_0_5'][a],values['top_half'][a]))/count for a in ARMS}
    return {'status':'exploratory_after_both_label_free_audits','samples_per_stream':count,'mean_accuracy':mean,
            'paired_delta_cosine_minus_top_half':delta,'statistics':statistics,'audits':audits,
            'official_revision':OFFICIAL_REVISION,'official_scoring_source_sha256':OFFICIAL_SHA,'source_sha256':SOURCE_SHA,
            'scoring_protocol':'Existing deterministic boxed or final-line extraction, then official integer normalization and exact comparison. Unparseable responses counted wrong.',
            'limitations':'No GPT-based official answer extractor was used; this is not an official leaderboard result. Exploratory integer free-form subset; testmini labels were previously loaded in memory by an earlier offline scorer.',
            'per_sample':results}

def main():
    p=argparse.ArgumentParser()
    for name in ('root','data','source','evaluator','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=evaluate(a.root,a.data,a.source,a.evaluator)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('per_sample','audits')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
