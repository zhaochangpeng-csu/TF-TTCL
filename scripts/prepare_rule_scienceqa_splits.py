#!/usr/bin/env python3
"""Prepare disjoint ScienceQA train inputs with the answer field projected out."""
import argparse,hashlib,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_mm_direct import reject_labels

def sha(data: bytes)->str:return hashlib.sha256(data).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--images',type=Path,required=True)
    p.add_argument('--expected-source-sha256',required=True);p.add_argument('--exclude-inference',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--per-split',type=int,default=50);p.add_argument('--seed',type=int,default=20261210);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not 1<=a.per_split<=100:raise ValueError('Invalid split size')
    raw_source_sha=sha(a.source.read_bytes())
    if raw_source_sha!=a.expected_source_sha256:raise ValueError('ScienceQA source SHA mismatch')
    import pyarrow as pa
    import pyarrow.json as paj
    from PIL import Image
    # Only this explicit schema is returned by the JSON parser. The answer field is ignored.
    columns=['id','question','image','choices','question_type']
    schema=pa.schema([('id',pa.string()),('question',pa.string()),('image',pa.string()),
                      ('choices',pa.list_(pa.string())),('question_type',pa.string())])
    table=paj.read_json(a.source,parse_options=paj.ParseOptions(explicit_schema=schema,unexpected_field_behavior='ignore'))
    rows=table.to_pylist(); excluded_ids=set();excluded_hashes=set();excluded=[]
    for path in a.exclude_inference:
        raw=path.read_bytes();prior=[json.loads(x) for x in raw.splitlines() if x.strip()]
        for x in prior:
            reject_labels(x);excluded_ids.add(str(x['id']))
            if x.get('image'):
                image=a.images/Path(str(x['image'])).name
                if image.is_file():excluded_hashes.add(sha(image.read_bytes()))
        excluded.append({'path':str(path),'sha256':sha(raw),'rows':len(prior)})
    random.Random(a.seed).shuffle(rows);chosen=[];seen_ids=set();seen_hashes=set()
    for row in rows:
        reject_labels(row);qid=str(row['id']);question=row['question'];name=Path(str(row['image'])).name
        if not qid or qid in excluded_ids or qid in seen_ids or not question or not name or not row['choices']:continue
        image=a.images/name
        if not image.is_file():raise FileNotFoundError(image)
        content=image.read_bytes();digest=sha(content)
        if digest in excluded_hashes or digest in seen_hashes:continue
        with Image.open(image) as img:img.verify()
        seen_ids.add(qid);seen_hashes.add(digest)
        chosen.append(({'id':qid,'question':question,'image':name,'choices':row['choices'],
                        'question_type':row['question_type'] or 'multi_choice'},content,digest))
        if len(chosen)==2*a.per_split:break
    if len(chosen)!=2*a.per_split:raise ValueError('Not enough disjoint ScienceQA samples')
    a.output.mkdir(parents=True,exist_ok=False)
    manifest={'source_dataset':'ScienceQA image train canonical','source':str(a.source),'source_sha256':raw_source_sha,
              'source_projection':columns,'answer_values_extracted':False,'seed':a.seed,'excluded_inference':excluded,
              'excluded_image_hash_count':len(excluded_hashes),'splits':{}}
    for name,subset in [('calibration',chosen[:a.per_split]),('evaluation',chosen[a.per_split:])]:
        dest=a.output/name;images=dest/'images';images.mkdir(parents=True);output=[]
        for row,content,digest in subset:
            reject_labels(row);(images/row['image']).write_bytes(content);output.append(row)
        payload=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in output).encode();(dest/'inference.jsonl').write_bytes(payload)
        manifest['splits'][name]={'count':len(output),'ids':[x[0]['id'] for x in subset],
            'image_sha256':[x[2] for x in subset],'inference_sha256':sha(payload)}
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':'prepared','answer_values_extracted':False,'per_split':a.per_split,
                      'excluded_ids':len(excluded_ids),'excluded_image_hashes':len(excluded_hashes)}))
if __name__=='__main__':main()
