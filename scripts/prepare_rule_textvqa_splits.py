#!/usr/bin/env python3
"""Prepare disjoint unlabelled TextVQA train inputs by parquet column projection."""
import argparse,hashlib,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_mm_direct import reject_labels

def digest(data: bytes) -> str:return hashlib.sha256(data).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--parquet',type=Path,required=True);p.add_argument('--expected-source-sha256',required=True)
    p.add_argument('--exclude-inference',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-verification-dir',type=Path,required=True)
    p.add_argument('--exclude-image-root',type=Path,action='append',default=[])
    p.add_argument('--exclude-id-manifest',type=Path,action='append',default=[])
    p.add_argument('--per-split',type=int,default=50);p.add_argument('--seed',type=int,default=20261210);a=p.parse_args()
    if len(a.expected_source_sha256)!=64 or any(c not in '0123456789abcdef' for c in a.expected_source_sha256): raise ValueError('Expected source SHA is required')
    if not 1<=a.per_split<=100: raise ValueError('Invalid split size')
    if ((a.source_verification_dir/'exit-code').read_text().strip()!='0'
        or (a.source_verification_dir/'expected-sha256.txt').read_text().strip()!=a.expected_source_sha256
        or str(a.parquet)+': OK' not in (a.source_verification_dir/'download.log').read_text()):
        raise ValueError('Download SHA verification evidence is missing')
    from PIL import Image
    import pyarrow.parquet as pq
    excluded_ids=set();excluded_images=set();excluded=[]
    for path in a.exclude_inference:
        raw=path.read_bytes();rows=[json.loads(x) for x in raw.splitlines() if x.strip()]
        for row in rows:
            reject_labels(row);excluded_ids.add(str(row['id']))
            image=row.get('image_id') or Path(str(row['image'])).stem
            excluded_images.add(str(image))
        excluded.append({'path':str(path),'sha256':digest(raw),'rows':len(rows)})
    id_manifests=[]
    for path in a.exclude_id_manifest:
        raw=path.read_bytes(); obj=json.loads(raw)
        if set(obj)!={'source','source_sha256','question_ids','image_ids','target_values_extracted'} or obj['target_values_extracted'] is not False:
            raise ValueError('ID exclusion manifest must contain IDs only')
        excluded_ids.update(str(x) for x in obj['question_ids']);excluded_images.update(str(x) for x in obj['image_ids'])
        id_manifests.append({'path':str(path),'sha256':digest(raw),'question_ids':len(obj['question_ids']),'image_ids':len(obj['image_ids'])})
    excluded_hashes=set()
    for image_root in a.exclude_image_root:
        if not image_root.is_dir(): raise ValueError('Excluded image root is missing')
        for image in image_root.iterdir():
            if image.is_file(): excluded_hashes.add(digest(image.read_bytes()))
    # Explicitly request only identity, question and split columns; answers are never loaded.
    source=pq.ParquetFile(a.parquet)
    schema=set(source.schema_arrow.names)
    required={'question_id','image_id','question','image','set_name'}
    if not required.issubset(schema): raise ValueError('Unexpected TextVQA source schema')
    meta=source.read(columns=['question_id','image_id','question','set_name']).to_pylist()
    random.Random(a.seed).shuffle(meta); selected=[];seen_ids=set();seen_images=set()
    for row in meta:
        qid=str(row['question_id']);iid=str(row['image_id']);question=row['question']
        if row['set_name']!='train' or qid in excluded_ids or iid in excluded_images or qid in seen_ids or iid in seen_images:
            continue
        if not qid or not iid or Path(iid).name!=iid or not isinstance(question,str) or not question.strip():continue
        seen_ids.add(qid);seen_images.add(iid);selected.append({'id':qid,'image_id':iid,'question':question})
        if len(selected)==2*a.per_split:break
    if len(selected)!=2*a.per_split:raise ValueError('Not enough eligible disjoint inputs')
    wanted={x['id']:x for x in selected}; payload={}
    for group in range(source.num_row_groups):
        for row in source.read_row_group(group,columns=['question_id','image_id','image']).to_pylist():
            qid=str(row['question_id'])
            if qid not in wanted:continue
            if str(row['image_id'])!=wanted[qid]['image_id']: raise ValueError('Image ID changed')
            data=row['image']['bytes']
            if not isinstance(data,bytes) or not data:raise ValueError('Embedded image bytes missing')
            payload[qid]=data
    if set(payload)!=set(wanted):raise ValueError('Missing selected images')
    selected_hashes=[digest(payload[x['id']]) for x in selected]
    if len(set(selected_hashes))!=len(selected_hashes) or set(selected_hashes).intersection(excluded_hashes):
        raise ValueError('Selected image bytes overlap across splits or prior inputs')
    a.output.mkdir(parents=True,exist_ok=False)
    manifest={'source_dataset':'lmms-lab/textvqa','source_split':'train','source_parquet':str(a.parquet),
              'expected_source_sha256':a.expected_source_sha256,'source_sha_checked_by_download':True,
              'columns_read':['question_id','image_id','question','set_name','image'],
              'labels_read':False,'seed':a.seed,'excluded_inference':excluded,
              'excluded_id_manifests':id_manifests, 'excluded_image_roots':[str(x) for x in a.exclude_image_root],
              'excluded_image_hash_count':len(excluded_hashes),'splits':{}}
    split_hashes=[]
    for name,subset in [('calibration',selected[:a.per_split]),('evaluation',selected[a.per_split:])]:
        dest=a.output/name;images=dest/'images';images.mkdir(parents=True)
        rows=[];hashes=[]
        for x in subset:
            import io
            data=payload[x['id']];sha=digest(data)
            with Image.open(io.BytesIO(data)) as im:
                fmt=im.format; im.verify()
            ext={'JPEG':'.jpg','PNG':'.png','WEBP':'.webp'}.get(fmt)
            if not ext: raise ValueError('Unsupported image encoding: '+str(fmt))
            filename=x['image_id']+ext;path=images/filename;path.write_bytes(data)
            row={'id':x['id'],'image':filename,'question':x['question']};reject_labels(row);rows.append(row);hashes.append(sha)
        stream=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows).encode();(dest/'inference.jsonl').write_bytes(stream)
        manifest['splits'][name]={'count':len(rows),'ids':[x['id'] for x in rows],
            'image_ids':[x['image_id'] for x in subset],'image_sha256':hashes,'inference_sha256':digest(stream)}
        split_hashes.append(set(hashes))
    if split_hashes[0].intersection(split_hashes[1]):raise ValueError('Image bytes overlap between splits')
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status':'prepared','labels_read':False,'per_split':a.per_split,'excluded_prior_ids':len(excluded_ids),'excluded_prior_images':len(excluded_images)}))
if __name__=='__main__':main()
