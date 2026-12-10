#!/usr/bin/env python3
"""Prepare 20 MathVista multiple-choice inputs without materializing answers."""
import argparse,hashlib,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_mathvista_freeform_smoke import COLUMNS,SOURCE_SHA,sha
from scripts.run_mm_direct import reject_labels
SUBSET='20 multiple-choice questions with 2-5 options disjoint from previous open inputs'
DEV_SUBSET='50 multiple-choice questions with 2-5 options disjoint from previous inputs'
def prepare(source,exclusions,output,count=20,expected_sha=SOURCE_SHA):
    import pyarrow.parquet as pq
    from PIL import Image
    if output.exists():raise FileExistsError(output)
    if not 1<=count<=50:raise ValueError('Maximum 50 samples')
    if sha(source)!=expected_sha:raise ValueError('Source checksum mismatch')
    prior_ids=set();prior_images=set();prior_manifests=[]
    for folder in exclusions:
        manifest=folder/'manifest.json';old=json.loads(manifest.read_text());raw=(folder/'inference.jsonl').read_bytes()
        if old['labels_read'] is not False or old['source_sha256']!=expected_sha or hashlib.sha256(raw).hexdigest()!=old['inference_sha256']:raise ValueError('Invalid prior input')
        for line in raw.splitlines():reject_labels(json.loads(line))
        prior_ids.update(old['ordered_ids']);prior_images.update(old['image_sha256']);prior_manifests.append(sha(manifest))
    selected=[];seen=set()
    for batch in pq.ParquetFile(source).iter_batches(batch_size=32,columns=list(COLUMNS)):
        for row in batch.to_pylist():
            choices=row['choices'];pid=str(row['pid']) if row['pid'] else ''
            if row['question_type']!='multi_choice' or not isinstance(choices,list) or not 2<=len(choices)<=5 or pid in prior_ids or not pid:continue
            if any(not isinstance(x,str) or not x.strip() for x in choices) or len({x.strip().lower() for x in choices})!=len(choices):continue
            question=row['question'];blob=(row['decoded_image'] or {}).get('bytes')
            if not isinstance(question,str) or not question.strip() or not isinstance(blob,bytes) or not blob:raise ValueError('Invalid input')
            digest=hashlib.sha256(blob).hexdigest()
            if digest in prior_images or digest in seen:continue
            with Image.open(io.BytesIO(blob)) as img:fmt=img.format;img.verify()
            ext={'JPEG':'jpg','MPO':'jpg','PNG':'png','WEBP':'webp'}.get(fmt)
            if ext is None:raise ValueError('Unsupported image format: '+str(fmt))
            selected.append((pid,question,choices,blob,digest,ext));seen.add(digest)
            if len(selected)==count:break
        if len(selected)==count:break
    if len(selected)!=count or len({x[0] for x in selected})!=count:raise ValueError('Insufficient unique inputs')
    output.mkdir(parents=True);(output/'images').mkdir();rows=[]
    for pid,question,choices,blob,digest,ext in selected:
        name=digest+'.'+ext;(output/'images'/name).write_bytes(blob)
        row={'id':pid,'image':name,'question':question,'choices':choices,'question_type':'multi_choice'};reject_labels(row);rows.append(row)
    payload=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows).encode();(output/'inference.jsonl').write_bytes(payload)
    m={'dataset':'evalscope/MathVista','split':'testmini','subset':DEV_SUBSET if count==50 else SUBSET,'source_sha256':expected_sha,'source_columns_read':list(COLUMNS),
       'selection':'source order, multi_choice with 2-5 unique nonempty options; exclude earlier IDs and image hashes',
       'exclusion_manifest_sha256':prior_manifests,'count':count,'ordered_ids':[x['id'] for x in rows],
       'image_sha256':[x[4] for x in selected],'inference_sha256':hashlib.sha256(payload).hexdigest(),'labels_read':False,
       'limitations':'Exploratory 2-5 option subset; testmini answers were previously loaded into memory by an offline scorer.'}
    (output/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');return m

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--exclude',type=Path,action='append',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,choices=(20,50),default=20)
    a=p.parse_args();m=prepare(a.source,a.exclude,a.output,count=a.count);print(json.dumps({'count':m['count'],'labels_read':False,'inference_sha256':m['inference_sha256']}))
if __name__=='__main__':main()
