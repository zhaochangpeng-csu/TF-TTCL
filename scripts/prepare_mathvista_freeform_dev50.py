#!/usr/bin/env python3
"""Prepare a disjoint, label-isolated 50-item MathVista exploratory stream."""
import argparse,hashlib,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.prepare_mathvista_freeform_smoke import COLUMNS,SOURCE_SHA,sha
from scripts.run_mm_direct import reject_labels

SUBSET='50 integer free-form questions disjoint from prior smoke'
def prepare(source,smoke,output,count=50,expected_sha=SOURCE_SHA):
    import pyarrow.parquet as pq
    from PIL import Image
    if output.exists():raise FileExistsError(output)
    if not 1<=count<=50:raise ValueError('Maximum 50 exploratory samples')
    if sha(source)!=expected_sha:raise ValueError('Source checksum mismatch')
    manifest_path=smoke/'manifest.json';old=json.loads(manifest_path.read_text());raw=(smoke/'inference.jsonl').read_bytes()
    if old['labels_read'] is not False or old['source_sha256']!=expected_sha or hashlib.sha256(raw).hexdigest()!=old['inference_sha256']:
        raise ValueError('Invalid prior smoke manifest')
    for line in raw.splitlines():reject_labels(json.loads(line))
    prior_ids=set(old['ordered_ids']);prior_hashes=set(old['image_sha256']);seen=set();selected=[]
    # `answer` and `query` are not projected or materialized during input preparation.
    for batch in pq.ParquetFile(source).iter_batches(batch_size=32,columns=list(COLUMNS)):
        for row in batch.to_pylist():
            if row['question_type']!='free_form' or row['answer_type']!='integer' or row['unit'] is not None or row['precision'] is not None or row['choices']:
                continue
            pid=str(row['pid']) if row['pid'] else ''
            if not pid or pid in prior_ids:continue
            question=row['question'];blob=(row['decoded_image'] or {}).get('bytes')
            if not isinstance(question,str) or not question.strip() or not isinstance(blob,bytes) or not blob:raise ValueError('Invalid sample')
            digest=hashlib.sha256(blob).hexdigest()
            if digest in prior_hashes or digest in seen:continue
            with Image.open(io.BytesIO(blob)) as image:fmt=image.format;image.verify()
            ext={'JPEG':'jpg','MPO':'jpg','PNG':'png','WEBP':'webp'}.get(fmt)
            if ext is None:raise ValueError('Unsupported original image format: '+str(fmt))
            selected.append((pid,question,blob,digest,ext));seen.add(digest)
            if len(selected)==count:break
        if len(selected)==count:break
    if len(selected)!=count or len({x[0] for x in selected})!=count:raise ValueError('Insufficient unique disjoint inputs')
    output.mkdir(parents=True);(output/'images').mkdir();rows=[]
    for pid,question,blob,digest,ext in selected:
        name=digest+'.'+ext;(output/'images'/name).write_bytes(blob)
        row={'id':pid,'image':name,'question':question};reject_labels(row);rows.append(row)
    payload=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows).encode();(output/'inference.jsonl').write_bytes(payload)
    m={'dataset':'evalscope/MathVista','split':'testmini','subset':SUBSET,'source_sha256':expected_sha,'source_columns_read':list(COLUMNS),
       'selection':'source order, integer free-form without choices, unit or precision; exclude prior smoke IDs and image hashes',
       'exclusion_manifest_sha256':sha(manifest_path),'count':count,'ordered_ids':[x['id'] for x in rows],
       'image_sha256':[x[3] for x in selected],'inference_sha256':hashlib.sha256(payload).hexdigest(),'labels_read':False,
       'limitations':'Exploratory subset; other testmini answers were loaded into memory by an earlier offline scorer, but not inspected or used for selection.'}
    (output/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n');return m

def main():
    p=argparse.ArgumentParser()
    for name in ('source','smoke','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();m=prepare(a.source,a.smoke,a.output);print(json.dumps({'count':m['count'],'labels_read':False,'inference_sha256':m['inference_sha256']}))
if __name__=='__main__':main()
