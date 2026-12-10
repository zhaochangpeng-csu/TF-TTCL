#!/usr/bin/env python3
"""Project 20 MathVista integer free-form inputs without reading the answer column."""
import argparse,hashlib,io,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_mm_direct import reject_labels

SOURCE_SHA='373f6c0b412a9be2cec36711cee724e03f4c5db6908f3c13db903aa9694d4f2d'
COLUMNS=('pid','question','decoded_image','choices','question_type','answer_type','unit','precision')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def prepare(source,output,count=20,expected_sha=SOURCE_SHA):
    import pyarrow.parquet as pq
    from PIL import Image
    if output.exists():raise FileExistsError(output)
    if not 1<=count<=20:raise ValueError('Only a small smoke subset is allowed')
    digest=sha(source)
    if digest!=expected_sha:raise ValueError('Source checksum mismatch')
    parquet=pq.ParquetFile(source);selected=[]
    # Explicit projection excludes `answer`, `query`, and all other columns.
    for batch in parquet.iter_batches(batch_size=32,columns=list(COLUMNS)):
        for row in batch.to_pylist():
            if row['question_type']!='free_form' or row['answer_type']!='integer' or row['unit'] is not None or row['precision'] is not None or row['choices']:
                continue
            if not isinstance(row['question'],str) or not row['question'].strip() or not row['pid']:raise ValueError('Invalid question')
            image=(row['decoded_image'] or {}).get('bytes')
            if not isinstance(image,bytes) or not image:raise ValueError('Missing image bytes')
            with Image.open(io.BytesIO(image)) as im:
                fmt=im.format;im.verify()
            ext={'JPEG':'jpg','MPO':'jpg','PNG':'png','WEBP':'webp'}.get(fmt)
            if ext is None:raise ValueError('Unsupported original image format: '+str(fmt))
            selected.append((str(row['pid']),row['question'],image,ext))
            if len(selected)==count:break
        if len(selected)==count:break
    if len(selected)!=count or len({x[0] for x in selected})!=count:raise ValueError('Insufficient unique inputs')
    output.mkdir(parents=True);images=output/'images';images.mkdir();prepared=[];hashes=[]
    for pid,question,blob,ext in selected:
        digest=hashlib.sha256(blob).hexdigest();name=digest+'.'+ext;target=images/name
        if not target.exists():target.write_bytes(blob)
        row={'id':pid,'image':name,'question':question};reject_labels(row);prepared.append(row);hashes.append(digest)
    raw=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in prepared).encode()
    (output/'inference.jsonl').write_bytes(raw)
    manifest={'dataset':'evalscope/MathVista','split':'testmini','subset':'first 20 integer free-form questions without unit or precision',
              'selection':'source order; question_type=free_form, answer_type=integer, no choices, unit or precision',
              'source_sha256':expected_sha,'source_columns_read':list(COLUMNS),'count':count,
              'ordered_ids':[x['id'] for x in prepared],'image_sha256':hashes,'inference_sha256':hashlib.sha256(raw).hexdigest(),
              'labels_read':False,'limitations':'Unlabeled exploratory subset; excludes multiple choice, units, non-integer and precision-specified answers.'}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return manifest

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();m=prepare(a.source,a.output);print(json.dumps({'count':m['count'],'labels_read':False,'inference_sha256':m['inference_sha256']}))
if __name__=='__main__':main()
