#!/usr/bin/env python3
"""Create a label-free, explicitly single-page DocVQA-2026 smoke subset."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_mm_direct import reject_labels

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def prepare(public: Path, images: Path, source_manifest: Path, output: Path, attempts: Path, count: int = 20):
    if output.exists():raise FileExistsError(output)
    if not 1<=count<=20:raise ValueError('Only a small smoke subset is allowed')
    source=json.loads(source_manifest.read_text());source_sha=sha(public)
    if source.get('inference_sha256')!=source_sha:raise ValueError('Public inference hash mismatch')
    rows=[json.loads(x) for x in public.read_text().splitlines() if x.strip()]
    for row in rows:reject_labels(row)
    attempted=set();attempt_files=[]
    for p in sorted(attempts.glob('shard-*.jsonl')):
        for line in p.read_text().splitlines():
            row=json.loads(line)
            if row.get('labels_read') is not False:raise ValueError('Historical attempt lacks label isolation')
            attempted.add(str(row['sample_id']))
        attempt_files.append({'path':str(p),'sha256':sha(p)})
    candidates=[]
    for row in rows:
        paths=row.get('image_paths');choices=row.get('choices') or []
        if not isinstance(paths,list) or len(paths)!=1 or int(row.get('page_count',0))!=1 or choices:continue
        if not isinstance(row.get('question'),str) or not row['question'].strip() or not row.get('id'):continue
        candidates.append(row)
    # Prefer unattempted questions, then use prior failed attempts only to complete the 20-item smoke.
    selected=([r for r in candidates if str(r['id']) not in attempted]+[r for r in candidates if str(r['id']) in attempted])[:count]
    if len(selected)!=count or len({str(x['id']) for x in selected})!=count:raise ValueError('Insufficient unique single-page questions')
    from PIL import Image
    root=images.resolve(strict=True);validated=[]
    for row in selected:
        src=(root/Path(row['image_paths'][0]).name).resolve(strict=True)
        if src.parent!=root or not src.is_file():raise ValueError('Invalid source image path')
        digest=sha(src)
        if src.stem!=digest:raise ValueError('Source image hash differs from filename')
        with Image.open(src) as im:im.verify()
        validated.append((row,src,digest))
    output.mkdir(parents=True);dest=output/'images';dest.mkdir();prepared=[]
    for row,src,digest in validated:
        target=dest/src.name
        if not target.exists():shutil.copyfile(src,target)
        item={'id':str(row['id']),'image':src.name,'question':row['question']};reject_labels(item);prepared.append(item)
    payload=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in prepared).encode();(output/'inference.jsonl').write_bytes(payload)
    manifest={'dataset':'VLR-CVC/DocVQA-2026','split':'val','subset':'single-page smoke only',
              'source_public_inference':str(public),'source_inference_sha256':source_sha,
              'source_revision':source.get('revision'),'source_manifest_sha256':sha(source_manifest),
              'count':count,'single_page_available':len(candidates),'documents':len({r['doc_id'] for r,_,_ in validated}),
              'prior_attempt_count':sum(str(r['id']) in attempted for r,_,_ in validated),
              'prior_attempt_files':attempt_files,'ordered_ids':[x['id'] for x in prepared],
              'image_sha256':[h for _,_,h in validated],'inference_sha256':hashlib.sha256(payload).hexdigest(),
              'labels_read':False,'limitations':'Exploratory single-page subset; not a full multi-page benchmark.'}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    return manifest

def main():
    p=argparse.ArgumentParser()
    for name in ('public','images','source-manifest','output','attempts'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--count',type=int,default=20);a=p.parse_args();m=prepare(a.public,a.images,a.source_manifest,a.output,a.attempts,a.count)
    print(json.dumps({'status':'prepared','count':m['count'],'documents':m['documents'],
                      'prior_attempt_count':m['prior_attempt_count'],'labels_read':False}))
if __name__=='__main__':main()
