#!/usr/bin/env python3
"""Select 20 full multi-page inputs using image-token estimates, never labels."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_mm_direct import reject_labels
from scripts.prepare_docvqa2026_smoke import sha

SUBSET='full multi-page smoke, ordered by estimated visual tokens'
def prepare(public,images,source_manifest,output,count=20,max_image_tokens=57344):
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    if output.exists():raise FileExistsError(output)
    if not 1<=count<=20:raise ValueError('Only up to 20 smoke inputs allowed')
    source=json.loads(source_manifest.read_text());payload=public.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=source['inference_sha256']:raise ValueError('Source inference hash mismatch')
    root=images.resolve(strict=True);rows=[json.loads(x) for x in payload.splitlines() if x.strip()];cache={};candidates=[]
    for index,row in enumerate(rows):
        reject_labels(row);paths=row.get('image_paths')
        if not isinstance(paths,list) or len(paths)<=1 or len(paths)!=row.get('page_count') or row.get('choices'):continue
        if not row.get('id') or not isinstance(row.get('question'),str) or not row['question'].strip():raise ValueError('Invalid question')
        checked=[];total=0
        for name in paths:
            path=(root/Path(name).name).resolve(strict=True)
            if path.parent!=root or not path.is_file():raise ValueError('Invalid page path')
            if path not in cache:
                digest=sha(path)
                if path.stem!=digest:raise ValueError('Page checksum mismatch')
                with Image.open(path) as im:
                    w,h=im.size;im.verify()
                height,width=smart_resize(h,w,factor=28,min_pixels=3136,max_pixels=12845056)
                cache[path]=(digest,height*width//784)
            digest,tokens=cache[path];checked.append((path,digest));total+=tokens
        if total<=max_image_tokens:candidates.append((total,index,row,checked))
    selected=sorted(candidates,key=lambda x:(x[0],x[1]))[:count]
    if len(selected)!=count or len({str(x[2]['id']) for x in selected})!=count:raise ValueError('Insufficient context-feasible full documents')
    output.mkdir(parents=True);(output/'images').mkdir();prepared=[]
    for tokens,index,row,pages in selected:
        for path,digest in pages:
            dest=output/'images'/path.name
            if not dest.exists():shutil.copyfile(path,dest)
        item={'id':str(row['id']),'question':row['question'],'images':[p.name for p,_ in pages]};reject_labels(item);prepared.append(item)
    raw=''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in prepared).encode();(output/'inference.jsonl').write_bytes(raw)
    manifest={'dataset':'VLR-CVC/DocVQA-2026','split':'val','subset':SUBSET,'count':count,'source_inference_sha256':source['inference_sha256'],
              'source_manifest_sha256':sha(source_manifest),'inference_sha256':hashlib.sha256(raw).hexdigest(),'labels_read':False,
              'ordered_ids':[x['id'] for x in prepared],'image_sha256':[[h for _,h in pages] for _,_,_,pages in selected],
              'page_counts':[len(pages) for _,_,_,pages in selected],'estimated_visual_tokens':[n for n,_,_,_ in selected],
              'estimated_budget':{'context_limit':65536,'image_tokens_max':max_image_tokens,'reserve_for_text_and_output':65536-max_image_tokens,
                  'min_pixels':3136,'max_pixels':12845056,'factor':28,'note':'Estimate only; actual server acceptance and generation must be checked.'},
              'documents':len({row['doc_id'] for _,_,row,_ in selected}),
              'limitations':'Exploratory validation subset selected by image token budget; complete pages preserved. Previously viewed validation, not a clean test set.'}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');return manifest

def main():
    p=argparse.ArgumentParser()
    for name in ('public','images','source-manifest','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();m=prepare(a.public,a.images,a.source_manifest,a.output);print(json.dumps({'count':m['count'],'pages_min':min(m['page_counts']),'pages_max':max(m['page_counts']),'documents':m['documents'],'labels_read':False}))
if __name__=='__main__':main()
