#!/usr/bin/env python3
"""One real input probe only; not a candidate or scored experiment."""
import argparse,hashlib,json,sys
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.schema import SamplingConfig
from core.multimodal.tf_ttcl_direct_runner import TEACHER_SYSTEM_OPEN
from core.multimodal.prompts import format_question
from scripts.run_mm_direct import load_samples

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--url',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    manifest=json.loads((a.data/'manifest.json').read_text());samples=load_samples(a.data/'inference.jsonl',a.data/'images','docvqa',20)
    idx=max(range(len(samples)),key=lambda i:manifest['estimated_visual_tokens'][i]);sample=samples[idx]
    client=OpenAIVLMClient(a.url,'Qwen/Qwen2.5-VL-7B-Instruct',timeout=600)
    response=client.generate(TEACHER_SYSTEM_OPEN,format_question(sample.question,[],sample.metadata),sample.image_paths,
                             SamplingConfig(temperature=0.0,max_tokens=16,seed=0,request_logprobs=True))
    result={'type':'single feasibility probe, not candidate selection or scored prediction','sample_id':sample.sample_id,
            'page_count':len(sample.image_paths),'image_sha256':manifest['image_sha256'][idx],
            'estimated_visual_tokens':manifest['estimated_visual_tokens'][idx],'labels_read':False,'response':asdict(response)}
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='image_sha256'},ensure_ascii=False))
if __name__=='__main__':main()
