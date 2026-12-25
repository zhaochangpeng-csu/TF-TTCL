#!/usr/bin/env python3
"""Run one independent, label-free, online rule-memory stream."""
import argparse,hashlib,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_mm_direct import load_samples
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.context_budget import QwenContextBudget
from core.multimodal.rule_memory import FrozenThreshold,Qwen3VLRuleEmbedder,load_frozen_threshold
from core.multimodal.rule_runner import RuleMemoryRunner
from core.multimodal.tf_ttcl_text_embedding import Qwen3TextEmbedder

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    for field in ('inference','images','output','embedding','rule-model','official-code','vlm-model'):
        p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--url',required=True);p.add_argument('--dataset',choices=['scienceqa_img','textvqa','docvqa','mathvista_mc','geometry3k_mc','chartqa','screenspot_mc','visconv_mc'],required=True)
    p.add_argument('--count',type=int,choices=[2,20,50,100,200,300,400],required=True)
    p.add_argument('--store',choices=['text','evidence'],required=True);p.add_argument('--query',choices=['text','image_text'],required=True)
    p.add_argument('--phase',choices=['smoke','calibration','evaluation'],required=True)
    p.add_argument('--threshold-file',type=Path);p.add_argument('--embedding-device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--rewrite-mode',choices=['baseline','none','text','image','both'],default='baseline')
    p.add_argument('--open-partition',choices=['top_half','cosine_0_5'],default='top_half')
    p.add_argument('--disable-threshold',action='store_true');p.add_argument('--disable-verifier',action='store_true')
    p.add_argument('--rule-style',choices=['v1','contrastive_v2','visual_checklist_v3'],default='v1')
    p.add_argument('--max-injected-per-kind',type=int,default=None)
    p.add_argument('--verifier-style',choices=['v1','method_transfer_v2'],default='v1')
    p.add_argument('--evidence-injection',choices=['full','text_only','bounded_image'],default='full')
    p.add_argument('--min-positive-support',type=int,default=1)
    p.add_argument('--inject-gate',choices=['always','disagreement'],default='always')
    p.add_argument('--accept-gate',choices=['always','monotonic'],default='always')
    p.add_argument('--adjudicate',choices=['none','contrastive_swap','contrastive_swap_nomem','rule_gated_swap'],default='none')
    p.add_argument('--fusion',choices=['none','pool10_visual_rule','pool10_visual_only','pool10_sc','pool10_hard_rule','pool15_sc'],default='none')
    p.add_argument('--write-scope',choices=['all','hard_only','unanimous_only'],default='all')
    p.add_argument('--vlm-name',default='Qwen/Qwen2.5-VL-7B-Instruct')
    p.add_argument('--vlm-revision',default='cc594898137f460bfe9f0759e9844b3ce807cfb5')
    p.add_argument('--verifier-url',default=None)
    p.add_argument('--verifier-model',type=Path,default=None)
    p.add_argument('--verifier-name',default=None)
    p.add_argument('--verifier-revision',default='auto')
    p.add_argument('--summarizer-url',default=None)
    p.add_argument('--summarizer-model',type=Path,default=None)
    p.add_argument('--summarizer-name',default=None)
    p.add_argument('--summarizer-revision',default='auto')
    a=p.parse_args()
    if a.count==2 and a.phase!='smoke': raise ValueError('Two-sample run is an internal preflight only')
    if (a.phase=='evaluation')!=(a.threshold_file is not None): raise ValueError('Evaluation alone requires a frozen threshold file')
    samples=load_samples(a.inference,a.images,a.dataset,a.count)
    source_hash=sha(a.inference);model=a.vlm_name;backend=OpenAIVLMClient(a.url,model)
    if model not in [x.id for x in backend.client.models.list().data]: raise ValueError('Expected frozen VLM is not served: '+model)
    vlm_rev=a.vlm_revision
    if vlm_rev=='auto':
        manifest_sha=a.vlm_model/'model-sha256.txt'
        vlm_rev=sha(manifest_sha if manifest_sha.is_file() else (a.vlm_model/'config.json'))
    import torch
    sys.path.insert(0,str(a.official_code))
    from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
    original=Qwen3VLEmbedder(model_name_or_path=str(a.rule_model),torch_dtype=torch.bfloat16)
    rule_embedder=Qwen3VLRuleEmbedder(original)
    rule_embedder.revision=sha(a.rule_model/'model.safetensors')
    rule_embedder.code_revision=sha(a.official_code/'src/models/qwen3_vl_embedding.py')
    rule_embedder.dtype=str(next(original.model.parameters()).dtype)
    candidate=Qwen3TextEmbedder(str(a.embedding),device=a.embedding_device)
    candidate_revision=sha(a.embedding/'model.safetensors')
    budget=QwenContextBudget(str(a.vlm_model),int(os.environ.get('MM_TTCL_CONTEXT_LIMIT','32768')),margin=512)
    verifier_backend=None; verifier_budget=None; verifier_rev=None
    if a.verifier_url:
        if not a.verifier_model or not a.verifier_name:
            raise ValueError('--verifier-url requires --verifier-model and --verifier-name')
        verifier_backend=OpenAIVLMClient(a.verifier_url,a.verifier_name)
        if a.verifier_name not in [x.id for x in verifier_backend.client.models.list().data]:
            raise ValueError('Expected frozen verifier VLM is not served: '+a.verifier_name)
        verifier_rev=a.verifier_revision
        if verifier_rev=='auto':
            v_manifest=a.verifier_model/'model-sha256.txt'
            verifier_rev=sha(v_manifest if v_manifest.is_file() else (a.verifier_model/'config.json'))
        v_limit=int(os.environ.get('MM_TTCL_VERIFIER_CONTEXT_LIMIT',os.environ.get('MM_TTCL_CONTEXT_LIMIT','32768')))
        verifier_budget=QwenContextBudget(str(a.verifier_model),v_limit,margin=512)
    summarizer_backend=None; summarizer_budget=None; summarizer_rev=None
    if a.summarizer_url:
        if not a.summarizer_model or not a.summarizer_name:
            raise ValueError('--summarizer-url requires --summarizer-model and --summarizer-name')
        summarizer_backend=OpenAIVLMClient(a.summarizer_url,a.summarizer_name)
        if a.summarizer_name not in [x.id for x in summarizer_backend.client.models.list().data]:
            raise ValueError('Expected frozen summarizer VLM is not served: '+a.summarizer_name)
        summarizer_rev=a.summarizer_revision
        if summarizer_rev=='auto':
            s_manifest=a.summarizer_model/'model-sha256.txt'
            summarizer_rev=sha(s_manifest if s_manifest.is_file() else (a.summarizer_model/'config.json'))
        s_limit=int(os.environ.get('MM_TTCL_SUMMARIZER_CONTEXT_LIMIT',os.environ.get('MM_TTCL_CONTEXT_LIMIT','32768')))
        summarizer_budget=QwenContextBudget(str(a.summarizer_model),s_limit,margin=512)
    ids=tuple(f'{s.dataset}:{s.sample_id}' for s in samples)
    threshold=load_frozen_threshold(a.threshold_file) if a.threshold_file else FrozenThreshold(-1.0,a.query,ids,'0'*64)
    threshold_sha=sha(a.threshold_file) if a.threshold_file else ''
    RuleMemoryRunner(backend,candidate,samples,a.output,source_hash,vlm_rev,candidate_revision,
                     rewrite_mode=a.rewrite_mode,open_partition=a.open_partition,rule_embedder=rule_embedder,
                     rule_store=a.store,query_mode=a.query,phase=a.phase,threshold=threshold,
                     threshold_sha256=threshold_sha,context_fits=budget,
                     use_threshold=not a.disable_threshold,use_verifier=not a.disable_verifier,
                     rule_style=a.rule_style,max_injected_per_kind=a.max_injected_per_kind,
                     verifier_style=a.verifier_style,evidence_injection=a.evidence_injection,
                     min_positive_support=a.min_positive_support,inject_gate=a.inject_gate,
                     accept_gate=a.accept_gate,adjudicate=a.adjudicate,fusion=a.fusion,
                     write_scope=a.write_scope,verifier_backend=verifier_backend,
                     verifier_context_fits=verifier_budget,verifier_model_revision=verifier_rev,
                     summarizer_backend=summarizer_backend,summarizer_context_fits=summarizer_budget,
                     summarizer_model_revision=summarizer_rev).run()
if __name__=='__main__':main()
