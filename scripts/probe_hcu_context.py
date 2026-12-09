#!/usr/bin/env python3
"""Probe one original, label-free high-resolution input without an online memory stream."""
from __future__ import annotations
import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.image_ops import sha256_file
from core.multimodal.prompts import format_question
from core.multimodal.schema import SamplingConfig
from core.multimodal.tf_ttcl_direct_runner import TEACHER_SYSTEM_OPEN
from core.multimodal.tf_ttcl_direct_selection import strict_generation_ppl
from scripts.run_mm_direct import load_samples

def main():
    from core.multimodal.client import OpenAIVLMClient
    p = argparse.ArgumentParser()
    p.add_argument('--inference', type=Path, required=True)
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--index', type=int, required=True)
    p.add_argument('--url', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.index < 0 or a.output.exists():
        raise ValueError('Invalid index or output already exists')
    samples = load_samples(a.inference, a.images, 'textvqa', a.index + 1)
    sample = samples[a.index]
    limit = int(os.environ['MM_TTCL_CONTEXT_LIMIT'])
    backend = OpenAIVLMClient(a.url, 'Qwen/Qwen2.5-VL-7B-Instruct')
    sampling = SamplingConfig(temperature=0.0, max_tokens=256,
                              seed=100 * a.index, request_logprobs=True)
    response = backend.generate(TEACHER_SYSTEM_OPEN,
        format_question(sample.question, sample.choices, sample.metadata),
        sample.image_paths, sampling)
    ppl = strict_generation_ppl(response)
    if not 8192 < response.prompt_tokens and a.index == 173:
        raise ValueError('Probe did not exercise the previous 8192-token failure')
    if response.prompt_tokens + sampling.max_tokens > limit:
        raise ValueError('Prompt and generation exceed declared context limit')
    result = {'status': 'passed', 'labels_read': False, 'sample_index': a.index,
              'sample_id': sample.sample_id, 'question': sample.question,
              'image_paths': list(sample.image_paths),
              'image_hashes': [sha256_file(path) for path in sample.image_paths],
              'context_limit': limit, 'sampling': asdict(sampling),
              'response': asdict(response), 'ppl': ppl}
    with a.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2); f.write('\n')
    print(json.dumps({'probe': 'passed', 'index': a.index,
                      'prompt_tokens': response.prompt_tokens, 'ppl': ppl}, ensure_ascii=False))

if __name__ == '__main__': main()
