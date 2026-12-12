"""Conservative multimodal VLM request budgeting including actual image tokens."""
from __future__ import annotations
from pathlib import Path
from typing import Sequence

class QwenContextBudget:
    def __init__(self, model_path: str, context_limit: int, margin: int = 512):
        if context_limit<=0 or margin<0 or margin>=context_limit: raise ValueError('Invalid context budget')
        from transformers import AutoProcessor
        self.processor=AutoProcessor.from_pretrained(model_path,trust_remote_code=True,local_files_only=True)
        self.context_limit=context_limit;self.margin=margin

    def count(self, system: str, user: str, images: Sequence[str]) -> int:
        if not all(Path(x).is_file() for x in images): raise FileNotFoundError('Context image not found')
        messages=[]
        if system: messages.append({'role':'system','content':[{'type':'text','text':system}]})
        messages.append({'role':'user','content':[{'type':'image','image':x} for x in images]+[{'type':'text','text':user}]})
        try:
            inputs=self.processor.apply_chat_template(messages,add_generation_prompt=True,tokenize=True,
                                                      return_dict=True,return_tensors='pt')
            return int(inputs['input_ids'].shape[-1])
        except Exception:
            # Fallback for HF multimodal processors (e.g. InternVLForConditionalGeneration) expecting PIL images separately
            from PIL import Image
            prompt_messages=[]
            if system: prompt_messages.append({'role':'system','content':[{'type':'text','text':system}]})
            prompt_messages.append({'role':'user','content':[{'type':'image'} for _ in images]+[{'type':'text','text':user}]})
            prompt=self.processor.apply_chat_template(prompt_messages,add_generation_prompt=True,tokenize=False)
            if images:
                pil_imgs=[Image.open(x).convert('RGB') for x in images]
                try:
                    inputs=self.processor(text=prompt,images=pil_imgs,return_tensors='pt')
                    return int(inputs['input_ids'].shape[-1])
                finally:
                    for im in pil_imgs:
                        im.close()
            inputs=self.processor(text=prompt,return_tensors='pt')
            return int(inputs['input_ids'].shape[-1])

    def __call__(self, system: str, user: str, images: Sequence[str], max_tokens: int) -> bool:
        if max_tokens<=0: raise ValueError('Invalid output token allowance')
        return self.count(system,user,images)+max_tokens+self.margin<=self.context_limit
