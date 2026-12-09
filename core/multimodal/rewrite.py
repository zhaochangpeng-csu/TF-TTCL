"""Constrained visual rewrites and independent, model-based semantic checks."""
from __future__ import annotations
import hashlib
import io
import json
import math
from dataclasses import asdict
from pathlib import Path
from PIL import Image, ImageChops, ImageEnhance, ImageOps
from .schema import SamplingConfig
from .image_ops import sha256_file

TUTOR = '''You are a question augmentation tutor. Preserve the task, answer, entities, numbers, negation, comparisons, image references, and any options. Do not answer the question. Select only operations from: crop, rotate, scale, translate, horizontal_flip, contrast. Return a JSON object with keys question and operations. Operations is a list of objects: crop {op,left,top,right,bottom} with relative coordinates in [0,1]; rotate {op,degrees}; scale {op,factor}; translate {op,dx,dy} as relative offsets; horizontal_flip {op}; contrast {op,factor}. Never return code. Make the requested changes only.''' 
TEXT_CHECK = '''Compare the original and rewritten question against the supplied original image. Judge whether the rewritten text preserves the same task and answer, including numbers, negation, options and image references. Return a JSON object with keys unchanged and reason. Set unchanged to true if preserved, false if changed, or null if uncertain. Do not answer the question.'''
IMAGE_CHECK = '''Compare image 1 (original) with image 2 (rewritten) for the supplied original question. Judge whether the visual change preserves all information needed to answer the same task. Return a JSON object with keys unchanged and reason. Set unchanged to true if preserved, false if changed, or null if uncertain. Do not answer the question.'''
MODES = ('text', 'image', 'both')
VERDICT_SCHEMA = {'type':'object','properties':{'unchanged':{'anyOf':[{'type':'boolean'},{'type':'null'}]},
                  'reason':{'type':'string'}},'required':['unchanged','reason'],'additionalProperties':False}

def proposal_schema(mode):
    specs = {'crop': ('left','top','right','bottom'), 'rotate': ('degrees',), 'scale': ('factor',),
             'translate': ('dx','dy'), 'horizontal_flip': (), 'contrast': ('factor',)}
    options=[]
    for name, params in specs.items():
        props={'op':{'type':'string','enum':[name]}}
        props.update({key:{'type':'number'} for key in params})
        options.append({'type':'object','properties':props,'required':['op',*params], 'additionalProperties':False})
    operations={'type':'array','items':{'anyOf':options},'minItems':0 if mode=='text' else 1,
                'maxItems':0 if mode=='text' else 3}
    return {'type':'object','properties':{'question':{'type':'string'},'operations':operations},
            'required':['question','operations'],'additionalProperties':False}

def _number(x, low, high):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not low <= x <= high:
        raise ValueError('Invalid operation parameter')
    return float(x)

def apply_operations(source: str, operations: list, output_dir: Path) -> tuple[str, str]:
    """Execute a bounded allowlist; model output is data and is never executable code."""
    if not isinstance(operations, list) or not 1 <= len(operations) <= 3:
        raise ValueError('One to three operations are required')
    with Image.open(source) as input_image:
        im = ImageOps.exif_transpose(input_image).convert('RGB')
        for spec in operations:
            if not isinstance(spec, dict) or not isinstance(spec.get('op'), str):
                raise ValueError('Invalid operation')
            op = spec['op']
            keys = {'crop': {'op','left','top','right','bottom'}, 'rotate': {'op','degrees'},
                    'scale': {'op','factor'}, 'translate': {'op','dx','dy'},
                    'horizontal_flip': {'op'}, 'contrast': {'op','factor'}}
            if op not in keys or set(spec) != keys[op]:
                raise ValueError('Operation or parameters are not allowed')
            w,h = im.size
            if op == 'crop':
                l,t,r,b = (_number(spec[k], 0, 1) for k in ('left','top','right','bottom'))
                if r-l < .2 or b-t < .2: raise ValueError('Crop too small or reversed')
                im = im.crop((round(l*w), round(t*h), round(r*w), round(b*h)))
            elif op == 'rotate':
                im = im.rotate(_number(spec['degrees'], -20, 20), resample=Image.Resampling.BICUBIC, expand=False, fillcolor='white')
            elif op == 'scale':
                f = _number(spec['factor'], .5, 2)
                if w*h*f*f > 25000000: raise ValueError('Scale exceeds pixel limit')
                im = im.resize((max(1, round(w*f)), max(1, round(h*f))), Image.Resampling.LANCZOS)
            elif op == 'translate':
                dx,dy = _number(spec['dx'], -.25, .25), _number(spec['dy'], -.25, .25)
                im = im.transform((w,h), Image.Transform.AFFINE, (1,0,-round(dx*w),0,1,-round(dy*h)), fillcolor='white')
            elif op == 'horizontal_flip': im = ImageOps.mirror(im)
            elif op == 'contrast': im = ImageEnhance.Contrast(im).enhance(_number(spec['factor'], 1, 2))
        buf=io.BytesIO(); im.save(buf, format='PNG'); data=buf.getvalue()
    digest=hashlib.sha256(data).hexdigest(); output_dir.mkdir(parents=True, exist_ok=True)
    target=output_dir / (digest+'.png')
    if target.exists():
        if sha256_file(str(target)) != digest: raise ValueError('Stored image hash mismatch')
    else:
        with target.open('xb') as f: f.write(data)
    return str(target), digest

def _json(text):
    s=text.strip()
    if s.startswith('```'):
        s=s.split('\n',1)[-1].rsplit('```',1)[0].strip()
    value=json.loads(s)
    if not isinstance(value, dict): raise ValueError('Expected JSON object')
    return value

def _verdict(call):
    try:
        obj=_json(call['response']['content'])
        value=obj.get('unchanged')
        if value is not True and value is not False and value is not None: raise ValueError('invalid verdict')
        if 'unchanged' not in obj or not isinstance(obj.get('reason'), str): raise ValueError('invalid verdict')
        return {'unchanged':value, 'reason':obj['reason'], 'call':call}
    except (ValueError, TypeError, json.JSONDecodeError):
        return {'unchanged':None, 'reason':'Unparseable verifier response', 'call':call}

def _pixels_differ(original: str, rewritten: str) -> bool:
    with Image.open(original) as source, Image.open(rewritten) as changed:
        left=ImageOps.exif_transpose(source).convert('RGB')
        right=ImageOps.exif_transpose(changed).convert('RGB')
        return left.size != right.size or ImageChops.difference(left,right).getbbox() is not None

class Rewriter:
    def __init__(self, call, output_dir: Path, seed: int = 0):
        self.call, self.output_dir, self.seed = call, output_dir, seed

    def rewrite(self, question: str, image: str, mode: str, index: int, student: int, choices=()) -> dict:
        if mode not in MODES: raise ValueError('Invalid rewrite mode')
        original_hash=sha256_file(image); attempts=[]; last_question=question; last_image=image
        previous=''
        options = ('\nFixed answer options:\n' + '\n'.join(
            f'({chr(65+i)}) {choice}' for i, choice in enumerate(choices))) if choices else ''
        for attempt in range(2):
            cfg=SamplingConfig(temperature=.7, top_p=.9, max_tokens=512,
                               seed=self.seed+index*1000+student*10+attempt,
                               output_schema=proposal_schema(mode))
            instruction=f'Mode: {mode}. Original question: {question}{options}\nDo not rewrite the fixed answer options.\n'
            instruction += ('Change the question text and use an empty operations list.' if mode=='text' else
                            'Keep question byte-identical and choose image operations.' if mode=='image' else
                            'Rewrite the question and choose image operations.')
            if previous: instruction+='\nPrevious attempt failed: '+previous
            try:
                tutor=self.call(TUTOR, instruction, [image] if mode != 'text' else [], cfg)
            except Exception as error:
                previous='Tutor call failed: '+type(error).__name__+': '+str(error)
                attempts.append({'attempt':attempt+1, 'tutor':None, 'operations':[], 'text_validation':None,
                                 'image_validation':None, 'image_hash':original_hash, 'error':previous})
                continue
            entry={'attempt':attempt+1, 'tutor':tutor, 'operations':[], 'text_validation':None,
                   'image_validation':None, 'image_hash':original_hash, 'error':None}
            try:
                proposal=_json(tutor['response']['content'])
                if set(proposal) != {'question','operations'} or not isinstance(proposal['question'],str): raise ValueError('Invalid proposal schema')
                new_question=proposal['question'].strip()
                ops=proposal['operations']
                entry.update({'question':new_question, 'operations':ops})
                if not new_question: raise ValueError('Empty rewritten question')
                if mode=='image' and new_question != question: raise ValueError('Image-only changed question')
                if mode=='text' and ops != []: raise ValueError('Text-only proposed image operations')
                new_image,new_hash=(image,original_hash) if mode=='text' else apply_operations(image,ops,self.output_dir)
                last_question,last_image=new_question,new_image
                text_changed = None if mode == 'image' else new_question != question
                image_changed = None if mode == 'text' else _pixels_differ(image,new_image)
                entry.update({'question':new_question, 'operations':ops, 'image_path':new_image, 'image_hash':new_hash,
                              'text_changed':text_changed, 'image_changed':image_changed})
                vc=SamplingConfig(temperature=0.0,max_tokens=192,seed=self.seed+index*1000+student*10+attempt+100000,
                                  output_schema=VERDICT_SCHEMA)
                if mode in ('text','both'):
                    try:
                        call=self.call(TEXT_CHECK, 'Original question:\n'+question+'\nRewritten question:\n'+new_question+options, [image], vc)
                        entry['text_validation']=_verdict(call)
                    except Exception as error:
                        entry['text_validation']={'unchanged':None,'reason':type(error).__name__+': '+str(error),'call':None}
                if mode in ('image','both'):
                    try:
                        call=self.call(IMAGE_CHECK, 'Original question:\n'+question+options, [image,new_image], vc)
                        entry['image_validation']=_verdict(call)
                    except Exception as error:
                        entry['image_validation']={'unchanged':None,'reason':type(error).__name__+': '+str(error),'call':None}
                t=entry['text_validation']['unchanged'] if entry['text_validation'] else True
                i=entry['image_validation']['unchanged'] if entry['image_validation'] else True
                attempts.append(entry)
                if t is True and i is True and text_changed is not False and image_changed is not False:
                    return {'original_question':question,'original_image_hash':original_hash,'mode':mode,
                            'question':new_question,'image_path':new_image,'image_hash':new_hash,'attempts':attempts,
                            'fallback':'none','joint_recombined_verified':False,'verification_scope':'components only; no joint guarantee'}
                previous='text='+str(t)+', image='+str(i)+', text_changed='+str(text_changed)+', image_changed='+str(image_changed)
            except (ValueError, TypeError, json.JSONDecodeError, OSError) as error:
                entry['error']=str(error); attempts.append(entry); previous='invalid proposal or operation: '+str(error)
        final=attempts[-1]; tv=final['text_validation']; iv=final['image_validation']
        if final['error'] is not None or (tv and tv['unchanged'] is None) or (iv and iv['unchanged'] is None):
            chosen_question,chosen_image,reason=question,image,'uncertain_or_invalid_revert_both'
        else:
            text_bad=bool(tv and (tv['unchanged'] is False or not final['text_changed']))
            image_bad=bool(iv and (iv['unchanged'] is False or not final['image_changed']))
            chosen_question=question if text_bad else last_question
            chosen_image=image if image_bad else last_image
            reason='both_failed' if text_bad and image_bad else 'text_failed' if text_bad else 'image_failed'
        return {'original_question':question,'original_image_hash':original_hash,'mode':mode,
                'question':chosen_question,'image_path':chosen_image,'image_hash':sha256_file(chosen_image),
                'attempts':attempts,'fallback':reason,'joint_recombined_verified':False,
                'verification_scope':'components only; recombination not separately verified'}
