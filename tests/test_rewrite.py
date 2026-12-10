import json
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from core.multimodal.rewrite import Rewriter, apply_operations
from core.multimodal.schema import GenerationResponse, MultimodalSample
from core.multimodal.tf_ttcl_direct_runner import DirectRunner
from scripts.audit_mm_smoke import audit

class Model:
    def __init__(self, proposals, text_checks=(), image_checks=()):
        self.proposals=iter(proposals); self.text=iter(text_checks); self.image=iter(image_checks); self.calls=[]
    def __call__(self, system, user, images, sampling):
        self.calls.append((system,user,list(images),sampling))
        if system.startswith('You are a question'): data=next(self.proposals)
        elif system.startswith('Compare the original'): data={'unchanged':next(self.text),'reason':'text judgement'}
        else: data={'unchanged':next(self.image),'reason':'image judgement'}
        return {'response':{'content':json.dumps(data)}, 'image_paths':list(images)}

class RewriteTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.image=self.root/'original.png'
        sample=Image.new('RGB',(40,30),'red'); sample.putpixel((0,0),(0,255,0)); sample.save(self.image)
    def test_allowlisted_operations_and_invalid_code(self):
        for op in [{'op':'crop','left':.1,'top':.1,'right':.9,'bottom':.9},
                   {'op':'rotate','degrees':5},{'op':'scale','factor':.8},
                   {'op':'translate','dx':.1,'dy':-.1},{'op':'horizontal_flip'},
                   {'op':'contrast','factor':1.2}]:
            path,digest=apply_operations(str(self.image),[op],self.root/'out')
            self.assertTrue(Path(path).exists()); self.assertEqual(len(digest),64)
        for op in [{'op':'exec','code':'bad'}, {'op':'scale','factor':20},
                   {'op':'crop','left':.8,'top':0,'right':.1,'bottom':1},
                   {'op':'rotate','degrees':True}]:
            with self.assertRaises(ValueError): apply_operations(str(self.image),[op],self.root/'out')
    def test_component_fallback_after_two_failures(self):
        for t,i,reason in [(False,True,'text_failed'),(True,False,'image_failed'),
                           (False,False,'both_failed'),(None,True,'uncertain_or_invalid_revert_both')]:
            with self.subTest(t=t,i=i):
                model=Model([{'question':'new one','operations':[{'op':'horizontal_flip'}]},
                             {'question':'new two','operations':[{'op':'rotate','degrees':5}]}],
                            [False,t],[True,i])
                result=Rewriter(model,self.root/'out').rewrite('original',str(self.image),'both',0,1)
                self.assertEqual(result['fallback'],reason); self.assertEqual(len(result['attempts']),2)
                self.assertEqual(result['question'],'new two' if t is True and i is not None else 'original')
                if reason in ('image_failed','both_failed','uncertain_or_invalid_revert_both'):
                    self.assertEqual(result['image_path'],str(self.image))
                self.assertFalse(result['joint_recombined_verified'])
                self.assertEqual(len(model.calls),6)
    def test_modes_and_attempt_log(self):
        text=Model([{'question':'rewritten','operations':[]}],[True])
        r=Rewriter(text,self.root/'out').rewrite('original',str(self.image),'text',0,1)
        self.assertEqual(r['question'],'rewritten'); self.assertEqual(r['image_path'],str(self.image))
        self.assertIsNone(r['attempts'][0]['image_changed'])
        self.assertEqual(text.calls[0][2],[]); self.assertEqual(text.calls[1][2],[str(self.image)])
        self.assertEqual(text.calls[0][3].output_schema['properties']['operations']['maxItems'],0)
        self.assertIn('unchanged',text.calls[1][3].output_schema['required'])
        img=Model([{'question':'original','operations':[{'op':'horizontal_flip'}]}],image_checks=[True])
        r=Rewriter(img,self.root/'out').rewrite('original',str(self.image),'image',0,1)
        self.assertEqual(r['fallback'],'none'); self.assertEqual(r['question'],'original')
        self.assertIsNone(r['attempts'][0]['text_changed'])
        self.assertEqual(img.calls[1][2],[str(self.image),r['image_path']])
    def test_invalid_proposals_revert_both(self):
        model=Model([{'question':'new','operations':[{'op':'exec','code':'x'}]}]*2)
        result=Rewriter(model,self.root/'out').rewrite('original',str(self.image),'both',0,1)
        self.assertEqual(result['fallback'],'uncertain_or_invalid_revert_both')
        self.assertEqual(result['question'],'original'); self.assertTrue(all(x['error'] for x in result['attempts']))
    def test_verifier_error_retries_then_reverts_both(self):
        class Unavailable(Model):
            def __call__(self,system,user,images,sampling):
                if system.startswith('Compare the original'): raise RuntimeError('verification unavailable')
                return super().__call__(system,user,images,sampling)
        model=Unavailable([{'question':'new','operations':[{'op':'horizontal_flip'}]}]*2,
                          image_checks=[True,True])
        result=Rewriter(model,self.root/'out').rewrite('original',str(self.image),'both',0,1)
        self.assertEqual(result['fallback'],'uncertain_or_invalid_revert_both')
        self.assertEqual(result['question'],'original'); self.assertEqual(result['image_path'],str(self.image))
        self.assertIn('verification unavailable',result['attempts'][-1]['text_validation']['reason'])
    def test_unchanged_text_retries_and_preserves_verified_image(self):
        proposal={'question':'original','operations':[{'op':'horizontal_flip'}]}
        model=Model([proposal,proposal], [True,True], [True,True])
        result=Rewriter(model,self.root/'out').rewrite('original',str(self.image),'both',0,1)
        self.assertEqual(len(result['attempts']),2)
        self.assertEqual(result['fallback'],'text_failed')
        self.assertEqual(result['question'],'original')
        self.assertNotEqual(result['image_path'],str(self.image))
        self.assertFalse(result['attempts'][-1]['text_changed'])
    def test_noop_image_retries_and_preserves_verified_text(self):
        proposal={'question':'new','operations':[{'op':'rotate','degrees':0}]}
        model=Model([proposal,proposal], [True,True], [True,True])
        result=Rewriter(model,self.root/'out').rewrite('original',str(self.image),'both',0,1)
        self.assertEqual(result['fallback'],'image_failed')
        self.assertEqual(result['question'],'new'); self.assertEqual(result['image_path'],str(self.image))
        self.assertFalse(result['attempts'][-1]['image_changed'])

    def test_runner_separate_flows_and_image_provenance(self):
        class Backend:
            model_name='fake'
            def generate(self,system,user,images,sampling):
                if system.startswith('You are a question'):
                    question=user.split('Original question: ',1)[1].split('\n',1)[0]
                    mode=user.split('Mode: ',1)[1].split('.',1)[0]
                    text=question if mode=='image' else question+' (reworded)'
                    ops=[] if mode=='text' else [{'op':'horizontal_flip'}]
                    content=json.dumps({'question':text,'operations':ops})
                elif system.startswith('Compare '):
                    content=json.dumps({'unchanged':True,'reason':'preserved'})
                elif '<task>' in user:
                    content='Inspect the relevant visual evidence.'
                else:
                    content='Final answer: \\boxed{A}'
                return GenerationResponse(content, prompt_tokens=3, completion_tokens=2, logprobs=[-.1,-.2], finish_reason='stop')
        class Embedder:
            def encode(self,text,*,query=False): return (1.,0.)
        sample=MultimodalSample('1','scienceqa_img','Which item?',(str(self.image),),('first','second'))
        for mode in ('text','image','both'):
            out=self.root/mode
            DirectRunner(Backend(),Embedder(),[sample],out,'input','model','embed',rewrite_mode=mode).run()
            row=json.loads((out/'predictions.jsonl').read_text())
            self.assertEqual(len(row['rewrites']),4)
            self.assertEqual(audit(out,1)['samples'],1)
            self.assertTrue(all(x['fallback']=='none' for x in row['rewrites']))
            self.assertEqual(row['arms']['greedy']['calls'][0]['image_paths'],[str(self.image)])

if __name__=='__main__': unittest.main()
