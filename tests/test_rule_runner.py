import json,sqlite3,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from core.multimodal.rule_memory import FrozenThreshold
from core.multimodal.rule_runner import RuleMemoryRunner,RULE_SCHEMA,VERIFIER_SCHEMA,CONTENT_SCHEMA
from core.multimodal.schema import GenerationResponse,MultimodalSample
from scripts.audit_rule_memory import audit

class Backend:
    model_name='frozen-test'
    def __init__(self): self.calls=0
    def generate(self,system,user,images,sampling):
        self.calls+=1
        if sampling.output_schema==RULE_SCHEMA:
            return GenerationResponse(json.dumps({'condition':'visual map tasks','rule':'inspect the highlighted region'}))
        if sampling.output_schema==CONTENT_SCHEMA:
            return GenerationResponse(json.dumps({'contains_question':False,'reason':'general condition'}))
        if sampling.output_schema==VERIFIER_SCHEMA:
            return GenerationResponse(json.dumps({'applicable':True,'reason':'same task'}))
        if 'Rewrite only the question' in system:
            return GenerationResponse(json.dumps({'questions':['Variant one?','Variant two?','Variant three?','Variant four?']}))
        return GenerationResponse('Reasoning: inspect the image.\nFinal answer: \\boxed{A}',completion_tokens=1,logprobs=[-.1],finish_reason='stop')

class CandidateEmbedding:
    def encode(self,text,*,query=False): return (1.,0.)

class RuleEmbedding:
    revision='revision';code_revision='source';dtype='float32'
    def rule(self,text): return (1.,0.)
    def query(self,question,mode,image_path=None):
        if mode=='image_text': assert Path(image_path).is_file()
        return (1.,0.)

class OnlineRuleRunnerTests(unittest.TestCase):
    def test_online_evidence_and_recovery_from_pending_transaction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); images=[root/'one.png',root/'two.png']
            for i,p in enumerate(images): p.write_bytes(bytes([i+1]))
            samples=[MultimodalSample(str(i),'scienceqa_img',f'Question {i}?',(str(p),),('a','b')) for i,p in enumerate(images)]
            output=root/'out';backend=Backend()
            def build(backend):
                return RuleMemoryRunner(backend,CandidateEmbedding(),samples,output,'input','model','embed',
                    rule_embedder=RuleEmbedding(),rule_store='evidence',query_mode='image_text',phase='smoke',
                    threshold=FrozenThreshold(-1,'image_text',('smoke',),'0'*64),threshold_sha256='',
                    context_fits=lambda system,user,paths,n:True)
            runner=build(backend);runner.run()
            rows=[json.loads(s) for s in (output/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['memory_size_before'],0);self.assertEqual(rows[1]['memory_size_before'],1)
            self.assertEqual(rows[1]['rule_memory']['records'][0]['verification'],True)
            self.assertTrue(rows[1]['rule_memory']['records'][0]['injected'])
            self.assertEqual(rows[0]['written_rules'][0]['image_path'],str(images[0]))
            full=rows[1]['arms']['tf_ttcl_mm_direct']['calls']
            self.assertEqual(next(x for x in full if x.get('role')=='teacher')['image_paths'],[str(images[1]),str(images[0])])
            self.assertTrue(all('question' not in x for row in rows for x in row['written_rules']))
            self.assertEqual(audit(output,2)['rule_count'],2)
            with sqlite3.connect(str(output/'rules.sqlite')) as db:
                db.execute('DELETE FROM positive WHERE sample_index=1');db.execute('DELETE FROM negative WHERE sample_index=1');db.execute('DELETE FROM events WHERE sample_index=1')
            before=backend.calls;build(backend).run();self.assertEqual(backend.calls,before)
            with sqlite3.connect(str(output/'rules.sqlite')) as db:
                self.assertEqual(db.execute('SELECT count(*) FROM events').fetchone()[0],2)

    def test_content_validation_rejects_restatement_and_invalid_response(self):
        class RejectingBackend(Backend):
            def __init__(self, verdict): super().__init__(); self.verdict=verdict
            def generate(self,system,user,images,sampling):
                if sampling.output_schema==CONTENT_SCHEMA:
                    return GenerationResponse(json.dumps(self.verdict))
                return super().generate(system,user,images,sampling)
        for verdict in ({'contains_question':True,'reason':'restatement'}, {'contains_question':'no','reason':'invalid'}):
            with self.subTest(verdict=verdict), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); image=root/'im.png'; image.write_bytes(b'x')
                sample=MultimodalSample('1','scienceqa_img','Question 1?',(str(image),),('a','b'))
                runner=RuleMemoryRunner(RejectingBackend(verdict),CandidateEmbedding(),[sample],root/'out','in','model','emb',
                    rule_embedder=RuleEmbedding(),rule_store='text',query_mode='text',phase='smoke',
                    threshold=FrozenThreshold(-1,'text',('smoke',),'0'*64),threshold_sha256='',context_fits=lambda *args:True)
                runner.run(); row=json.loads((root/'out'/'predictions.jsonl').read_text())
                self.assertEqual(row['written_rules'],[])
                self.assertTrue(row['rule_memory']['errors'])

    def test_frozen_threshold_rejects_changed_candidate_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'im.png';image.write_bytes(b'x')
            sample=MultimodalSample('1','scienceqa_img','Question 1?',(str(image),),('a','b'))
            def build(output,phase,threshold,sha):
                return RuleMemoryRunner(Backend(),CandidateEmbedding(),[sample],output,'in','model','emb',
                    rule_embedder=RuleEmbedding(),rule_store='text',query_mode='text',phase=phase,
                    threshold=threshold,threshold_sha256=sha,context_fits=lambda *args:True)
            with patch.dict('os.environ',{'MM_TTCL_CANDIDATE_MAX_TOKENS':'1024'}):
                smoke=build(root/'smoke','smoke',FrozenThreshold(-1,'text',('smoke',),'0'*64),'')
                frozen=FrozenThreshold(.5,'text',('scienceqa_img:dev',),'a'*64,tuple(sorted(smoke.rule_identity.items())))
                build(root/'valid','evaluation',frozen,'b'*64)
            with patch.dict('os.environ',{'MM_TTCL_CANDIDATE_MAX_TOKENS':'256'}):
                with self.assertRaisesRegex(ValueError,'protocol identity mismatch'):
                    build(root/'invalid','evaluation',frozen,'b'*64)

    def test_docvqa_rule_runner_preserves_open_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);image=root/'im.png';image.write_bytes(b'x')
            samples=[MultimodalSample(str(i),'docvqa',f'Question {i}?',(str(image),)) for i in range(2)]
            output=root/'out';runner=RuleMemoryRunner(Backend(),CandidateEmbedding(),samples,output,'in','model','emb',
                rule_embedder=RuleEmbedding(),rule_store='text',query_mode='text',phase='smoke',
                threshold=FrozenThreshold(-1,'text',('smoke',),'0'*64),threshold_sha256='',context_fits=lambda *args:True)
            runner.run();rows=[json.loads(x) for x in (output/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['memory_size_before'],0);self.assertGreater(len(rows[0]['written_rules']),0)
            self.assertEqual(rows[1]['memory_size_before'],len(rows[0]['written_rules']))
            self.assertEqual(rows[0]['arms']['tf_ttcl_mm_direct']['final_answer'],
                             'Reasoning: inspect the image.\nFinal answer: \\boxed{A}')
            self.assertEqual(audit(output,2)['samples'],2)

    def test_context_rejected_rule_is_not_injected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); image=root/'im.png';image.write_bytes(b'x')
            samples=[MultimodalSample(str(i),'scienceqa_img',f'Question {i}?',(str(image),),('a','b')) for i in range(2)]
            output=root/'out'; runner=RuleMemoryRunner(Backend(),CandidateEmbedding(),samples,output,'in','model','emb',
                rule_embedder=RuleEmbedding(),rule_store='text',query_mode='text',phase='smoke',
                threshold=FrozenThreshold(-1,'text',('smoke',),'0'*64),threshold_sha256='',context_fits=lambda system,*args:system.startswith(('Determine whether','Decide if')))
            runner.run();rows=[json.loads(s) for s in (output/'predictions.jsonl').read_text().splitlines()]
            item=rows[1]['rule_memory']['records'][0]
            self.assertEqual(item['reason'],'context_limit');self.assertTrue(item['context_truncated']);self.assertFalse(item['injected'])

if __name__=='__main__':unittest.main()
