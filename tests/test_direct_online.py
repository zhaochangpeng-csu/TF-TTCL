import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from core.multimodal.schema import GenerationResponse, MultimodalSample
from core.multimodal.tf_ttcl_direct_runner import (DirectRunner, boxed_final_answer, raw_final_answer,
                                                  TEACHER_SYSTEM_OPEN, STUDENT_SYSTEM_OPEN,
                                                  parse_open_variants)
from core.multimodal.tf_ttcl_direct_selection import ScoredCandidate
from scripts.run_mm_direct import reject_labels
from scripts.audit_mm_smoke import audit

class Backend:
    model_name = 'fake'
    def __init__(self, missing=False): self.missing = missing
    def generate(self, system, user, images, sampling):
        if 'Query Augmenter' in system:
            return GenerationResponse(''.join(
                '<response><text>Variant %s?</text><probability>0.%s</probability></response>' % (i, i)
                for i in range(1, 5)))
        if 'Rewrite only the question' in system:
            return GenerationResponse(json.dumps({'questions': ['Variation %s?' % i for i in range(4)]}))
        if '<task>' in user:
            return GenerationResponse('Inspect the image before answering.')
        return GenerationResponse('Reasoning: Inspect the evidence.\nFinal answer: \\boxed{A}', completion_tokens=2,
                                  logprobs=[] if self.missing else [-0.1, -0.2], finish_reason='stop')

class Embedder:
    def encode(self, text, *, query=False): return (1.0, 0.0)

class OnlineTests(unittest.TestCase):
    def test_open_tutor_xml_ranking_and_original_question_fallback(self):
        xml = ('<response><text>Third?</text><probability>0.2</probability></response>'
               '<response><probability>0.9</probability><text>First?</text></response>'
               '<response><text>Second?</text><probability>0.5</probability></response>'
               '<response><text>First?</text><probability>0.4</probability></response>')
        self.assertEqual(parse_open_variants(xml, 'Original?'),
                         ['First?', 'Second?', 'Third?', 'Original?'])
        self.assertEqual(parse_open_variants('not parseable', 'Original?'), ['Original?'] * 4)
    def test_context_limit_is_part_of_resume_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); image = root / 'image.png'; image.write_bytes(b'img')
            sample = MultimodalSample('1', 'scienceqa_img', 'Q?', (str(image),), ('x', 'y'))
            with patch.dict('os.environ', {'MM_TTCL_CONTEXT_LIMIT': '8192'}):
                first = DirectRunner(Backend(), Embedder(), [sample], root / 'out', 'input', 'model', 'embed')
            with patch.dict('os.environ', {'MM_TTCL_CONTEXT_LIMIT': '32768'}):
                second = DirectRunner(Backend(), Embedder(), [sample], root / 'out', 'input', 'model', 'embed')
            self.assertEqual(first.config['context_limit'], 8192)
            self.assertEqual(second.config['context_limit'], 32768)
            self.assertNotEqual(first.config_sha, second.config_sha)
    def test_open_preserves_selected_full_unboxed_answer(self):
        class OpenBackend(Backend):
            def generate(self, system, user, images, sampling):
                if 'Rewrite only the question' in system or 'Query Augmenter' in system or '<task>' in user:
                    return super().generate(system, user, images, sampling)
                return GenerationResponse('The sign reads RED. This is visible on the left.',
                                          completion_tokens=2, logprobs=[-0.1, -0.2], finish_reason='stop')
        for prompt in (TEACHER_SYSTEM_OPEN, STUDENT_SYSTEM_OPEN):
            self.assertNotIn('boxed', prompt)
            self.assertNotIn('two short sentences', prompt)
            self.assertIn('Output **ONLY**', prompt)
            self.assertIn('supplied image', prompt)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); image = root / 'image.png'; image.write_bytes(b'img')
            sample = MultimodalSample('1', 'textvqa', 'What does the sign say?', (str(image),))
            out = root / 'out'
            DirectRunner(OpenBackend(), Embedder(), [sample], out, 'input', 'model', 'embedding').run()
            row = json.loads((out / 'predictions.jsonl').read_text())
            for arm in row['arms'].values():
                self.assertEqual(arm['final_answer'], 'The sign reads RED. This is visible on the left.')
                self.assertEqual(arm['answer'], arm['final_answer'])
            self.assertTrue(audit(out, 1)['raw_candidate_missing_box'])
            row['arms']['greedy']['final_answer'] = 'RED'
            (out / 'predictions.jsonl').write_text(json.dumps(row) + '\n')
            with self.assertRaisesRegex(ValueError, 'full response'):
                audit(out, 1)
    def test_docvqa_uses_open_prompt_full_answers_and_online_order(self):
        class OpenBackend(Backend):
            def generate(self,system,user,images,sampling):
                if 'Rewrite only the question' in system or 'Query Augmenter' in system or '<task>' in user:
                    return super().generate(system,user,images,sampling)
                return GenerationResponse('The document says RED.',completion_tokens=2,logprobs=[-.1,-.2],finish_reason='stop')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);image=root/'image.png';image.write_bytes(b'img')
            samples=[MultimodalSample(str(i),'docvqa',f'Question {i}?',(str(image),)) for i in range(2)]
            out=root/'out';runner=DirectRunner(OpenBackend(),Embedder(),samples,out,'input','model','embed');runner.run()
            rows=[json.loads(x) for x in (out/'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(runner.teacher_system,TEACHER_SYSTEM_OPEN)
            self.assertEqual(runner.student_system,STUDENT_SYSTEM_OPEN)
            self.assertEqual(runner.version,'tf_ttcl_mm_direct_docvqa_open_v1')
            self.assertEqual(rows[0]['arms']['tf_ttcl_mm_direct']['final_answer'],'The document says RED.')
            self.assertTrue(all(x['sample_index']==0 for x in rows[1]['retrieved_rules']['positive']))
            self.assertTrue(all(c['image_paths']==[str(image)] for r in rows for a in r['arms'].values() for c in a['calls'] if c.get('role')))
            self.assertEqual(audit(out,2)['samples'],2)

    def test_mathvista_mc_uses_closed_clustering_and_boxed_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);image=root/'image.png';image.write_bytes(b'img')
            sample=MultimodalSample('1','mathvista_mc','Question?',(str(image),),('one','two','three'),{'question_type':'multi_choice'})
            out=root/'out';runner=DirectRunner(Backend(),Embedder(),[sample],out,'input','model','embed');runner.run()
            row=json.loads((out/'predictions.jsonl').read_text())
            self.assertEqual(runner.version,'tf_ttcl_mm_direct_mathvista_mc_v1')
            self.assertEqual(row['arms']['tf_ttcl_mm_direct']['answer'],'a')
            self.assertEqual(row['arms']['tf_ttcl_mm_direct']['final_answer'],'\\boxed{A}')
            self.assertEqual(audit(out,1)['samples'],1)

    def test_mathvista_freeform_uses_original_open_flow(self):
        class OpenBackend(Backend):
            def generate(self,system,user,images,sampling):
                if 'Rewrite only the question' in system or 'Query Augmenter' in system or '<task>' in user:
                    return super().generate(system,user,images,sampling)
                return GenerationResponse('The result is 42.',completion_tokens=2,logprobs=[-.1,-.2],finish_reason='stop')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);image=root/'image.png';image.write_bytes(b'img')
            sample=MultimodalSample('1','mathvista_freeform','Question?',(str(image),))
            out=root/'out';runner=DirectRunner(OpenBackend(),Embedder(),[sample],out,'input','model','embed');runner.run()
            row=json.loads((out/'predictions.jsonl').read_text())
            self.assertEqual(runner.teacher_system,TEACHER_SYSTEM_OPEN)
            self.assertEqual(runner.version,'tf_ttcl_mm_direct_mathvista_freeform_open_v1')
            self.assertEqual(row['arms']['tf_ttcl_mm_direct']['final_answer'],'The result is 42.')
            self.assertEqual(audit(out,1)['samples'],1)

    def test_open_similarity_uses_full_generated_responses(self):
        class RecordingEmbedder(Embedder):
            def __init__(self): self.texts = []
            def encode(self, text, *, query=False):
                self.texts.append(text)
                return super().encode(text, query=query)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); image = root / 'image.png'; image.write_bytes(b'img')
            sample = MultimodalSample('1', 'textvqa', 'Q?', (str(image),))
            embedder = RecordingEmbedder()
            runner = DirectRunner(Backend(), embedder, [sample], root / 'out', 'input', 'model', 'embed')
            candidates = [ScoredCandidate.from_response(role, 'x', GenerationResponse(
                'Complete reasoning %s. Final answer: x' % role, completion_tokens=1, logprobs=[-0.1], finish_reason='stop'))
                for role in ('teacher', 'student_1', 'student_2', 'student_3', 'student_4')]
            runner._select(candidates, 'textvqa')
            self.assertEqual(embedder.texts, [c.response.content for c in candidates])
    def test_threshold_is_frozen_in_manifest_and_only_positive_rule_when_no_negatives(self):
        class OpenBackend(Backend):
            def generate(self, system, user, images, sampling):
                if 'Query Augmenter' in system or '<task>' in user:
                    return super().generate(system, user, images, sampling)
                return GenerationResponse('The sign says red.', completion_tokens=1, logprobs=[-0.1], finish_reason='stop')
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); image=root/'image.png'; image.write_bytes(b'img')
            sample=MultimodalSample('1','textvqa','Question?',(str(image),))
            out=root/'out'
            runner=DirectRunner(OpenBackend(), Embedder(), [sample], out, 'input', 'model', 'embed', open_partition='cosine_0_5')
            runner.run()
            row=json.loads((out/'predictions.jsonl').read_text())
            manifest=json.loads((out/'manifest.json').read_text())
            self.assertEqual(manifest['open_partition'],'cosine_0_5')
            self.assertEqual(manifest['open_similarity_threshold'],0.5)
            self.assertEqual([x['kind'] for x in row['written_rules']],['positive'])
            self.assertEqual(row['arms']['tf_ttcl_mm_direct']['negative_roles'],[])
            self.assertIsNone(row['arms']['tf_ttcl_mm_direct']['negative_role'])
            with self.assertRaisesRegex(ValueError, 'config_sha256'):
                DirectRunner(OpenBackend(), Embedder(), [sample], out, 'input', 'model', 'embed').run()

    def test_embedding_device_must_be_explicitly_supported(self):
        from core.multimodal.tf_ttcl_text_embedding import Qwen3TextEmbedder
        with self.assertRaisesRegex(ValueError, 'device'):
            Qwen3TextEmbedder('/unused', device='unknown')

    def test_boxed_result_preserves_explicit_model_answer(self):
        text = 'Reasoning: Read the text.\nFinal answer: LXXXI'
        self.assertEqual(raw_final_answer(text), 'LXXXI')
        self.assertEqual(boxed_final_answer(text), '\\boxed{LXXXI}')
        nested = 'Final answer: \\boxed{\\text{No}}.'
        self.assertEqual(raw_final_answer(nested), '\\text{No}')
        self.assertEqual(boxed_final_answer(nested), '\\boxed{\\text{No}}')
        self.assertEqual(raw_final_answer('Reasoning only'), '')
        with self.assertRaises(ValueError): boxed_final_answer('Reasoning only')
    def test_nested_labels_rejected(self):
        with self.assertRaises(ValueError): reject_labels({'x': [{'answer': 'secret'}]})
    def test_online_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); image = root / 'image.png'; image.write_bytes(b'img')
            samples = [MultimodalSample(str(i), 'scienceqa_img', 'Question?', (str(image),), ('x', 'y')) for i in range(2)]
            out = root / 'out'
            DirectRunner(Backend(), Embedder(), samples, out, 'input', 'model', 'embedding').run()
            rows = [json.loads(x) for x in (out / 'predictions.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['retrieved_rules'], {'positive': [], 'negative': []})
            self.assertTrue(rows[0]['written_rules'])
            self.assertTrue(all(x['sample_index'] == 0 for x in rows[1]['retrieved_rules']['positive']))
            self.assertEqual(rows[0]['arms']['tf_ttcl_mm_direct']['answer'], 'a')
            self.assertEqual(audit(out, 2)['raw_candidate_missing_box'], [])
            self.assertEqual(rows[0]['arms']['greedy']['final_answer'], '\\boxed{A}')
            DirectRunner(Backend(), Embedder(), samples, out, 'input', 'model', 'embedding').run()
            self.assertEqual(len((out / 'predictions.jsonl').read_text().splitlines()), 2)
            with self.assertRaises(ValueError):
                DirectRunner(Backend(), Embedder(), samples, out, 'changed', 'model', 'embedding').run()
            with patch.dict('os.environ', {'MM_TTCL_CONTEXT_LIMIT': '32768'}):
                if json.loads((out / 'manifest.json').read_text())['context_limit'] != 32768:
                    with self.assertRaisesRegex(ValueError, 'config_sha256'):
                        DirectRunner(Backend(), Embedder(), samples, out, 'input', 'model', 'embedding').run()
    def test_incomplete_candidate_stops_and_logs_real_response(self):
        class TruncatedBackend(Backend):
            def __init__(self, reason): super().__init__(); self.reason=reason; self.token_limit=None
            def generate(self,system,user,images,sampling):
                result=super().generate(system,user,images,sampling)
                if sampling.request_logprobs:
                    self.token_limit=sampling.max_tokens; result.finish_reason=self.reason
                return result
        for reason in ('length',None):
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as d:
                root=Path(d); image=root/'image.png'; image.write_bytes(b'img')
                sample=MultimodalSample('1','scienceqa_img','Q?',(str(image),),('x','y')); backend=TruncatedBackend(reason)
                with patch.dict('os.environ',{'MM_TTCL_CANDIDATE_MAX_TOKENS':'1024'}):
                    runner=DirectRunner(backend,Embedder(),[sample],root/'out','input','model','embed')
                    with self.assertRaisesRegex(ValueError,'did not finish normally'): runner.run()
                self.assertEqual(backend.token_limit,1024)
                manifest=json.loads((root/'out/manifest.json').read_text())
                self.assertEqual(manifest['candidate_max_tokens'],1024)
                self.assertTrue(manifest['require_complete_candidates'])
                self.assertEqual(manifest['processed'],0);self.assertIn('finish_reason=',manifest['status'])
                call=json.loads((root/'out/raw_calls.jsonl').read_text().splitlines()[0])
                self.assertEqual(call['response']['finish_reason'],reason)
                self.assertEqual(call['response']['logprobs'],[-0.1,-0.2])
                self.assertFalse((root/'out/predictions.jsonl').exists())

    def test_candidate_limit_is_in_resume_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);image=root/'image.png';image.write_bytes(b'img')
            sample=MultimodalSample('1','scienceqa_img','Q?',(str(image),),('x','y'))
            with patch.dict('os.environ',{'MM_TTCL_CANDIDATE_MAX_TOKENS':'256'}):
                one=DirectRunner(Backend(),Embedder(),[sample],root/'out','in','model','embed')
            with patch.dict('os.environ',{'MM_TTCL_CANDIDATE_MAX_TOKENS':'1024'}):
                two=DirectRunner(Backend(),Embedder(),[sample],root/'out','in','model','embed')
            self.assertNotEqual(one.config_sha,two.config_sha)

    def test_sampled_candidate_length_retries_deterministically(self):
        class FlakySampledBackend(Backend):
            def __init__(self, fail_times: int):
                super().__init__()
                self.fail_times = fail_times
                self.sampled_seeds = []
                self.failed_so_far = 0
            def generate(self, system, user, images, sampling):
                result = super().generate(system, user, images, sampling)
                if sampling.request_logprobs and sampling.temperature > 0:
                    self.sampled_seeds.append(sampling.seed)
                    if self.failed_so_far < self.fail_times:
                        self.failed_so_far += 1
                        result.finish_reason = 'length'
                return result

        with tempfile.TemporaryDirectory() as d:
            root = Path(d); image = root / 'image.png'; image.write_bytes(b'img')
            sample = MultimodalSample('1', 'scienceqa_img', 'Q?', (str(image),), ('x', 'y'))
            backend = FlakySampledBackend(fail_times=1)
            DirectRunner(backend, Embedder(), [sample], root / 'ok', 'input', 'model', 'embed').run()
            self.assertEqual(backend.sampled_seeds[1] - backend.sampled_seeds[0], 1_000_003)
            raw_calls = [json.loads(line) for line in (root / 'ok/raw_calls.jsonl').read_text().splitlines()]
            self.assertEqual(sum(1 for c in raw_calls if c['response']['finish_reason'] == 'length'), 1)
            pred = json.loads((root / 'ok/predictions.jsonl').read_text().splitlines()[0])
            retried = [c for c in pred['arms']['vote_no_rewrite']['calls'] if c.get('length_retry_attempts') == 1]
            self.assertEqual(len(retried), 1)
            self.assertEqual(retried[0]['response']['finish_reason'], 'stop')

        with tempfile.TemporaryDirectory() as d:
            root = Path(d); image = root / 'image.png'; image.write_bytes(b'img')
            sample = MultimodalSample('1', 'scienceqa_img', 'Q?', (str(image),), ('x', 'y'))
            backend = FlakySampledBackend(fail_times=5)
            with self.assertRaisesRegex(ValueError, 'did not finish normally'):
                DirectRunner(backend, Embedder(), [sample], root / 'fail', 'input', 'model', 'embed').run()
            self.assertEqual(len(backend.sampled_seeds), 3)

    def test_missing_ppl_stops_and_records_failure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); image = root / 'image.png'; image.write_bytes(b'img')
            sample = MultimodalSample('1', 'scienceqa_img', 'Q?', (str(image),), ('x', 'y'))
            with self.assertRaises(ValueError):
                DirectRunner(Backend(True), Embedder(), [sample], root / 'out', 'input', 'model', 'embed').run()
            manifest = json.loads((root / 'out/manifest.json').read_text())
            self.assertIn('LogprobUnavailable', manifest['status'])
            self.assertEqual(manifest['processed'], 0)
            calls = [json.loads(line) for line in (root / 'out/raw_calls.jsonl').read_text().splitlines()]
            self.assertEqual(calls[0]['response']['logprobs'], [])

if __name__ == '__main__': unittest.main()
