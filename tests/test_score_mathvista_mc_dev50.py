import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.score_mathvista_mc_dev50 import evaluate
class MathVistaMCScoringTest(unittest.TestCase):
    def test_incomplete_never_opens_labels(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'exit-code').write_text('1')
            with patch('scripts.score_mathvista_mc_dev50.audit_closed',side_effect=AssertionError('called')):
                with self.assertRaisesRegex(ValueError,'not successfully'):evaluate(p,p,p/'source',p/'official')
    def test_failed_audit_never_opens_labels(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'exit-code').write_text('0')
            with patch('scripts.score_mathvista_mc_dev50.audit_closed',side_effect=ValueError('audit failed')):
                with self.assertRaisesRegex(ValueError,'audit failed'):evaluate(p,p,p/'source',p/'official')
    def test_scores_boxed_options_with_disjoint_label_gate(self):
        import hashlib,json
        import pyarrow as pa
        import pyarrow.parquet as pq
        from core.multimodal.tf_ttcl_direct_runner import ARMS
        from scripts.prepare_mathvista_freeform_smoke import sha
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);root=p/'results';run=root/'run';run.mkdir(parents=True);(root/'exit-code').write_text('0');data=p/'input';data.mkdir()
            source=p/'data.parquet';pq.write_table(pa.Table.from_pylist([{'pid':str(i),'answer':'blue'} for i in range(50)]),source);digest=sha(source)
            inputs=[{'id':str(i),'image':'x.png','question':'Q?','choices':['red','blue']} for i in range(50)]
            raw=''.join(json.dumps(x)+'\n' for x in inputs).encode();(data/'inference.jsonl').write_bytes(raw)
            ids=[x['id'] for x in inputs];m={'count':50,'labels_read':False,'inference_sha256':hashlib.sha256(raw).hexdigest(),'source_sha256':digest,'ordered_ids':ids,'image_sha256':['hash']*50};(data/'manifest.json').write_text(json.dumps(m))
            (run/'manifest.json').write_text(json.dumps({'input_sha256':m['inference_sha256'],'ordered_ids':ids,'image_hashes':[['hash']]*50}))
            rows=[]
            for i in range(50):
                arms={a:{'final_answer':'\\boxed{\\text{B}}' if a!='greedy' else '\\boxed{A}'} for a in ARMS};rows.append({'sample_id':str(i),'choices':['red','blue'],'arms':arms,'written_rules':[]})
            (run/'predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows));(run/'raw_calls.jsonl').write_text('')
            with patch('scripts.score_mathvista_mc_dev50.audit_closed',return_value={'labels_read':False}),patch('scripts.score_mathvista_mc_dev50.SOURCE_SHA',digest),patch('scripts.score_mathvista_mc_dev50.load_official_integer_functions',return_value=(lambda letter,choices,*args:choices[ord(letter)-65],lambda x,y:x==y)):
                result=evaluate(root,data,source,p/'official')
            self.assertEqual(result['mean_accuracy']['greedy'],0.0);self.assertEqual(result['mean_accuracy']['tf_ttcl_mm_direct'],1.0)
            self.assertEqual(result['paired_compared_to_full']['greedy']['worse_vs_full'],50)
