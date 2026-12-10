import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.score_mathvista_pair20 import evaluate,load_official_integer_functions
class MathVistaScoreTests(unittest.TestCase):
    def test_never_touches_source_or_labels_if_audit_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'exit-code').write_text('0');(root/'manifest.json').write_text('{\"count\":20}')
            with patch('scripts.score_mathvista_pair20.gate',side_effect=ValueError('bad audit')):
                with self.assertRaisesRegex(ValueError,'bad audit'):evaluate(root,root,root/'source',root/'evaluator')
    def test_rejects_modified_official_source(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'wrong';p.write_text('def normalize_extracted_answer(): pass')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):load_official_integer_functions(p)
    def test_scores_only_after_gate_and_keeps_unparsed(self):
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq
        from core.multimodal.tf_ttcl_direct_runner import ARMS
        from scripts.prepare_mathvista_freeform_smoke import sha
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);root=p/'results';root.mkdir();(root/'exit-code').write_text('0');data=p/'input';data.mkdir()
            source=p/'fixture.parquet';pq.write_table(pa.Table.from_pylist([{'pid':str(i),'answer':'3'} for i in range(20)]),source)
            digest=sha(source);(data/'manifest.json').write_text(json.dumps({'source_sha256':digest,'count':20,'ordered_ids':[str(i) for i in range(20)]}))
            for name in ('top_half','cosine_0_5'):
                run=root/name/'run';run.mkdir(parents=True);text='3' if name=='top_half' else '3 kg'
                rows=[]
                for i in range(20):
                    arms={a:{'final_answer':text} for a in ARMS};arms['tf_ttcl_mm_direct']['negative_roles']=[]
                    rows.append({'sample_id':str(i),'arms':arms,'written_rules':[]})
                (run/'predictions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows));(run/'raw_calls.jsonl').write_text('')
            def normalize(s,*args):return str(int(s)) if s.isdigit() else None
            with patch('scripts.score_mathvista_pair20.gate',return_value={'labels_read':False}),patch('scripts.score_mathvista_pair20.SOURCE_SHA',digest),patch('scripts.score_mathvista_pair20.load_official_integer_functions',return_value=(normalize,lambda a,b:a==b)):
                result=evaluate(root,data,source,p/'not-opened')
            self.assertEqual(result['mean_accuracy']['top_half']['greedy'],1.0)
            self.assertEqual(result['paired_delta_cosine_minus_top_half']['greedy'],-1.0)
            self.assertEqual(result['statistics']['cosine_0_5']['unparsed']['greedy'],20)
            input_manifest=json.loads((data/'manifest.json').read_text());input_manifest['ordered_ids'].append('missing')
            (data/'manifest.json').write_text(json.dumps(input_manifest))
            with patch('scripts.score_mathvista_pair20.gate',return_value={'labels_read':False}),patch('scripts.score_mathvista_pair20.SOURCE_SHA',digest),patch('scripts.score_mathvista_pair20.load_official_integer_functions',return_value=(normalize,lambda a,b:a==b)):
                with self.assertRaisesRegex(ValueError,'Target IDs'):evaluate(root,data,source,p/'not-opened')
