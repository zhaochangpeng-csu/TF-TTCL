import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from scripts.score_docvqa_multipage_pair20 import evaluate, short_answer, load_target_subset
class OfflineScoreTests(unittest.TestCase):
    def test_extract_box_and_unchanged_input(self):
        raw='Reasoning. Final answer: \\boxed{24 kg}'
        self.assertEqual(short_answer(raw),'24 kg')
        self.assertEqual(raw,'Reasoning. Final answer: \\boxed{24 kg}')
    def test_does_not_touch_target_when_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'exit-code').write_text('1')
            with patch('scripts.score_docvqa_multipage_pair20.gate',side_effect=AssertionError('audit called')):
                with self.assertRaisesRegex(ValueError,'not passed'):evaluate(p,p,p/'no-meta',p/'no-label',p/'no-eval')
    def test_does_not_touch_target_if_pair_audit_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'exit-code').write_text('0')
            with patch('scripts.score_docvqa_multipage_pair20.gate',side_effect=ValueError('audit failure')):
                with self.assertRaisesRegex(ValueError,'audit failure'):evaluate(p,p,p/'no-meta',p/'no-label',p/'no-eval')
    def test_scores_paired_answers_after_gate(self):
        import hashlib, json
        from core.multimodal.tf_ttcl_direct_runner import ARMS
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);root=p/'results';root.mkdir();(root/'exit-code').write_text('0')
            data=p/'input';data.mkdir();targets=p/'targets.jsonl'
            targets.write_text(''.join(json.dumps({'id':str(i),'answers':['24 kg']})+'\n' for i in range(20)))
            source=p/'source.json';source.write_text(json.dumps({'targets_sha256':hashlib.sha256(targets.read_bytes()).hexdigest()}))
            (data/'manifest.json').write_text(json.dumps({'source_manifest_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'documents':8,'ordered_ids':[str(i) for i in range(20)]}))
            for name in ('top_half','cosine_0_5'):
                run=root/name/'run';run.mkdir(parents=True)
                rows=[]
                for i in range(20):
                    text='Final answer: \\boxed{24 kg}' if name=='top_half' else 'Final answer: \\boxed{25 kg}'
                    arms={arm:{'final_answer':text} for arm in ARMS};arms['tf_ttcl_mm_direct']['negative_roles']=[]
                    rows.append({'sample_id':str(i),'arms':arms,'written_rules':[]})
                (run/'predictions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows));(run/'raw_calls.jsonl').write_text('')
            def fake_evaluator(raw,target):return (raw=='FINAL ANSWER: 24 kg' and target==['24 kg'],raw)
            with patch('scripts.score_docvqa_multipage_pair20.gate',return_value={'labels_read':False}), patch('scripts.score_docvqa_multipage_pair20.load_evaluator',return_value=fake_evaluator):
                out=evaluate(root,data,source,targets,p/'eval')
            self.assertEqual(out['mean_accuracy']['top_half']['greedy'],1.0)
            self.assertEqual(out['paired_delta_cosine_minus_top_half']['greedy'],-1.0)
            self.assertEqual(out['statistics']['top_half']['no_negative_full_selection'],20)

    def test_materializes_only_requested_target_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'targets.jsonl'
            p.write_text('{"answers":["x"],"id":"wanted"}\n{"answers":not-json,"id":"other"}\n')
            self.assertEqual(load_target_subset(p,['wanted']),{'wanted':['x']})
            with self.assertRaisesRegex(ValueError,'Target IDs'):load_target_subset(p,['missing'])
