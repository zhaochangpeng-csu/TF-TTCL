import json,sys,tempfile,types,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scripts.score_rule_scienceqa50 import evaluate,NAMES
from core.multimodal.tf_ttcl_direct_runner import ARMS

class RuleScienceScoreTests(unittest.TestCase):
    def test_no_targets_before_all_predictions_pass_gate(self):
        args=SimpleNamespace(root=Path('/unused'),splits=Path('/unused'))
        with patch('scripts.score_rule_scienceqa50.gate',side_effect=ValueError('not done')):
            with self.assertRaisesRegex(ValueError,'not done'):evaluate(args)

    def test_projected_targets_and_paired_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); ids=[str(i) for i in range(50)];runs={}
            for name in NAMES:
                p=root/name/'run';p.mkdir(parents=True)
                (p/'raw_calls.jsonl').write_text(json.dumps({'response':{'prompt_tokens':2,'completion_tokens':1,'latency_seconds':.5}})+'\n')
                runs[name]=[]
                for i,qid in enumerate(ids):
                    answer='A' if name in ('scienceqa_img_baseline','scienceqa_img_ablate_verifier') or (name=='scienceqa_img_text_image_text' and i<25) else 'B'
                    final='' if name=='scienceqa_img_ablate_verifier' and i==0 else '\\\\boxed{'+answer+'}'
                    runs[name].append({'sample_id':qid,'arms':{arm:{'final_answer':final} for arm in ARMS}})
            split=root/'splits'/'evaluation';split.mkdir(parents=True)
            (split/'inference.jsonl').write_text(''.join(json.dumps({'id':i,'choices':['a','b']})+'\n' for i in ids))
            manifest={'source_sha256':'checked','splits':{'evaluation':{'ids':ids}}};state={'gate':False}
            def gate(*args,**kwargs):state['gate']=True;return manifest,runs,{}
            def checked_sha(path):self.assertTrue(state['gate']);return 'checked'
            class Dataset:
                def to_pylist(self):return [{'id':qid,'answer':0} for qid in ids]
            def parse_options(*,explicit_schema,unexpected_field_behavior):
                self.assertEqual(explicit_schema,[('id','str'),('answer','int')]);self.assertEqual(unexpected_field_behavior,'ignore');return 'options'
            def read_json(path,parse_options):self.assertTrue(state['gate']);self.assertEqual(parse_options,'options');return Dataset()
            pa=types.ModuleType('pyarrow');pa.schema=lambda x:x;pa.string=lambda:'str';pa.int64=lambda:'int'
            paj=types.ModuleType('pyarrow.json');paj.ParseOptions=parse_options;paj.read_json=read_json;pa.json=paj
            args=SimpleNamespace(root=root,splits=root/'splits',source=root/'source')
            with patch('scripts.score_rule_scienceqa50.gate',side_effect=gate),patch('scripts.score_rule_scienceqa50.sha',side_effect=checked_sha),patch.dict(sys.modules,{'pyarrow':pa,'pyarrow.json':paj}):
                out=evaluate(args)
            self.assertEqual(out['mean_score']['scienceqa_img_baseline']['tf_ttcl_mm_direct'],1)
            self.assertEqual(out['mean_score']['scienceqa_img_text_image_text']['tf_ttcl_mm_direct'],.5)
            self.assertEqual(out['mean_score']['scienceqa_img_ablate_verifier']['tf_ttcl_mm_direct'],.98)
            self.assertEqual(out['paired_full_vs_direct_baseline']['scienceqa_img_text_image_text']['mean_delta'],-.5)
if __name__=='__main__':unittest.main()
