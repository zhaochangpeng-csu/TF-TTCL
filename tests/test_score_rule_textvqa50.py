import json,sys,tempfile,types,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scripts.score_rule_textvqa50 import evaluate,NAMES
from core.multimodal.tf_ttcl_direct_runner import ARMS

class RuleScoreTests(unittest.TestCase):
    def test_all_prediction_gate_precedes_source_and_targets(self):
        args=SimpleNamespace(root=Path('/unused'),splits=Path('/unused'))
        with patch('scripts.score_rule_textvqa50.gate',side_effect=ValueError('not done')):
            with self.assertRaisesRegex(ValueError,'not done'):evaluate(args)

    def test_scoring_projects_only_target_columns_after_gate_and_pairs_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);ids=[str(i) for i in range(50)];rows={}
            for name in NAMES:
                p=root/name/'run';p.mkdir(parents=True)
                (p/'raw_calls.jsonl').write_text(json.dumps({'sample_index':0,'response':{'prompt_tokens':2,'completion_tokens':1,'latency_seconds':.5}})+'\n')
                rows[name]=[]
                for i,qid in enumerate(ids):
                    answer='a' if name=='textvqa_baseline' or (name=='textvqa_text_image_text' and i<25) else 'b'
                    rows[name].append({'sample_id':qid,'arms':{arm:{'final_answer':'Final answer: '+answer} for arm in ARMS}})
            manifest={'expected_source_sha256':'checked','splits':{'evaluation':{'ids':ids}}};state={'gate':False}
            def gate(*args):state['gate']=True;return manifest,rows,{}
            def checked_sha(path):self.assertTrue(state['gate']);return 'checked'
            class Dataset:
                def to_pylist(self):return [{'question_id':int(qid),'answers':['a']*10} for qid in ids]
            def read_table(path,columns):self.assertTrue(state['gate']);self.assertEqual(columns,['question_id','answers']);return Dataset()
            class Evaluator:
                def eval_pred_list(self,preds):return float(preds[0]['pred_answer']==preds[0]['gt_answers'][0])
            pyarrow=types.ModuleType('pyarrow');parquet=types.ModuleType('pyarrow.parquet');parquet.read_table=read_table;pyarrow.parquet=parquet
            args=SimpleNamespace(root=root,splits=root/'splits',source=root/'source',mmf=root/'mmf')
            with patch('scripts.score_rule_textvqa50.gate',side_effect=gate),patch('scripts.score_rule_textvqa50.sha',side_effect=checked_sha),patch('scripts.score_rule_textvqa50.load_mmf',return_value=Evaluator()),patch.dict(sys.modules,{'pyarrow':pyarrow,'pyarrow.parquet':parquet}):
                out=evaluate(args)
            self.assertEqual(out['mean_score']['textvqa_baseline']['tf_ttcl_mm_direct'],1)
            self.assertEqual(out['mean_score']['textvqa_text_image_text']['tf_ttcl_mm_direct'],.5)
            self.assertEqual(out['paired_full_vs_direct_baseline']['textvqa_text_image_text']['mean_delta'],-.5)
            self.assertEqual(out['paired_ablation_vs_text_image_text']['textvqa_ablate_verifier']['mean_delta'],-.5)

if __name__=='__main__':unittest.main()
