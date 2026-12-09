import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.freeze_rule_threshold import freeze

class FreezeThresholdTests(unittest.TestCase):
    def test_freezes_only_completed_disjoint_development_judgments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cal=root/'cal';cal.mkdir();evaluation=root/'eval.jsonl';out=root/'threshold.json'
            manifest={'rule_phase':'calibration','rule_use_verifier':True,'rule_threshold':-1.0,
                      'ordered_ids':['dev'],'dataset':'textvqa','rule_query_mode':'text',
                      'rule_threshold_identity':{'model':'frozen'}}
            (cal/'manifest.json').write_text(json.dumps(manifest))
            row={'sample_id':'dev','rule_memory':{'records':[
                {'top_k':True,'verification':True,'rule_id':'p','similarity':.8},
                {'top_k':True,'verification':False,'rule_id':'n','similarity':.2},
                {'top_k':True,'verification':None,'rule_id':'u','similarity':.6}]}}
            (cal/'predictions.jsonl').write_text(json.dumps(row)+'\n')
            evaluation.write_text(json.dumps({'id':'heldout','image':'a.jpg','question':'Q?'})+'\n')
            with patch('scripts.freeze_rule_threshold.audit',return_value={}):
                result=freeze(cal,evaluation,out)
            self.assertEqual(result.value,.8);self.assertTrue(out.exists())
            obj=json.loads(out.read_text());self.assertEqual(len(obj['evidence']['records']),2)
            evaluation.write_text(json.dumps({'id':'dev','image':'a.jpg','question':'Q?'})+'\n')
            with patch('scripts.freeze_rule_threshold.audit',return_value={}):
                with self.assertRaisesRegex(ValueError,'overlap'):freeze(cal,evaluation,root/'different.json')
            evaluation.write_text(json.dumps({'id':'heldout','image':'a.jpg','question':'Q?','answers':['secret']})+'\n')
            with patch('scripts.freeze_rule_threshold.audit',return_value={}):
                with self.assertRaisesRegex(ValueError,'Label-bearing'):freeze(cal,evaluation,root/'labels.json')

if __name__=='__main__':unittest.main()
