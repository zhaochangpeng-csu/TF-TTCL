import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.audit_mathvista_pair import gate

class AuditMathVistaPairTests(unittest.TestCase):
    def test_pair_requires_matching_inputs_and_configuration(self):
        for count in (20,50):
            with self.subTest(count=count),tempfile.TemporaryDirectory() as d:
                p=Path(d);data=p/'input';data.mkdir();rows=[{'id':str(i),'image':'x.png','question':'How many?'} for i in range(count)]
                raw=''.join(json.dumps(x)+'\n' for x in rows).encode();(data/'inference.jsonl').write_bytes(raw)
                subset='first 20 integer free-form questions without unit or precision' if count==20 else '50 integer free-form questions disjoint from prior smoke'
                source={'labels_read':False,'count':count,'subset':subset,'inference_sha256':hashlib.sha256(raw).hexdigest(),'ordered_ids':[x['id'] for x in rows],'image_sha256':['hash']*count}
                (data/'manifest.json').write_text(json.dumps(source));out=p/'results'
                for name in ('top_half','cosine_0_5'):
                    folder=out/name;run=folder/'run';run.mkdir(parents=True);(folder/'exit-code').write_text('0')
                    m={'labels_read':False,'dataset':'mathvista_freeform','open_partition':name,'open_similarity_threshold':0.5 if name=='cosine_0_5' else None,
                       'candidate_max_tokens':1024,'require_complete_candidates':True,'input_sha256':source['inference_sha256'],'ordered_ids':source['ordered_ids'],'image_hashes':[['hash']]*count,'model_revision':'same'}
                    (run/'manifest.json').write_text(json.dumps(m));pred=[{'arms':{'greedy':{'final_answer':'x'},'vote_no_rewrite':{},'select_no_memory':{},'tf_ttcl_mm_direct':{'negative_roles':[]}},'written_rules':[]} for _ in range(count)]
                    (run/'predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in pred))
                with patch('scripts.audit_mathvista_pair.audit',return_value={}) as audit,patch('scripts.audit_mathvista_pair.validate_selection'):
                    self.assertFalse(gate(out,data,count)['labels_read']);self.assertTrue(all(call.args[1]==count for call in audit.call_args_list))
                    path=out/'cosine_0_5/run/manifest.json';m=json.loads(path.read_text());m['model_revision']='different';path.write_text(json.dumps(m))
                    with self.assertRaisesRegex(ValueError,'configuration mismatch'):gate(out,data,count)
