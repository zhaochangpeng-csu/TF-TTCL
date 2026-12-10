import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.audit_docvqa_multipage_pair import gate
class MultiPagePairAuditTests(unittest.TestCase):
    def test_requires_full_page_order_in_both_streams(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);data=p/'input';data.mkdir();rows=[{'id':str(i),'images':['a','b'],'question':'Q?'} for i in range(20)]
            raw=''.join(json.dumps(x)+'\n' for x in rows).encode();(data/'inference.jsonl').write_bytes(raw)
            source={'labels_read':False,'count':20,'subset':'full multi-page smoke, ordered by estimated visual tokens','inference_sha256':hashlib.sha256(raw).hexdigest(),'ordered_ids':[x['id'] for x in rows],'image_sha256':[['a','b']]*20};(data/'manifest.json').write_text(json.dumps(source));root=p/'results'
            for name in ('top_half','cosine_0_5'):
                folder=root/name;run=folder/'run';run.mkdir(parents=True);(folder/'exit-code').write_text('0')
                m={'labels_read':False,'dataset':'docvqa','open_partition':name,'open_similarity_threshold':None if name=='top_half' else .5,'candidate_max_tokens':1024,'require_complete_candidates':True,'input_sha256':source['inference_sha256'],'ordered_ids':source['ordered_ids'],'image_hashes':source['image_sha256']};(run/'manifest.json').write_text(json.dumps(m))
                preds=[{'arms':{'greedy':{'final_answer':'x'},'vote_no_rewrite':{},'select_no_memory':{},'tf_ttcl_mm_direct':{'negative_roles':[]}},'written_rules':[]} for _ in rows];(run/'predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in preds))
            with patch('scripts.audit_docvqa_multipage_pair.audit',return_value={}),patch('scripts.audit_docvqa_multipage_pair.validate_selection'):
                self.assertFalse(gate(root,data)['labels_read']);f=root/'cosine_0_5/run/manifest.json';m=json.loads(f.read_text());m['image_hashes'][0].reverse();f.write_text(json.dumps(m))
                with self.assertRaisesRegex(ValueError,'Input differs'):gate(root,data)
