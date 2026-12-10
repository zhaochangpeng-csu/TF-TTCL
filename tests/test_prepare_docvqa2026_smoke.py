import hashlib,json,tempfile,unittest
from pathlib import Path
from PIL import Image
from scripts.prepare_docvqa2026_smoke import prepare
from scripts.run_mm_direct import load_samples

class DocVQAInputTests(unittest.TestCase):
    def test_single_page_label_free_and_prior_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);images=root/'images';images.mkdir();attempts=root/'attempts';attempts.mkdir();rows=[]
            for i in range(3):
                p=root/f'image{i}.png';Image.new('RGB',(2,2),(i,0,0)).save(p);raw=p.read_bytes();digest=hashlib.sha256(raw).hexdigest();target=images/(digest+'.png');target.write_bytes(raw)
                rows.append({'id':str(i),'question':f'Question {i}?','image_paths':['images/'+target.name],
                             'page_count':1 if i<2 else 2,'doc_id':f'doc{i}','choices':[]})
            public=root/'inference.jsonl';public.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            manifest=root/'manifest.json';manifest.write_text(json.dumps({'inference_sha256':hashlib.sha256(public.read_bytes()).hexdigest(),'revision':'test'}))
            (attempts/'shard-0.jsonl').write_text(json.dumps({'sample_id':'0','labels_read':False})+'\n')
            out=root/'out';m=prepare(public,images,manifest,out,attempts,2)
            self.assertEqual(m['ordered_ids'],['1','0']);self.assertEqual(m['prior_attempt_count'],1)
            self.assertFalse(m['labels_read']);self.assertEqual(m['subset'],'single-page smoke only')
            samples=load_samples(out/'inference.jsonl',out/'images','docvqa',2)
            self.assertEqual([x.question for x in samples],['Question 1?','Question 0?'])
            with self.assertRaises(FileExistsError):prepare(public,images,manifest,out,attempts,2)
    def test_label_bearing_public_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'images').mkdir();(root/'attempts').mkdir();p=root/'input.jsonl';p.write_text(json.dumps({'id':'1','answer':'secret'})+'\n')
            m=root/'manifest.json';m.write_text(json.dumps({'inference_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}))
            with self.assertRaisesRegex(ValueError,'Label-bearing'):
                prepare(p,root/'images',m,root/'out',root/'attempts',1)
            self.assertFalse((root/'out').exists())
if __name__=='__main__':unittest.main()
