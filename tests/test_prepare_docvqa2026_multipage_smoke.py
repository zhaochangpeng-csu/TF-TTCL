import hashlib,json,tempfile,unittest
from pathlib import Path
from PIL import Image
from scripts.prepare_docvqa2026_multipage_smoke import prepare
from scripts.run_mm_direct import load_samples
class PrepareDocVQAMultiplePages(unittest.TestCase):
    def test_preserves_all_pages_and_never_materializes_labels(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);images=root/'source_images';images.mkdir();paths=[]
            for i in range(3):
                temp=images/f'{i}.png';Image.new('RGB',(56,56),(i*40,0,0)).save(temp)
                digest=hashlib.sha256(temp.read_bytes()).hexdigest();dst=images/(digest+'.png');temp.rename(dst);paths.append('images/'+dst.name)
            rows=[{'id':str(i),'question':'Which value?','choices':[],'image_paths':paths[:i+2],'page_count':i+2,'doc_id':str(i)} for i in range(2)]
            public=root/'public.jsonl';public.write_text(''.join(json.dumps(x)+'\n' for x in rows));source=root/'source.json';source.write_text(json.dumps({'inference_sha256':hashlib.sha256(public.read_bytes()).hexdigest()}))
            m=prepare(public,images,source,root/'out',count=2);self.assertFalse(m['labels_read']);self.assertEqual(m['page_counts'],[2,3])
            samples=load_samples(root/'out/inference.jsonl',root/'out/images','docvqa',2)
            self.assertEqual([len(s.image_paths) for s in samples],[2,3]);self.assertEqual([Path(x).name for x in samples[1].image_paths],[Path(x).name for x in paths])
            rows[0]['answers']=['label'];public.write_text(''.join(json.dumps(x)+'\n' for x in rows));source.write_text(json.dumps({'inference_sha256':hashlib.sha256(public.read_bytes()).hexdigest()}))
            with self.assertRaises(ValueError):prepare(public,images,source,root/'other',count=2)
