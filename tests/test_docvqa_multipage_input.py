import json,tempfile,unittest
from pathlib import Path
from scripts.run_mm_direct import load_samples
from core.multimodal.tf_ttcl_direct_runner import DirectRunner
from tests.test_direct_online import Backend,Embedder

class MultiPageInputsTest(unittest.TestCase):
    def test_order_preserved_and_rewrite_must_not_drop_pages(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'a.png').write_bytes(b'a');(root/'b.png').write_bytes(b'b');p=root/'input.jsonl'
            p.write_text(json.dumps({'id':'1','question':'Q?','images':['a.png','b.png']})+'\n')
            samples=load_samples(p,root,'docvqa',1);self.assertEqual(samples[0].image_paths,(str((root/'a.png').resolve()),str((root/'b.png').resolve())))
            with self.assertRaisesRegex(ValueError,'Multiple pages'):load_samples(p,root,'textvqa',1)
            with self.assertRaisesRegex(ValueError,'exactly one'):DirectRunner(Backend(),Embedder(),samples,root/'out','i','m','e',rewrite_mode='image')
    def test_label_and_conflicting_image_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'a.png').write_bytes(b'a');p=root/'input.jsonl'
            for row in ({'id':'1','question':'Q?','images':['a.png'],'answers':['x']},{'id':'1','question':'Q?','images':['a.png'],'image':'a.png'}):
                p.write_text(json.dumps(row)+'\n')
                with self.assertRaises(ValueError):load_samples(p,root,'docvqa',1)
