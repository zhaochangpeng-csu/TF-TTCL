import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scripts.score_threshold50 import evaluate, gate, NAMES

class ThresholdScoreTests(unittest.TestCase):
    def test_inference_gate_blocks_label_metadata(self):
        class Unreadable:
            def read_text(self): raise AssertionError('opened label metadata too early')
        args=SimpleNamespace(root=Path('/unused'),text_manifest=Unreadable())
        with patch('scripts.score_threshold50.gate', side_effect=ValueError('incomplete')):
            with self.assertRaisesRegex(ValueError,'incomplete'): evaluate(args)

    def test_rejects_unpaired_input_ids_before_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'exit-code').write_text('0')
            for name in NAMES:
                stream=root/name; run=stream/'run'; run.mkdir(parents=True)
                (stream/'exit-code').write_text('0')
                threshold=name!='textvqa_top_half'
                manifest={'labels_read':False,'embedding_device':'cuda','embedding_cpu_threads':4,
                    'open_partition':'cosine_0_5' if threshold else 'top_half',
                    'open_similarity_threshold':0.5 if threshold else None,
                    'ordered_ids':['wrong' if name=='textvqa_cosine_0_5' else 'right'], 'image_hashes':[['hash']]}
                (run/'manifest.json').write_text(json.dumps(manifest))
                (run/'predictions.jsonl').write_text('{}\n')
            with patch('scripts.score_threshold50.audit',return_value={}):
                with self.assertRaisesRegex(ValueError,'paired inputs'): gate(root)

if __name__=='__main__': unittest.main()
