import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.score_mathvista_pair20 import evaluate,load_official_integer_functions
class MathVistaScoreTests(unittest.TestCase):
    def test_never_touches_source_or_labels_if_audit_fails(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'exit-code').write_text('0')
            with patch('scripts.score_mathvista_pair20.gate',side_effect=ValueError('bad audit')):
                with self.assertRaisesRegex(ValueError,'bad audit'):evaluate(root,root,root/'source',root/'evaluator')
    def test_rejects_modified_official_source(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'wrong';p.write_text('def normalize_extracted_answer(): pass')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):load_official_integer_functions(p)
