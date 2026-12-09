import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scripts.score_rewrite_dev400 import evaluate, gate

class UnreadableLabels:
    def read_text(self, *args, **kwargs):
        raise AssertionError('Label metadata read before all predictions finished')

class TestOfflineGate(unittest.TestCase):
    def test_failed_prediction_gate_prevents_label_access(self):
        args = SimpleNamespace(root=Path('/unused'), baseline=Path('/unused'), text_manifest=UnreadableLabels())
        with patch('scripts.score_rewrite_dev400.gate', side_effect=ValueError('incomplete')):
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                evaluate(args)

    def test_incomplete_parent_exit_blocks_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, baseline = Path(tmp) / 'run', Path(tmp) / 'baseline'
            root.mkdir(); baseline.mkdir()
            (root / 'exit-code').write_text('1')
            (baseline / 'exit-code').write_text('0')
            with self.assertRaisesRegex(ValueError, 'complete parent'):
                gate(root, baseline)

if __name__ == '__main__': unittest.main()
