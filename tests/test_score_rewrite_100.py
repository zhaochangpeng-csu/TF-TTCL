import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from scripts.score_rewrite_100 import audit_capped, evaluate

class TestCappedScore(unittest.TestCase):
    def test_waits_for_all_prediction_gates_before_labels(self):
        class Unreadable:
            def read_text(self): raise AssertionError('label metadata accessed')
        args = SimpleNamespace(root=Path('/unused'), baseline=Path('/unused'), text_manifest=Unreadable())
        with patch('scripts.score_rewrite_100.gate', side_effect=ValueError('incomplete')):
            with self.assertRaisesRegex(ValueError, 'incomplete'): evaluate(args)

    def test_audit_projection_keeps_source_manifest_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            stream = Path(tmp); run = stream/'run'; run.mkdir()
            (stream/'stopped-at-100.json').write_text(json.dumps({'reason':'user_requested_cap','target':100}))
            (stream/'exit-code').write_text('143')
            manifest = {'status':'running','processed':100,'labels_read':False}
            (run/'manifest.json').write_text(json.dumps(manifest))
            (run/'predictions.jsonl').write_text(''.join(json.dumps({'sample_index':i})+'\n' for i in range(100)))
            def fake_audit(view, count):
                m=json.loads((view/'manifest.json').read_text())
                self.assertEqual((m['status'],m['processed'],count), ('completed',100,100))
                return {'samples':count}
            with patch('scripts.score_rewrite_100.audit', side_effect=fake_audit):
                observed, rows, report = audit_capped(stream,100)
            self.assertEqual(observed,manifest)
            self.assertEqual(json.loads((run/'manifest.json').read_text()),manifest)
            self.assertEqual(len(rows),100)
            self.assertEqual(report['samples'],100)
            (stream/'exit-code').write_text('1')
            with self.assertRaisesRegex(ValueError, 'Unexpected worker'): audit_capped(stream,100)

if __name__ == '__main__': unittest.main()
