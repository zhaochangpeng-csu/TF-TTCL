import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.score_dev400 import evaluate, SCIENCE_LABEL_SHA256
from core.multimodal.tf_ttcl_direct_runner import ARMS

class ScoreGateTests(unittest.TestCase):
    def test_scores_are_paired_after_both_audits(self):
        class Evaluator:
            def eval_pred_list(self, records):
                return float(records[0]['pred_answer'] == records[0]['gt_answers'][0])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / 'exit-code').write_text('0')
            for dataset, answer in [('scienceqa', 'A'), ('textvqa', 'red')]:
                directory = root / dataset; directory.mkdir()
                rows = [{'sample_id': str(i), 'arms': {arm: {'final_answer': '\\boxed{' + answer + '}'}
                                                       for arm in ARMS}} for i in range(400)]
                (directory / 'predictions.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            science = root / 'science.jsonl'; text = root / 'text.jsonl'; manifest = root / 'meta.json'
            science.write_text(''.join(json.dumps({'id': str(i), 'answer': 0, 'choices': ['x', 'y']}) + '\n' for i in range(400)))
            text.write_text(''.join(json.dumps({'id': str(i), 'answers': ['red'] * 10}) + '\n' for i in range(400)))
            manifest.write_text(json.dumps({'labels_sha256': SCIENCE_LABEL_SHA256}))
            with patch('scripts.score_dev400.audit'), patch('scripts.score_dev400.sha', return_value=SCIENCE_LABEL_SHA256), patch('scripts.score_dev400.load_mmf', return_value=Evaluator()):
                result = evaluate(root, science, text, manifest, root / 'unused-mmf')
            self.assertEqual(result['datasets']['scienceqa']['mean_score']['greedy'], 1)
            self.assertEqual(result['datasets']['textvqa']['paired_delta_vs_select_no_memory']['greedy'], 0)
    def test_never_opens_labels_before_completed_streams(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'exit-code').write_text('1')
            with self.assertRaisesRegex(ValueError, 'not completed'):
                evaluate(root, root / 'missing-science', root / 'missing-text', root / 'missing-manifest', root / 'missing-mmf')
            (root / 'exit-code').write_text('0')
            with patch('scripts.score_dev400.audit', side_effect=ValueError('audit failed')):
                with self.assertRaisesRegex(ValueError, 'audit failed'):
                    evaluate(root, root / 'missing-science', root / 'missing-text', root / 'missing-manifest', root / 'missing-mmf')
if __name__ == '__main__': unittest.main()
