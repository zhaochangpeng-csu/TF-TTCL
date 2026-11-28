import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from core.multimodal.textvqa_view_control import ARMS, vote
from scripts.score_textvqa_view_control import INPUT_SHA, MANIFEST_SHA, score, score_records


class Evaluator:
    def eval_pred_list(self, records):
        row = records[0]
        return float(row['pred_answer'] == row['gt_answers'][0])


def row(valid=True):
    calls = {}
    for name in ('greedy', 'jpeg_1', 'jpeg_2', 'png_1', 'png_2',
                 'unsharp_1', 'unsharp_2', 'contrast_1', 'contrast_2'):
        raw = 'red/blue' if name.startswith('unsharp') else 'blue'
        calls[name] = {'name': name, 'raw_answer': raw,
                       'answer': 'redblue' if raw == 'red/blue' else 'blue',
                       'format_ok': valid}
    arms = {arm: vote([calls['greedy'], calls[arm+'_1'], calls[arm+'_2']])
            for arm in ('jpeg', 'png', 'unsharp', 'contrast')}
    arms['mixed'] = vote([calls['greedy'], calls['unsharp_1'], calls['contrast_2']])
    return {'sample_index': 0, 'sample_id': 'x', 'labels_read': False,
            'candidates': calls, 'arms': arms}


class ViewScoringTests(unittest.TestCase):
    def test_raw_selected_answer_is_not_historical_normalization(self):
        result, contrasts = score_records([row()], [['red/blue'] * 10], Evaluator())
        self.assertEqual(result['raw_extracted']['unsharp']['mean'], 1.0)
        self.assertEqual(result['recorded_normalized']['unsharp']['mean'], 0.0)
        self.assertEqual(result['raw_extracted']['jpeg']['mean'], 0.0)
        self.assertEqual(contrasts['raw_extracted']['unsharp_minus_png']['improved_items'], 1)

    def test_fallback_and_candidate_integrity(self):
        fixture = row(valid=False)
        result, _ = score_records([fixture], [['blue'] * 10], Evaluator())
        self.assertEqual(result['raw_extracted']['unsharp']['all_candidates_invalid_fallbacks'], 1)
        self.assertEqual(result['raw_extracted']['unsharp']['mean'], 1.0)
        fixture['arms']['jpeg']['selected_name'] = 'not-a-candidate'
        with self.assertRaisesRegex(ValueError, 'selected candidate'):
            score_records([fixture], [['blue'] * 10], Evaluator())

    def test_smoke_is_never_scored(self):
        with self.assertRaisesRegex(ValueError, '400-item'):
            score(SimpleNamespace(count=20), [], {}, Evaluator(), expected_fingerprint='fixed')

    def test_failed_audit_does_not_read_labels(self):
        class ProtectedLabels:
            def read_bytes(self):
                raise AssertionError('labels were opened before audit')
        a = SimpleNamespace(count=400, inference=Path('/inference'),
            subset_manifest=Path('/manifest'), subset_manifest_sha256=MANIFEST_SHA,
            labels=ProtectedLabels(), output_root=Path('/output'), shard_count=2)
        def digest(path):
            return INPUT_SHA if path == a.inference else MANIFEST_SHA
        with patch('scripts.score_textvqa_view_control.sha256_file', side_effect=digest):
            with self.assertRaisesRegex(ValueError, 'audit failed'):
                score(a, [object()] * 400, {'inference_sha256': INPUT_SHA}, Evaluator(),
                      audit_fn=lambda *args: (_ for _ in ()).throw(ValueError('audit failed')),
                      expected_fingerprint='fixed')

    def test_audited_source_identity_mismatch_rejects_before_labels(self):
        class ProtectedLabels:
            def read_bytes(self):
                raise AssertionError('labels were opened before identity check')
        a = SimpleNamespace(count=400, inference=Path('/inference'),
            subset_manifest=Path('/manifest'), subset_manifest_sha256=MANIFEST_SHA,
            labels=ProtectedLabels(), output_root=Path('/output'), shard_count=2,
            weight_manifest=Path('/weights'), stack_id='stack', seed=0)
        def digest(path):
            return {a.inference: INPUT_SHA, a.subset_manifest: MANIFEST_SHA,
                    a.weight_manifest: 'weights'}[path]
        audit = lambda *args: ({'status': 'passed', 'count': 400, 'labels_read': False,
                                'memory_enabled': False, 'common_config': {}}, [])
        with patch('scripts.score_textvqa_view_control.sha256_file', side_effect=digest):
            with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                score(a, [object()] * 400, {'inference_sha256': INPUT_SHA}, Evaluator(),
                      audit_fn=audit, expected_fingerprint='fixed')


if __name__ == '__main__':
    unittest.main()
