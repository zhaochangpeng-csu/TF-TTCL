import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.replay_textvqa_view_selection import NINE, score_records, selections, main


def candidate(name, answer, valid=True):
    return {'name': name, 'answer': answer, 'raw_answer': answer, 'format_ok': valid}


class ViewSelectionTests(unittest.TestCase):
    def candidates(self):
        return {name: candidate(name, 'g' if name == 'greedy' else name) for name in NINE}

    def test_no_override_for_repetition_within_single_view(self):
        c = self.candidates()
        c['jpeg_1']['answer'] = c['jpeg_2']['answer'] = 'x'
        self.assertEqual(selections(c)['roles']['cross_view_gate'], 'greedy')

    def test_cross_view_support_and_deterministic_tie_break(self):
        c = self.candidates()
        c['jpeg_1']['answer'] = c['unsharp_1']['answer'] = 'x'
        c['jpeg_2']['answer'] = c['contrast_1']['answer'] = 'y'
        selected = selections(c)
        self.assertEqual(selected['roles']['cross_view_gate'], 'jpeg_1')
        c['contrast_2']['answer'] = 'y'
        self.assertEqual(selections(c)['roles']['cross_view_gate'], 'jpeg_2')
        c['unsharp_2']['answer'] = 'x'
        c['contrast_2']['answer'] = 'x'
        self.assertEqual(selections(c)['roles']['cross_view_gate'], 'jpeg_1')

    def test_invalid_candidates_and_png_are_excluded(self):
        c = self.candidates()
        for item in c.values(): item['format_ok'] = False
        c['png_1'].update(answer='x', format_ok=True)
        c['jpeg_1'].update(answer='x', format_ok=True)
        out = selections(c)
        self.assertEqual(out['roles']['cross_view_gate'], 'greedy')
        self.assertEqual(out['roles']['seven_vote'], 'jpeg_1')
        c['jpeg_1']['format_ok'] = False
        self.assertEqual(selections(c)['roles']['seven_vote'], 'greedy')

    def test_missing_candidate_rejected_even_with_extra_field(self):
        c = self.candidates(); del c['contrast_2']; c['unrelated'] = candidate('unrelated', 'x')
        with self.assertRaisesRegex(ValueError, 'Missing candidates'): selections(c)

    def test_offline_oracle_is_distinct_from_implementable_gate(self):
        c = self.candidates(); c['jpeg_1']['answer'] = c['jpeg_1']['raw_answer'] = 'truth'
        record = {'sample_index':0, 'sample_id':'x', **selections(c)}
        row = {'sample_index':0, 'sample_id':'x', 'candidates':c}
        class Evaluator:
            def eval_pred_list(self, rows): return float(rows[0]['pred_answer'] in rows[0]['gt_answers'])
        result = score_records([record], [row], [['truth'] * 10], Evaluator())
        self.assertEqual(result['means']['cross_view_gate'], 0)
        self.assertEqual(result['oracle_upper_bound_label_dependent_not_deployable']['seven_mean'], 1)

    def test_selection_stage_rejects_label_arguments_before_audit(self):
        args = ['replay', 'select', '--source', 'a', '--inference', 'b', '--subset-manifest', 'c',
                '--model-path', 'd', '--weight-manifest', 'e', '--selection', 'f',
                '--excluded-inference', 'g', '--labels', 'labels']
        with patch.object(sys, 'argv', args), patch('scripts.replay_textvqa_view_selection.checked_replay') as audit:
            with self.assertRaisesRegex(ValueError, 'forbidden'): main()
            audit.assert_not_called()

    def test_failed_audit_blocks_score_and_label_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = ['replay', 'score', '--source', 'a', '--inference', 'b', '--subset-manifest', 'c',
                    '--model-path', 'd', '--weight-manifest', 'e', '--selection', 'f',
                    '--excluded-inference', 'g', '--labels', 'isolated-labels',
                    '--mmf-evaluator', 'evaluator', '--score-output', str(Path(tmp) / 'score.json')]
            with patch.object(sys, 'argv', args), \
                 patch('scripts.replay_textvqa_view_selection.checked_replay', side_effect=ValueError('audit failed')), \
                 patch('scripts.replay_textvqa_view_selection.load_evaluator') as evaluator, \
                 patch.object(Path, 'read_bytes') as read_bytes:
                with self.assertRaisesRegex(ValueError, 'audit failed'): main()
                evaluator.assert_not_called()
                read_bytes.assert_not_called()


if __name__ == '__main__': unittest.main()
