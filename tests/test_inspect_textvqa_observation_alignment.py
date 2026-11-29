import unittest

from scripts.inspect_textvqa_observation_alignment import classify, grouped_records, summarize, tokens


def response(observed, answer):
    return f'Observed: {observed}\nReasoning: Visible evidence.\nFinal answer: {answer}'


class Evaluator:
    def eval_pred_list(self, items):
        item = items[0]
        return float(item['pred_answer'] in item['gt_answers'])


class AlignmentTests(unittest.TestCase):
    def test_contiguous_tokens_and_unicode(self):
        self.assertEqual(classify(response('The FIRESTONE-WALKER 805 label', 'Firestone Walker')), 'answer_in_observed')
        self.assertEqual(classify(response('The Firestone 805 label', 'Firestone Walker')), 'answer_not_in_observed')
        self.assertEqual(classify(response('There is a bus 150', 'bus 15')), 'answer_not_in_observed')
        self.assertEqual(tokens('ＣＡＦÉ, model-1'), ['café', 'model', '1'])

    def test_explicit_categories_and_bad_structure(self):
        for value in ('Yes', 'NO.'):
            self.assertEqual(classify(response('Answer not visible', value)), 'yes_no')
        for value in ('1,000', '12.75', '-7'):
            self.assertEqual(classify(response('number text', value)), 'numeric')
        for value in ('', 'Observed: label\nFinal answer: label',
                      'Observed: x\nReasoning: y\nFinal answer: a\nFinal answer: b'):
            self.assertEqual(classify(value), 'unparseable')

    def test_aggregate_scores_do_not_mutate_source(self):
        def row(i, obs, ans):
            return {'sample_index': i, 'sample_id': str(i), 'labels_read': False,
                    'candidates': {'greedy': {'raw_answer': ans, 'response': {'content': response(obs, ans)}}}}
        rows = [row(0, 'red car', 'red'), row(1, 'blue car', 'red')]
        records = [{'sample_index': i, 'sample_id': str(i), 'group': classify(r['candidates']['greedy']['response']['content'])} for i, r in enumerate(rows)]
        report = summarize(records, rows, [['red'] * 10, ['blue'] * 10], Evaluator())
        self.assertEqual(report['answer_in_observed'], {'n': 1, 'mmf_mean': 1.0})
        self.assertEqual(report['answer_not_in_observed'], {'n': 1, 'mmf_mean': 0.0})
        records[1]['sample_id'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'Misaligned'):
            summarize(records, rows, [['red'] * 10, ['blue'] * 10], Evaluator())

    def test_group_generation_requires_complete_ordered_stream(self):
        with self.assertRaisesRegex(ValueError, '400-item'):
            grouped_records([])
        rows = [{'sample_index': i, 'sample_id': str(i), 'labels_read': False,
                 'candidates': {'greedy': {'response': {'content': response('a blue car', 'blue')}}}}
                for i in range(400)]
        self.assertEqual(len(grouped_records(rows)), 400)
        rows[5]['labels_read'] = True
        with self.assertRaisesRegex(ValueError, 'label boundary'):
            grouped_records(rows)


if __name__ == '__main__': unittest.main()
