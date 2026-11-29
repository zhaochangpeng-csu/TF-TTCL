import unittest
from scripts.replay_textvqa_aligned_consensus import ROLES, decide, summarize


def candidate(obs, answer, *, valid=True):
    text = f'Observed: {obs}\nReasoning: inference\nFinal answer: {answer}'
    return {'answer': answer.lower(), 'raw_answer': answer, 'format_ok': valid,
            'response': {'content': text, 'prompt_tokens': 10, 'completion_tokens': 2, 'latency_seconds': 1.0}}


class Evaluator:
    def eval_pred_list(self, items):
        item = items[0]
        return float(item['pred_answer'] in item['gt_answers'])


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        self.c = {name: candidate('unrelated label', 'missing') for name in ROLES}

    def test_cross_view_not_single_view_and_greedy_condition(self):
        self.c['jpeg_1'] = candidate('the label is RED', 'red')
        self.c['jpeg_2'] = candidate('RED on box', 'red')
        self.assertEqual(decide(self.c)['role'], 'greedy')  # one view only
        self.c['unsharp_1'] = candidate('box says red', 'red')
        self.assertEqual(decide(self.c)['role'], 'jpeg_1')
        self.c['greedy'] = candidate('missing is observed', 'missing')
        self.assertEqual(decide(self.c)['reason'], 'greedy_not_in_target_group')

    def test_numbers_yesno_and_invalid_are_excluded(self):
        for name in ('jpeg_1', 'unsharp_1'):
            self.c[name] = candidate('number 123', '123')
        self.assertEqual(decide(self.c)['role'], 'greedy')
        self.c['jpeg_1'] = candidate('label says red', 'red')
        self.c['unsharp_1'] = candidate('label says red', 'red', valid=False)
        self.assertEqual(decide(self.c)['role'], 'greedy')

    def test_rank_view_count_then_votes_then_first_role(self):
        self.c['jpeg_1'] = candidate('red blue', 'red')
        self.c['unsharp_1'] = candidate('red blue', 'red')
        self.c['unsharp_2'] = candidate('red blue', 'blue')
        self.c['contrast_1'] = candidate('red blue', 'blue')
        self.assertEqual(decide(self.c)['role'], 'jpeg_1')
        self.c['contrast_2'] = candidate('red blue', 'blue')
        self.assertEqual(decide(self.c)['role'], 'unsharp_2')

    def test_normalized_same_as_greedy_is_not_an_alternative(self):
        self.c['greedy'] = candidate('red is missing from observation', 'blue')
        self.c['jpeg_1'] = candidate('The BLUE label', 'BLUE')
        self.c['unsharp_1'] = candidate('blue label', 'blue')
        result = decide(self.c)
        self.assertEqual(result['role'], 'greedy')
        self.assertEqual(result['clusters'], [])
        self.c['jpeg_1'] = candidate('The RED label', 'RED')
        self.c['unsharp_1'] = candidate('red label', 'red')
        result = decide(self.c)
        self.assertEqual(result['role'], 'jpeg_1')
        self.assertEqual(result['clusters'][0]['raw_answers'], ['RED', 'red'])
        self.assertEqual(result['clusters'][0]['raw_answer_variants'], ['RED', 'red'])

    def test_scores_and_conditional_token_accounting(self):
        self.c['jpeg_1'] = candidate('box red', 'red')
        self.c['unsharp_1'] = candidate('box red', 'red')
        d = {'sample_index': 0, 'sample_id': '0', 'greedy_group': 'answer_not_in_observed', **decide(self.c)}
        row = {'sample_id': '0', 'candidates': self.c}
        result = summarize([d], [row], [['red'] * 10], Evaluator())
        self.assertEqual(result['paired_gate_minus_greedy']['improved_items'], 1)
        self.assertEqual(result['cross_view_qualified_oracle']['forced_best_improved'], 1)
        self.assertEqual(result['logical_cost']['greedy']['prompt_tokens'], 10)
        self.assertEqual(result['logical_cost']['conditional_gate_or_seven_7_candidate']['prompt_tokens'], 70)


if __name__ == '__main__': unittest.main()
