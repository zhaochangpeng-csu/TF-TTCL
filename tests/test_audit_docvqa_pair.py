import math, unittest
from scripts.audit_docvqa_pair import validate_selection

class PairAuditTest(unittest.TestCase):
    def test_threshold_selection_and_tampering(self):
        roles=('teacher','student_1','student_2','student_3','student_4')
        calls=[{'role':r,'normalized_answer':r,'response':{'content':r,'prompt_tokens':1,'completion_tokens':1,'logprobs':[-n/10], 'latency_seconds':0.0,'finish_reason':'stop'}} for n,r in enumerate(roles,1)]
        part={'calls':calls,'similarity_ranking':[['student_4',0.9],['student_1',0.5],['student_2',0.2],['student_3',0.1]],
              'positive_roles':['teacher','student_1','student_4'],'negative_roles':['student_2','student_3'],
              'positive_role':'teacher','negative_role':'student_2','positive_ppl':math.exp(.1),'negative_ppl':math.exp(.3),
              'reason':'teacher_raw_cosine_gte_0_5'}
        validate_selection(part,'cosine_0_5')
        part['positive_roles']=['teacher','student_4']
        with self.assertRaises(ValueError):validate_selection(part,'cosine_0_5')
    def test_original_ties_and_empty_negative(self):
        roles=('teacher','student_1','student_2','student_3','student_4')
        calls=[{'role':r,'normalized_answer':r,'response':{'content':r,'prompt_tokens':1,'completion_tokens':1,'logprobs':[-0.1], 'latency_seconds':0.0,'finish_reason':'stop'}} for r in roles]
        p={'calls':calls,'similarity_ranking':[[r,.7] for r in roles[1:]],'positive_roles':list(roles), 'negative_roles':[], 'positive_role':'teacher', 'negative_role':None,'positive_ppl':math.exp(.1),'negative_ppl':None,'reason':'teacher_raw_cosine_gte_0_5'}
        validate_selection(p,'cosine_0_5')
        p.update(positive_roles=list(roles[:3]),negative_roles=list(roles[3:]),negative_role='student_3',negative_ppl=math.exp(.1),reason='teacher_similarity_top_half')
        validate_selection(p,'top_half')
