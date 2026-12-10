import math,unittest
from scripts.audit_mathvista_mc import validate_selection
class AuditMathVistaMCTest(unittest.TestCase):
    def test_tied_clusters_selects_minimum_ppl_and_detects_tampering(self):
        roles=('teacher','student_1','student_2','student_3','student_4');answers=('a','a','b','b','c');nll=(2,3,4,1,5)
        calls=[{'role':r,'normalized_answer':a,'response':{'content':a,'prompt_tokens':0,'completion_tokens':1,'logprobs':[-x],'latency_seconds':0,'finish_reason':'stop'}} for r,a,x in zip(roles,answers,nll)]
        part={'calls':calls,'positive_roles':['student_2','student_3'],'negative_roles':['teacher','student_1','student_4'],
              'positive_role':'student_3','negative_role':'teacher','positive_ppl':math.exp(1),'negative_ppl':math.exp(2),'reason':'tied_cluster_min_ppl'}
        self.assertEqual(validate_selection(part).positive.role,'student_3');part['negative_role']='student_4'
        with self.assertRaises(ValueError):validate_selection(part)
