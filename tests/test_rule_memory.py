import json
import tempfile
import unittest
from pathlib import Path
from core.multimodal.rule_memory import FrozenThreshold, RuleEntry, OnlineRuleStore, create_rule, image_sha, retrieve, validate_and_inject, freeze_development_threshold, load_frozen_threshold, assert_no_source_question, assert_no_specific_question_literal

class RuleMemoryTests(unittest.TestCase):
    def make_call(self, role, image, content='Reasoning: inspect the image. Answer: A'):
        return {'role':role,'image_paths':[str(image)],'image_hashes':[image_sha(str(image))],
                'response':{'content':content}}

    def test_store_only_rule_text_or_selected_candidate_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); teacher=root/'original.png'; student=root/'rewritten.png'
            teacher.write_bytes(b'original'); student.write_bytes(b'altered')
            common=dict(kind='positive',sample_index=2,condition='Map questions',instruction='Inspect the highlighted region',
                        vector=(1,0),original_question='What is the capital?')
            for role,path in [('teacher',teacher),('student_1',student)]:
                call=self.make_call(role,path)
                full=create_rule(rule_id='r'+role,source_role=role,candidate_call=call,store='evidence',**common)
                self.assertEqual(full.image_path,str(path)); self.assertEqual(full.image_hash,image_sha(str(path)))
                self.assertEqual(full.trajectory,call['response']['content'])
                self.assertNotIn('question',full.to_dict()); self.assertNotIn('what is the capital?',json.dumps(full.to_dict()).lower())
                self.assertEqual(RuleEntry.from_dict(full.to_dict()),full)
                text=create_rule(rule_id='t'+role,source_role=role,candidate_call=call,store='text',**common)
                self.assertTrue({'image_path','image_hash','trajectory'}.isdisjoint(text.to_dict()))
                self.assertEqual(text.text,'适用条件：Map questions；规则：Inspect the highlighted region')
            with self.assertRaisesRegex(ValueError,'source'):
                create_rule(rule_id='bad',source_role='teacher',candidate_call=self.make_call('student_1',student),store='evidence',**common)
            bad=self.make_call('student_1',student);bad['image_hashes']=['0'*64]
            with self.assertRaisesRegex(ValueError,'hash'):
                create_rule(rule_id='bad',source_role='student_1',candidate_call=bad,store='evidence',**common)
            common['condition']='What is the capital?'
            with self.assertRaisesRegex(ValueError,'question'):
                create_rule(rule_id='bad',source_role='teacher',candidate_call=self.make_call('teacher',teacher),store='text',**common)
            with self.assertRaisesRegex(ValueError,'unexpected'):
                RuleEntry.from_dict({**full.to_dict(),'question':'secret'})

    def test_question_guard_handles_punctuation_and_embedded_clause(self):
        question='is the word rich mentioned to the left?'
        with self.assertRaisesRegex(ValueError, 'repeats'):
            assert_no_source_question("Condition: Is the word 'rich' mentioned to the left", question)
        with self.assertRaisesRegex(ValueError, 'question mark'):
            assert_no_source_question('Reasoning: Is that true?', question)
        with self.assertRaisesRegex(ValueError, 'repeats'):
            assert_no_source_question('Where is the cat located', 'Context: photo\n\nQuestion:\nWhere is the cat located?')
        assert_no_source_question('For visual text tasks, inspect the requested region', question)

    def test_specific_ocr_targets_not_saved_as_rules(self):
        question='is the word rich mentioned to the left?'
        with self.assertRaisesRegex(ValueError, 'specific literal'):
            assert_no_specific_question_literal("The word 'rich' appears; rich should not appear in the left position", question)
        assert_no_specific_question_literal('For visual text questions, inspect the requested region', question)
        assert_no_specific_question_literal('Compare the climate and weather patterns', 'Does this describe weather or climate?')

    def test_empty_box_abstention_requires_the_actual_selected_response(self):
        from scripts.audit_rule_memory import explicit_empty_box_abstention
        call={'role':'teacher','response':{'content':'Unable to tell.\nFinal answer: \\boxed{}','finish_reason':'stop'}}
        part={'final_answer':'','answer':'','positive_role':'teacher','calls':[call]}
        self.assertEqual(explicit_empty_box_abstention(part,'tf_ttcl_mm_direct'),'teacher')
        for content,finish in [('No answer','stop'),('Final answer: \\boxed{A}','stop'),('Final answer: \\boxed{}','length')]:
            bad={**part,'calls':[{'role':'teacher','response':{'content':content,'finish_reason':finish}}]}
            self.assertIsNone(explicit_empty_box_abstention(bad,'tf_ttcl_mm_direct'))
        self.assertIsNone(explicit_empty_box_abstention({**part,'answer':'a'},'tf_ttcl_mm_direct'))
        self.assertIsNone(explicit_empty_box_abstention({**part,'calls':[call,call]},'tf_ttcl_mm_direct'))

    def test_top30_separately_with_threshold_and_strict_online_order(self):
        threshold=FrozenThreshold(.5,'text',('heldout:1',),'a'*64)
        threshold.require_disjoint(['evaluation:1'])
        with self.assertRaisesRegex(ValueError,'overlap'): threshold.require_disjoint(['heldout:1'])
        rules=[RuleEntry(f'{kind}{i}',kind,i,'适用条件：任务；规则：检查',(2,0),'teacher') for kind in ('positive','negative') for i in range(35)]
        result=retrieve(rules,(3,0),35,threshold,'text')
        self.assertEqual(len(result),70)
        self.assertEqual(sum(x['top_k'] for x in result if x['kind']=='positive'),30)
        self.assertEqual(sum(x['top_k'] for x in result if x['kind']=='negative'),30)
        self.assertTrue(all(abs(x['similarity']-1.0)<1e-9 for x in result))
        with self.assertRaisesRegex(ValueError,'future'): retrieve(rules,(1,0),34,threshold,'text')
        with self.assertRaisesRegex(ValueError,'configuration'): retrieve(rules,(1,0),35,threshold,'image_text')

    def test_verifier_threshold_context_and_injection_are_logged(self):
        rules=[RuleEntry('a','positive',0,'适用条件：a；规则：检查',(1,0),'teacher'),RuleEntry('b','positive',0,'适用条件：b；规则：检查',(.8,.6),'teacher'),
               RuleEntry('c','negative',0,'适用条件：c；规则：检查',(.6,.8),'student_1'),RuleEntry('d','negative',0,'适用条件：d；规则：检查',(-1,0),'teacher')]
        records=retrieve(rules,(1,0),1,FrozenThreshold(.5,'text',('independent',),'f'*64),'text')
        def check(rule): return (False,'irrelevant') if rule.rule_id=='b' else (True,'applicable')
        injected,logs=validate_and_inject(records,rules,verify=check,fits=lambda current:len(current)<=1)
        self.assertEqual([x.rule_id for x in injected],['a'])
        d={x['rule_id']:x for x in logs}
        self.assertEqual(d['a']['reason'],'injected'); self.assertEqual(d['b']['reason'],'not_applicable')
        self.assertEqual(d['c']['reason'],'context_limit'); self.assertTrue(d['c']['context_truncated'])
        self.assertEqual(d['d']['reason'],'below_threshold')

    def test_disabled_verifier_is_recorded_as_bypassed_not_passed(self):
        rule=RuleEntry('a','positive',0,'适用条件：任务；规则：检查',(1,0),'teacher')
        records=retrieve([rule],(1,0),1,FrozenThreshold(-1,'text',('smoke',),'0'*64),'text')
        result,logs=validate_and_inject(records,[rule],verify=lambda r:(True,'verification_ablation'),fits=lambda x:True)
        self.assertEqual(result,[rule]);self.assertIsNone(logs[0]['verification']);self.assertEqual(logs[0]['verification_status'],'bypassed')

    def test_rule_transactions_follow_committed_predictions_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); predictions=root/'predictions.jsonl'; store=OnlineRuleStore(root/'rules.sqlite','a'*64)
            rule=RuleEntry('r0','positive',0,'适用条件：任务；规则：检查',(1,0),'teacher')
            with self.assertRaises(FileNotFoundError): store.commit(0,predictions,[rule])
            predictions.write_text(json.dumps({'sample_index':0,'labels_read':False})+'\n')
            self.assertEqual(store.verify_against_predictions(predictions),1)
            store.commit(0,predictions,[rule]); self.assertEqual(store.verify_against_predictions(predictions),0)
            self.assertEqual(store.load()[0],[rule])
            with self.assertRaisesRegex(ValueError,'online order'): store.commit(0,predictions,[rule])
            with self.assertRaisesRegex(ValueError,'configuration'): OnlineRuleStore(root/'rules.sqlite','b'*64).load()
            predictions.write_text(json.dumps({'sample_index':0,'labels_read':False,'modified':True})+'\n')
            with self.assertRaisesRegex(ValueError,'altered'): store.verify_against_predictions(predictions)
            import sqlite3
            with sqlite3.connect(str(root/'rules.sqlite')) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM positive").fetchone()[0],1)
                self.assertEqual(db.execute("SELECT count(*) FROM negative").fetchone()[0],0)

    def test_threshold_calibration_is_disjoint_and_artifact_is_immutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'threshold.json'
            records=[{'sample_id':'dev:1','query_mode':'text','similarity':v,'vlm_applicable':y}
                     for v,y in [(.8,True),(.6,True),(.4,False),(.3,False)]]
            rule=freeze_development_threshold(query_mode='text',development_ids=['dev:1'],
                 evaluation_ids=['test:1'],calibration_records=records,identity={'model':'frozen'},output=output)
            self.assertEqual(rule.value,.6); self.assertEqual(load_frozen_threshold(output),rule)
            with self.assertRaises(FileExistsError):
                freeze_development_threshold(query_mode='text',development_ids=['dev:1'],evaluation_ids=['test:1'],calibration_records=records,identity={'model':'frozen'},output=output)
            with self.assertRaisesRegex(ValueError,'overlap'):
                freeze_development_threshold(query_mode='text',development_ids=['dev:1'],evaluation_ids=['dev:1'],calibration_records=records,identity={'model':'frozen'},output=Path(tmp)/'other')
            obj=json.loads(output.read_text());obj['evidence']['selected_threshold']=.4;output.write_text(json.dumps(obj))
            with self.assertRaisesRegex(ValueError,'changed'): load_frozen_threshold(output)

if __name__=='__main__': unittest.main()
