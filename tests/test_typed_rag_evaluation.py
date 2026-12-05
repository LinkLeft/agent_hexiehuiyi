import unittest,tempfile,copy
from pathlib import Path
from research_agent.rag.evaluation import freeze,metrics,evaluate
from research_agent.knowledge.store import read,write

class TypedEvaluationTests(unittest.TestCase):
    def test_raw_and_expanded_coverage_are_separate(self):
        req=[{'id':'a','alternatives':['doc:a','doc:equivalent']},{'id':'b','alternatives':['doc:b']}]
        result=metrics(req,['doc:a','doc:equivalent'],['doc:a','doc:b'])
        self.assertEqual(result['recall20'],.5);self.assertFalse(result['complete20'])
        self.assertEqual(result['expanded_recall'],1);self.assertTrue(result['expanded_complete'])
        self.assertEqual(result['discounted_requirement_coverage8'],.5)
    def test_empty_gold_does_not_count_as_perfect_recall(self):
        result=metrics([],['doc:a'],['doc:a'])
        self.assertIsNone(result['recall20']);self.assertIsNone(result['complete20'])
    def test_freeze_exposure_and_integrity(self):
        q={'id':'q','query':'source fact','annotation_source':{'review':'fixture'},'category':'text',
           'expected':'evidence','requirements':[{'id':'a','alternatives':['doc:a']}],'candidate_answer_seen':True}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'suite.json'
            with self.assertRaises(ValueError):freeze({'exposure':'unseen_holdout','questions':[q]},p)
            freeze({'exposure':'exposed_regression','questions':[q]},p)
            with self.assertRaises(ValueError):freeze({'exposure':'exposed_regression','questions':[q]},p)
            data=read(p);data['questions'][0]['query']='changed';write(p,data)
            with self.assertRaises(ValueError):evaluate('unused-index',p,Path(tmp)/'report.json')
