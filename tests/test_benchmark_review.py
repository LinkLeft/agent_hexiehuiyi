import tempfile
import unittest
from pathlib import Path

from research_agent.knowledge.store import write,read,sha,put_blocks
from research_agent.knowledge.workflow import package_hash
from research_agent.knowledge.evaluation import gold_question_hash
from research_agent.knowledge.benchmark_review import import_review


class BenchmarkReviewTests(unittest.TestCase):
    def test_stale_context_and_model_review_cannot_impersonate_human(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);package=root/'batch/doc/candidate'
            obj=put_blocks(package,[{'block_id':'b','page':1,'kind':'text','text':'EPS -1.2%'}])
            write(package/'manifest.json',{'acl':['local-owner'],'pages':[{'block_ids':['b'],'object':obj}]})
            write(root/'batch/doc/job.json',{'document_id':'doc','source_hash':'source'})
            write(root/'batch/batch.json',{'jobs':[str(root/'batch/doc/job.json')]})
            q={'id':'q','category':'text','split':'test','question':'q','answer':'-1.2%',
               'evidence':[],'source_refs':[{'document_id':'doc','page':1}],'retention_required':True}
            data={'questions':[q],'questions_hash':sha([q]),'frozen':False}
            write(root/'suite.json',data)
            mapping={'suite_questions_hash':data['questions_hash'],'questions':[{'question_id':'q',
                     'question_hash':gold_question_hash(q),'references':[{'document_id':'doc','page':1,
                     'source_hash':'source','package_hash':package_hash(package)}]}]}
            write(root/'mapping.json',mapping)
            response={'suite_questions_hash':data['questions_hash'],'reviewer_kind':'independent_model',
                      'reviews':[{'id':'q','question_hash':gold_question_hash(q),'reviewer':'fixture model',
                                  'approved':True,'source_correct':True,'period_units_conditions_correct':True,
                                  'evidence_mapping':['doc:b'],'issues':[]}]}
            write(root/'response.json',response)
            args=[root/'suite.json',root/'mapping.json',root/'response.json',root/'batch']
            import_review(*args,root/'reviewed.json')
            revised=read(root/'reviewed.json')['questions'][0]
            self.assertEqual(revised['status'],'model_reviewed_pending_human')
            self.assertFalse(revised['source_review']['independent_human_verified'])
            self.assertEqual(revised['evidence'],['doc:b'])
            self.assertEqual(revised['independent_review']['question_hash'],gold_question_hash(revised))
            response['reviews'][0]['question_hash']='stale';write(root/'response.json',response)
            with self.assertRaisesRegex(ValueError,'changed after review'):import_review(*args,root/'bad.json')
            self.assertFalse((root/'bad.json').exists())


if __name__=='__main__':unittest.main()
