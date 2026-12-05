import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research_agent.knowledge.store import write,sha
from research_agent.knowledge.evaluation import evaluate


class QueryContextTests(unittest.TestCase):
    def test_permissions_and_time_constraints_are_not_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);db=root/'index.db';db.write_bytes(b'fixture')
            questions=[{'id':'dated','question':'q1','split':'test','critical':True,'evidence':['d:b'],
                        'query_context':{'principal':'alice','date_from':'2026-01-01','date_to':'2026-10-31','latest':False}},
                       {'id':'denied','question':'q2','split':'test','critical':False,'evidence':[],
                        'query_context':{'principal':'outsider','require_permission_denial':True}}]
            path=root/'suite.json';write(path,{'questions':questions,'questions_hash':sha(questions),'frozen':True})
            def search(database,query,**kwargs):
                if query=='q1':
                    self.assertEqual(kwargs['principal'],'alice')
                    self.assertEqual(kwargs['date_from'],'2026-01-01')
                    self.assertEqual(kwargs['date_to'],'2026-10-31')
                    self.assertFalse(kwargs['latest'])
                    return {'evidence':[{'block_id':'b'}],'recall_candidates':[{'document_id':'d','block_id':'b'}],'elapsed_ms':1}
                self.assertEqual(kwargs['principal'],'outsider')
                return {'evidence':[],'reason':'no_authorized_evidence','elapsed_ms':1}
            with patch('research_agent.knowledge.evaluation.search_evidence',side_effect=search) as mocked:
                result=evaluate(db,path)
            self.assertEqual(mocked.call_count,7)
            self.assertTrue(result['permission_checks_passed'])
            self.assertTrue(result['samples'][1]['permission_denial_correct'])
            self.assertEqual(result['recall20'],1)


if __name__=='__main__':unittest.main()
