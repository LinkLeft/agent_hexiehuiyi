import tempfile
import unittest
from pathlib import Path

from research_agent.knowledge.store import write,read
from research_agent.knowledge.evaluation import COUNTS,DEV,freeze,gold_question_hash


class BenchmarkFreezeTests(unittest.TestCase):
    def fixture(self):
        questions=[]
        for category,count in COUNTS.items():
            for n in range(count):
                q={'id':f'{category}-{n}','category':category,'split':'dev' if n<DEV[category] else 'test',
                   'status':'verified','annotator':'test fixture author','verified_against_original':True,
                   'question':'fixture question','answer':{'value':'-1.2%','unit':'%','period':'2026'},
                   'evidence':['fixture:block'],'retention_required':True,'critical':True,
                   'source_refs':[{'source_hash':'fixture-hash','page':1}],'candidate_answer_seen':False}
                q['independent_review']={'reviewer':'test fixture reviewer','approved':True,'question_hash':gold_question_hash(q)}
                questions.append(q)
        return {'questions':questions,'requires_independent_review':True}

    def test_gold_or_mapping_change_invalidates_review_and_test_leak_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'source.json';out=root/'frozen.json'
            for key,value in [('answer',{'value':'1.2%'}),('evidence',['another:block']),('source_refs',[{'source_hash':'other','page':1}])]:
                data=self.fixture();data['questions'][0][key]=value;write(p,data)
                with self.assertRaisesRegex(ValueError,'stale independent'):freeze(p,out)
            data=self.fixture();q=next(q for q in data['questions'] if q['split']=='test')
            q['candidate_answer_seen']=True;write(p,data)
            with self.assertRaisesRegex(ValueError,'Previously exercised'):freeze(p,out)
            data=self.fixture();q=next(q for q in data['questions'] if q['split']=='test')
            q['split']='validation';write(p,data)
            with self.assertRaisesRegex(ValueError,'explicit dev/test'):freeze(p,out)
            write(p,self.fixture());freeze(p,out)
            self.assertTrue(read(out)['frozen'])
            with self.assertRaisesRegex(ValueError,'immutable'):freeze(p,out)


if __name__=='__main__':unittest.main()
