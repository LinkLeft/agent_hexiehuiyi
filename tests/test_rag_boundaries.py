"""Synthetic failure-path tests, never evidence of GPT answer correctness."""
from unittest.mock import patch
import unittest
import test_typed_rag as fixtures
from research_agent.knowledge.store import read,write,sha
from research_agent.knowledge.evidence_binding import resolve_quote
from research_agent.rag.workflow import start,resume,import_result
from research_agent.rag.calculations import calculate

class RagBoundaries(unittest.TestCase):
    setUp=fixtures.TypedRagTests.setUp
    tearDown=fixtures.TypedRagTests.tearDown
    task=fixtures.TypedRagTests.task
    submit=fixtures.TypedRagTests.submit
    def test_supplements_keep_original_requirements_and_stop_at_two(self):
        folder=self.root/'bounded';start(folder,self.database,'Conditions?','alice',{'document_ids':['one']})
        plan={'task_type':'fact','subquestions':[{'id':'original','query':'funded','required':['original condition'],'quota':1}]}
        self.submit(folder,plan)
        follow={'task_type':'fact','subquestions':[{'id':'follow','query':'missing','required':['extra detail'],'quota':1}]}
        for number in range(3):
            task=self.task(folder)
            self.assertEqual(task['round'],number)
            self.assertEqual(task['payload']['plan'],plan)
            self.assertIn('one:a',task['payload']['available_evidence_ids'])
            result={'sufficient':False,'requirements':[{'subquestion_id':'original','requirement':'original condition',
                'status':'missing','evidence_ids':[],'explanation':'Fixture deliberate unresolved requirement.'}]}
            if number<2:result['followup_plan']=follow
            state=self.submit(folder,result)
        self.assertEqual(state['pending']['phase'],'answer');self.assertEqual(state['round'],2)
        self.assertFalse(self.task(folder)['payload']['sufficient'])
        answer={'disposition':'abstained','answer':'Missing the requested condition.','missing':['condition'],'claims':[]}
        self.submit(folder,answer)
        review={'verdict':'needs_revision','issues':['Fixture clarity issue.'],'checks':{k:False for k in ['numbers','entities_periods_units','qualifiers','source_conflicts','citation_support','vision_used_when_required','gaps_disclosed']}}
        for revision in range(3):
            state=self.submit(folder,review,'unit-test-independent')
            if revision<2:
                self.assertEqual(state['pending']['phase'],'answer')
                self.assertEqual(self.task(folder)['payload']['answer_revision'],revision+1)
                self.submit(folder,answer)
        self.assertEqual(state['status'],'needs_revision')
        self.assertEqual(resume(folder)['status'],'needs_revision')

    def test_result_import_rechecks_revoked_permission(self):
        folder=self.root/'revoked';start(folder,self.database,'Revenue','alice',{'document_ids':['one']})
        plan={'task_type':'fact','subquestions':[{'id':'a','query':'Revenue','required':['number'],'quota':1}]}
        self.submit(folder,plan)
        manifest=read(self.packages[0]/'manifest.json');manifest['acl']=['bob'];write(self.packages[0]/'manifest.json',manifest)
        result={'sufficient':True,'requirements':[{'subquestion_id':'a','requirement':'number','status':'supported','evidence_ids':['one:a'],'explanation':'fixture'}]}
        with self.assertRaises((ValueError,PermissionError)):self.submit(folder,result)

    def test_lexical_with_reranker_loads_models(self):
        folder=self.root/'models'
        with patch('research_agent.knowledge.retrieval.LocalModels') as model:
            start(folder,self.database,'Revenue','alice',rerank=True,model_cache='fixture-cache')
            model.assert_called_once_with(str(__import__('pathlib').Path('fixture-cache').resolve()))

    def operand(self,value,quote=None):
        binding=resolve_quote(self.packages[0],quote or '14%',['a'],'alice')['matches'][0]
        return {'package':str(self.packages[0]),'binding':binding,'value_raw':value,'entity':'ACME','metric':'growth','period':'2026','unit':'%','basis':'source reported'}

    def test_calculator_exact_decimal_and_unit_checks(self):
        a=self.operand('14');result=calculate('percentage_point_change',[a,a],'alice')
        self.assertEqual(result['value'],'0');self.assertNotIn('package',result['inputs'][0])
        b={**a,'unit':'USD'}
        with self.assertRaises(ValueError):calculate('subtract',[a,b],'alice')
        with self.assertRaises(ValueError):calculate('add',[self.operand('1'),a],'alice')
        # Keep source binding real; the matcher receives a negative literal
        # under a stubbed integrity verifier solely for numeric-boundary tests.
        for quote,raw in [('-14%','14'),('−14%','14'),('140%','14'),('1,014%','14'),('14.2%','14')]:
            value={**a,'value_raw':raw,'binding':{**a['binding'],'quote':quote}}
            with patch('research_agent.rag.calculations.validate_binding'),self.assertRaises(ValueError):
                calculate('add',[value,a],'alice')

