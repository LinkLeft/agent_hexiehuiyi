"""Synthetic contract tests. Fixture responses are not GPT execution evidence."""
import tempfile,unittest,copy
from pathlib import Path
from research_agent.knowledge.store import read,write,put_blocks,put_object,sha
from research_agent.knowledge.evidence_binding import resolve_quote
from research_agent.rag.index import build,entries
from research_agent.rag.search import search,execute_plan
from research_agent.rag.contracts import validate_plan
from research_agent.rag.workflow import start,resume,import_result

class TypedRagTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.packages=[];self.metadata={}
        for name,acl,date in [('one',['alice'],'2026-11-20'),('two',['alice'],None),('secret',['bob'],'2026-11-21')]:
            p=self.root/name
            blocks=[{'block_id':'a','page':1,'kind':'text','text':f'Revenue could grow 14% if funded. Published {date or "unknown"}.','bbox':[0,0,100,20]},
                    {'block_id':'scan','page':1,'kind':'text','extraction':'ocr_candidate','text':'hiddenneedle revenue 99% ofrawEgo4Dclipsfailmotion','bbox':[0,30,100,50]}]
            obj=put_blocks(p,blocks);write(p/'manifest.json',{'document_id':name,'source_hash':name,'title':name,'acl':acl,'pages':[{'page':1,'object':obj,'block_ids':['a','scan']}],'lifecycle':{'effective_date':'2026-11-25'}})
            self.packages.append(p)
            meta={'entities':['ACME'],'source':'InstitutionA' if name=='one' else 'InstitutionB'}
            if date:
                binding=resolve_quote(p,date,['a'],acl[0])['matches'][0]
                meta.update(published_at=date,publication_verified=True,publication_evidence=[binding],reviewer='unit-test-fixture')
            self.metadata[name]=meta
        self.database=self.root/'typed.db';build(self.database,self.packages,self.metadata,experimental=True)
    def tearDown(self):self.tmp.cleanup()
    def test_ocr_is_searchable_but_never_becomes_verified_text(self):
        r=search(self.database,'hiddenneedle','alice',mode='lexical')
        self.assertTrue(r['evidence'])
        for hit in r['evidence']:
            self.assertEqual(hit['kind'],'ocr_hint');self.assertTrue(hit['requires_vision'])
            self.assertEqual(hit['requested'][0]['text'],'');self.assertEqual(hit['retrieval_hint']['provenance'],'unverified_ocr')
        joined=search(self.database,'Ego4D','alice',mode='lexical')
        self.assertTrue(joined['evidence']);self.assertTrue(all(e['requires_vision'] for e in joined['evidence']))
    def test_asof_excludes_unknown_date_and_acl_before_recall(self):
        r=search(self.database,'Revenue','alice',filters={'as_of':'2026-11-20'},mode='lexical')
        self.assertEqual({x['document_id'] for x in r['recall_candidates']},{'one'})
        denied=search(self.database,'Revenue','outsider',mode='lexical');self.assertEqual(denied['reason'],'no_authorized_evidence')
        earlier=search(self.database,'Revenue','alice',filters={'as_of':'2026-11-19'},mode='lexical');self.assertEqual(earlier['reason'],'no_matching_metadata')
    def test_model_plan_cannot_expand_user_scope(self):
        plan={'task_type':'comparison','subquestions':[{'id':'a','query':'Revenue','filters':{'document_ids':['two']},'required':['value'],'quota':2}], 'explanation':'fixture'}
        r=execute_plan(self.database,plan,'alice',{'document_ids':['one']},mode='lexical');self.assertEqual(r['evidence'],[])
        plan['subquestions'][0]['filters']['principal']='bob'
        with self.assertRaises(ValueError):validate_plan(plan)
    def test_subquestion_quotas_keep_both_institutions(self):
        plan={'task_type':'comparison','subquestions':[{'id':s,'query':'Revenue','filters':{'sources':[s]},'required':['value'],'quota':1} for s in ['InstitutionA','InstitutionB']]}
        r=execute_plan(self.database,plan,'alice',mode='lexical')
        self.assertEqual(len(r['evidence']),2);self.assertEqual({e['document_id'] for e in r['evidence']},{'one','two'})
    def test_verified_table_zero_preserved(self):
        b={'block_id':'t','kind':'table','text':'','table':{'rows':[['EPS'],[0]],'header_rows':1},'structured_verified':True}
        result=list(entries({},[b]))[0];self.assertIn('0',result['text']);self.assertEqual(result['provenance'],'verified_table')
    def task(self,folder):return read(read(folder/'pending.json')['task_path'])
    def submit(self,folder,result,context='unit-test-author'):
        task=self.task(folder);response={'task_id':task['task_id'],'task_sha256':sha(task),'actor':'GPT_dialogue','context_id':context,'result':result}
        path=self.root/'fixture-response.json';write(path,response);import_result(folder,path);return resume(folder)
    def test_graph_durable_plan_assess_answer_review(self):
        folder=self.root/'run';state=start(folder,self.database,'What is the revenue condition?','alice',{'document_ids':['one']})
        self.assertEqual(state['status'],'waiting_for_GPT');first=state['pending']['task_id']
        self.assertEqual(resume(folder)['pending']['task_id'],first)
        plan={'task_type':'fact','subquestions':[{'id':'main','query':'funded','required':['condition'],'quota':1}]}
        state=self.submit(folder,plan);self.assertEqual(state['pending']['phase'],'assess')
        result={'sufficient':True,'requirements':[{'subquestion_id':'main','requirement':'condition','status':'supported','evidence_ids':['one:a'],'explanation':'fixture exact text'}]}
        state=self.submit(folder,result);self.assertEqual(state['pending']['phase'],'answer')
        binding=resolve_quote(self.packages[0],'Revenue could grow 14% if funded.',['a'],'alice')['matches'][0]
        text='Revenue could grow 14% if funded.'
        answer={'disposition':'answered','answer_draft':text,'answer':text,'missing':[],
            'claims':[{'text':text,'kind':'source_fact','bindings':[binding]}],
            'evidence_checks':{'qualifiers':[],'inferences':[],'formula_consistency':{'applicable':False,'status':'not_applicable','source_refs':[],'explanation':'No formula'},
             'unit_check':{'status':'explicit','source_refs':[binding['reference']['reference_id']],'explanation':'Percent'},'self_check_completed':True}}
        state=self.submit(folder,answer);self.assertEqual(state['pending']['phase'],'review')
        review={'verdict':'pass','issues':[],'checks':{k:True for k in ['numbers','entities_periods_units','qualifiers','source_conflicts','citation_support','vision_used_when_required','gaps_disclosed']}}
        with self.assertRaises(ValueError):self.submit(folder,review)
        state=self.submit(folder,review,'unit-test-separate-review');self.assertEqual(state['status'],'completed_model_review')
        self.assertEqual(resume(folder)['status'],'completed_model_review')
    def test_stale_import_is_rejected_without_advancing(self):
        folder=self.root/'run';start(folder,self.database,'Revenue','alice');task=self.task(folder)
        path=self.root/'bad.json';write(path,{'task_id':task['task_id'],'task_sha256':'wrong','actor':'GPT_dialogue','context_id':'fixture','result':{}})
        with self.assertRaises(ValueError):import_result(folder,path)
        self.assertEqual(resume(folder)['pending']['phase'],'plan')

if __name__=='__main__':unittest.main()
