"""Delivery tests preserve raw rankings, scope and source IDs."""
import tempfile
import unittest
from pathlib import Path

from research_agent.knowledge.evidence_binding import resolve_quote
from research_agent.knowledge.store import put_blocks,put_object,read,write,sha
from research_agent.rag.index import build
from research_agent.rag.search import describe_index,execute_plan,search
from research_agent.rag.workflow import start,import_result,resume
from research_agent.rag.contracts import validate_plan


class EvidenceCompletionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def package(self,did,blocks,principal='alice'):
        root=self.root/did
        rows=[{'page':1,'bbox':[0,0,200,30],'kind':'text',**b} for b in blocks]
        pages=[]
        for n in sorted({b['page'] for b in rows}):
            items=[b for b in rows if b['page']==n]
            pages.append({'page':n,'object':put_blocks(root,items),'block_ids':[b['block_id'] for b in items]})
        write(root/'manifest.json',{'document_id':did,'source_hash':did,'title':did,'acl':[principal], 'pages':pages})
        return root

    def plan(self,queries,kind='comparison'):
        return {'task_type':kind,'subquestions':[
            {'id':f'q{i}','query':query,'required':['source detail'],'quota':quota} for i,(query,quota) in enumerate(queries)]}

    def test_first_pass_planning_is_opt_in_and_preserves_user_scope(self):
        requested=self.package('requested',[{'block_id':'a','text':'publication date'}])
        unrelated=self.package('unrelated',[{'block_id':'b','text':'publication date'}])
        database=self.root/'index.db'
        build(database,[requested,unrelated],experimental=True)
        filters={'document_ids':['requested']}
        for variant in [False,True]:
            folder=self.root/f'planning-{variant}'
            start(folder,database,'What is the report date?',principal='alice',filters=filters,
                  first_pass_planning=variant)
            task=read(read(folder/'pending.json')['task_path'])
            self.assertEqual(task['phase'],'plan')
            self.assertEqual('first_pass_query_guidance' in task['payload'],variant)
            if variant:
                self.assertEqual([row['document_id'] for row in task['payload']['authorized_catalog']],['requested'])

    def test_typed_route_guidance_is_scoped_and_plan_types_are_validated(self):
        requested=self.package('A',[{'block_id':'a','text':'source excerpt'}])
        unrelated=self.package('B',[{'block_id':'b','text':'another source'}])
        database=self.root/'index.db'
        build(database,[requested,unrelated],experimental=True)
        folder=self.root/'typed-run'
        start(folder,database,'Read the chart',principal='alice',filters={'document_ids':['A']},typed_delivery=True)
        task=read(read(folder/'pending.json')['task_path'])
        self.assertIn('typed_route_guidance',task['payload'])
        self.assertEqual([row['document_id'] for row in task['payload']['authorized_catalog']],['A'])
        plan=self.plan([('chart time series',2)],'fact')
        for choice in ['visual','text']:
            plan['subquestions'][0]['evidence_type']=choice
            validate_plan(plan)
        for invalid in ['table',None,['visual']]:
            plan['subquestions'][0]['evidence_type']=invalid
            with self.assertRaises(ValueError):
                validate_plan(plan)

    def test_comparison_delivers_other_explicit_side_without_rewriting_global_ranking(self):
        a=self.package('A',[{'block_id':f'a{i:02}','text':'margin margin margin Published 2026-11-20'} for i in range(32)])
        b=self.package('B',[{'block_id':'b','text':'margin ' + ' '.join(f'extra{i}' for i in range(20)) + ' Published 2026-11-29'}])
        hidden=self.package('hidden',[{'block_id':'secret','text':'margin margin margin'}],principal='bob')
        metadata={}
        for p,key,date in [(a,'a00','2026-11-20'),(b,'b','2026-11-29')]:
            binding=resolve_quote(p,date,[key],'alice')['matches'][0]
            metadata[p.name]={'published_at':date,'publication_verified':True,'publication_evidence':[binding],'reviewer':'fixture'}
        database=self.root/'index.db'
        build(database,[a,b,hidden],metadata,experimental=True)
        scope={'document_ids':['A','B','hidden']}
        plan=self.plan([('margin',3)])
        baseline=execute_plan(database,plan,'alice',scope,mode='lexical')
        result=execute_plan(database,plan,'alice',scope,mode='lexical',evidence_completion=True)
        old=baseline['subquestions'][0]['result']
        new=result['subquestions'][0]['result']
        self.assertEqual(old['recall_candidates'],new['recall_candidates'])
        self.assertEqual({e['document_id'] for e in old['evidence']},{'A'})
        self.assertEqual({e['document_id'] for e in result['evidence']},{'A','B'})
        self.assertEqual(result['subquestions'][0]['delivery']['missing_documents'],['hidden'])
        historical={**scope,'as_of':'2026-11-25'}
        bounded=execute_plan(database,plan,'alice',historical,mode='lexical',evidence_completion=True)
        self.assertEqual({e['document_id'] for e in bounded['evidence']},{'A'})
        self.assertEqual(bounded['subquestions'][0]['delivery']['missing_documents'],['B','hidden'])
        self.assertEqual([d['document_id'] for d in describe_index(database,'alice',historical)],['A'])

    def test_linked_headers_units_notes_and_missing_edges_are_explicit(self):
        root=self.package('doc',[
            {'block_id':'row','kind':'table','text':'revenue 15','related_ids':['header','missing'],'context_ids':['unit','note']},
            {'block_id':'header','page':2,'kind':'text','text':'Net revenue 2026'},
            {'block_id':'unit','page':2,'text':'USD million'},
            {'block_id':'note','page':2,'text':'Excludes discontinued operations'},
            {'block_id':'neighbor','text':'Unrelated adjacent rate 99%'}])
        database=self.root/'index.db';build(database,[root],experimental=True)
        r=search(database,'revenue 15','alice',mode='lexical',limit=1,evidence_completion=True)
        e=r['evidence'][0]
        self.assertEqual(e['evidence_id'],'doc:row')
        self.assertEqual(e['unresolved_ids'],['missing'])
        self.assertEqual(set(r['expanded_evidence_ids']),{'doc:row','doc:header','doc:unit','doc:note'})
        self.assertEqual({b['block_id'] for b in e['references']},{'row','header','unit','note'})

    def test_visual_members_do_not_consume_extra_quota_across_subquestions(self):
        object_path=self.root/'doc';asset=put_object(object_path,b'synthetic rendering bytes','.png')
        root=self.package('doc',[
            {'block_id':'group','kind':'chart','text':'profit margin legend','asset':asset,'member_ids':['member','note']},
            {'block_id':'member','text':'profit margin axis'},
            {'block_id':'note','text':'profit margin note'},
            {'block_id':'different','text':'reported adjustment to profit margin calculation in prior forecast'}])
        database=self.root/'index.db';build(database,[root],experimental=True)
        plan=self.plan([('profit margin',1),('profit margin',1)],'explanation')
        r=execute_plan(database,plan,'alice',mode='lexical',evidence_completion=True)
        self.assertEqual(len(r['evidence']),2)
        self.assertIn('doc:different',{e['evidence_id'] for e in r['evidence']})
        self.assertEqual(r['evidence'][0]['primary_visual_resources'],['group'])
        self.assertIn('q1',r['evidence'][0]['subquestions'])
        self.assertEqual(r['subquestions'][1]['delivery']['previously_delivered_evidence_ids'],[r['evidence'][0]['evidence_id']])

    def test_workflow_assessment_rejects_reference_from_wrong_explicit_side(self):
        a=self.package('A',[{'block_id':'row','text':'revenue 18 in 2026'}])
        b=self.package('B',[{'block_id':'row','text':'revenue 14 in 2026'}])
        database=self.root/'index.db';build(database,[a,b],experimental=True)
        folder=self.root/'run'
        start(folder,database,'Compare the two reports','alice',evidence_completion=True)
        plan=self.plan([('revenue',1),('revenue',1)])
        for i,did in enumerate(['A','B']):
            plan['subquestions'][i]['filters']={'document_ids':[did]}

        def submit(result):
            pending=read(folder/'pending.json');task=read(pending['task_path'])
            response={'task_id':task['task_id'],'task_sha256':sha(task),'actor':'GPT_dialogue',
                      'context_id':'test-fixture-only','result':result}
            path=self.root/'response.json';write(path,response)
            return import_result(folder,path)

        submit(plan)
        self.assertEqual(resume(folder)['pending']['phase'],'assess')
        payload=read(read(folder/'pending.json')['task_path'])['payload']
        self.assertEqual(payload['delivery_by_subquestion']['q0']['matched_documents'],['A'])
        wrong={'sufficient':True,'requirements':[
            {'subquestion_id':'q0','requirement':'source detail','status':'supported','evidence_ids':['B:row'],'explanation':'fixture wrong side'},
            {'subquestion_id':'q1','requirement':'source detail','status':'supported','evidence_ids':['B:row'],'explanation':'fixture scope'}]}
        with self.assertRaisesRegex(ValueError,'outside its explicit subquestion scope'):
            submit(wrong)
        wrong['requirements'][0]['evidence_ids']=['A:row']
        submit(wrong)
        self.assertEqual(resume(folder)['pending']['phase'],'answer')


if __name__ == '__main__':
    unittest.main()
