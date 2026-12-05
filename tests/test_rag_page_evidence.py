"""Synthetic boundaries for explicit page reads, not financial QA scores."""
import copy
import tempfile
import unittest
from pathlib import Path

import fitz
import zstandard as zstd

from research_agent.knowledge.store import put_object,put_blocks,write,read,sha,read_blocks,PageBlockReader,read_figure
from research_agent.knowledge.evidence_binding import bind_visual_observation,validate_binding
from research_agent.rag.index import build
from research_agent.rag.search import execute_plan,context_evidence
from research_agent.rag.contracts import validate_plan
from research_agent.rag.workflow import start,import_result,resume


class PageEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        with fitz.open() as pdf:
            for i in range(7):
                p=pdf.new_page(width=300,height=400);p.insert_text((30,50),f'FY2026 revenue -12.5% page {i+1}')
            self.raw=pdf.tobytes()
        self.packages=[]
        for did,acl in [('one',['alice']),('two',['alice']),('secret',['bob'])]:
            package=self.root/did;asset=put_object(package,zstd.ZstdCompressor().compress(self.raw),'.pdf.zst')
            asset.update(encoding='zstandard',uncompressed_sha256=sha(self.raw),uncompressed_bytes=len(self.raw),format='native_pdf_document')
            block={'block_id':'a','page':1,'bbox':[30,30,200,60],'kind':'text','text':'revenue -12.5%'}
            pages=[{'page':i,'block_ids':['a'] if i==1 else [],'object':put_blocks(package,[block] if i==1 else [])} for i in range(1,8)]
            write(package/'manifest.json',{'document_id':did,'source_hash':sha(self.raw),'title':did,'acl':acl,'pages':pages,
                'page_context':{'asset':asset,'full_page_pixels_verified':True,'verified_dpi':[144,180,216],
                    'pages':[{'page':i,'bbox':[0,0,300,400],'rotation':0} for i in range(1,8)]}})
            self.packages.append(package)
        self.db=self.root/'index.db';build(self.db,self.packages,experimental=True)
        self.plan={'task_type':'fact','subquestions':[{'id':'main','query':'nonmatchingxyz','quota':1,'required':['complete row']}],
            'context_reads':[{'document_id':'one','page':2,'subquestion_id':'main','reason':'Need complete header and row'}]}

    def tearDown(self):self.temp.cleanup()

    def test_virtual_page_is_lazy_citable_and_not_indexed(self):
        package=self.packages[0]
        self.assertEqual([b['block_id'] for b in read_blocks(package,principal='alice')],['a'])
        reader=PageBlockReader(package,'alice');block=reader.read(['@page:000002'])[0]
        self.assertEqual(reader.stats['page_objects_read'],0);self.assertEqual(block['text'],'')
        image=read_figure(package,block['block_id'],'alice')
        with fitz.open(stream=self.raw,filetype='pdf') as pdf:
            expected=sha(pdf[1].get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False).samples)
        self.assertEqual(sha(fitz.Pixmap(image['path']).samples),expected)
        binding=bind_visual_observation(package,block['block_id'],'FY2026 revenue -12.5%','test-fixture',sha('fixture'),'alice')
        self.assertTrue(validate_binding(package,binding,'alice'))
        manifest=read(package/'manifest.json');manifest['omissions']=[{'block_id':'a','reason':'policy'}];write(package/'manifest.json',manifest)
        with self.assertRaises(ValueError):read_blocks(package,['@page:000002'],'alice')
        with self.assertRaises(ValueError):read_blocks(self.packages[1],['@page:2'],'alice')

    def test_context_has_separate_accounting_and_enforces_scope(self):
        result=execute_plan(self.db,self.plan,'alice',{'document_ids':['one']},mode='lexical')
        self.assertEqual(result['subquestions'][0]['result']['recall_candidates'],[])
        self.assertEqual(result['context_evidence_ids'],['one:@page:000002'])
        with self.assertRaises(ValueError):execute_plan(self.db,self.plan,'alice',mode='lexical')
        for scope in [{'document_ids':['two']},{'document_ids':['one'],'as_of':'2026-11-25'}, {'document_ids':['one'],'kinds':['text']}]:
            with self.assertRaises((ValueError,PermissionError)):
                execute_plan(self.db,self.plan,'alice',scope,mode='lexical',prior_evidence=result['evidence'])
        denied=copy.deepcopy(self.plan);denied['context_reads'][0]['document_id']='secret'
        with self.assertRaises(PermissionError):execute_plan(self.db,denied,'alice',{'document_ids':['secret']},mode='lexical')
        manifest=read(self.packages[0]/'manifest.json');manifest['acl']=['bob'];write(self.packages[0]/'manifest.json',manifest)
        with self.assertRaises(PermissionError):execute_plan(self.db,self.plan,'alice',{'document_ids':['one']},mode='lexical')

    def test_page_budgets_and_subquestion_membership(self):
        for mutation in ['too_many','unknown_subquestion','duplicate','boolean_page']:
            plan=copy.deepcopy(self.plan)
            if mutation=='too_many':plan['context_reads']=[{**plan['context_reads'][0],'page':i} for i in range(1,5)]
            if mutation=='unknown_subquestion':plan['context_reads'][0]['subquestion_id']='other'
            if mutation=='duplicate':plan['context_reads']*=2
            if mutation=='boolean_page':plan['context_reads'][0]['page']=True
            with self.assertRaises(ValueError):validate_plan(plan)
        prior=[{'document_id':'one','requested':[{'role':'explicit_page_context','page':i} for i in range(1,7)]}]
        plan=copy.deepcopy(self.plan);plan['context_reads'][0]['page']=7
        with self.assertRaises(ValueError):context_evidence(self.db,plan,'alice',{},prior)

    def test_workflow_exports_page_image_and_reference(self):
        folder=self.root/'run';start(folder,self.db,'Read complete row','alice',{'document_ids':['one']})
        task=read(read(folder/'pending.json')['task_path'])
        response=self.root/'response.json';write(response,{'task_id':task['task_id'],'task_sha256':sha(task),
            'actor':'GPT_dialogue','context_id':'synthetic-author','result':self.plan})
        import_result(folder,response);state=resume(folder)
        self.assertEqual(state['pending']['phase'],'assess')
        bundle=read(folder/'evidence-0.json')
        self.assertEqual(bundle['images'][0]['block_id'],'@page:000002')
        self.assertEqual(bundle['evidence'][0]['references'][0]['block_id'],'@page:000002')


if __name__=='__main__':unittest.main()
