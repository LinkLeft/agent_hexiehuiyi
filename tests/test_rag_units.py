import copy
import io
import tempfile
import unittest
from pathlib import Path
from PIL import Image

from research_agent.knowledge.store import put_object,put_blocks,write,read,sha,read_blocks
from research_agent.rag.index import build
from research_agent.rag.units import member_routes,build_owner_index
from research_agent.rag.search import search
from research_agent.rag.workflow import start,import_result,resume


class UnitGroupingTests(unittest.TestCase):
    def test_routes_require_unique_explicit_membership_and_complete_text(self):
        child={'block_id':'label','kind':'text','text':'EPS -12.5%'}
        owner={'block_id':'chart','kind':'image','asset':{'sha256':'fixture'},'text':'','member_ids':['label']}
        self.assertEqual(member_routes({},[child,owner]),{'label':'chart'})
        duplicate={**owner,'block_id':'other'}
        self.assertEqual(member_routes({},[child,owner,duplicate]),{})
        geometry={**child,'visual_evidence_ids':['chart']}
        self.assertEqual(member_routes({},[geometry,{**owner,'member_ids':[]}]),{})
        self.assertEqual(member_routes({},[{**child,'asset':{'sha256':'own'}},owner]),{})
        structured={**owner,'kind':'table','structured_verified':True,'table':{'rows':[['Header'],['other value']]}}
        self.assertEqual(member_routes({},[child,structured]),{})

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);packages=[]
        for did,acl in [('visible',['alice']),('secret',['bob'])]:
            p=self.root/did;png=io.BytesIO();Image.new('RGB',(100,80),'white').save(png,format='PNG')
            asset=put_object(p,png.getvalue(),'.png')
            blocks=[{'block_id':'caption','page':1,'kind':'text','text':'captionneedle EPS -12.5%','bbox':[0,0,90,15]},
                    {'block_id':'ocr','page':1,'kind':'text','extraction':'ocr_candidate','text':'ocrneedle 2.4%','bbox':[0,15,90,30]},
                    {'block_id':'chart','page':1,'kind':'image','text':'','bbox':[0,0,100,80],'asset':asset,
                     'regions':[{'page':1,'bbox':[0,0,100,80]}],'member_ids':['caption','ocr']},
                    {'block_id':'body','page':1,'kind':'text','text':'unrelated risk paragraph','bbox':[0,100,100,120]}]
            write(p/'manifest.json',{'document_id':did,'title':did,'source_hash':did,'acl':acl,
                'pages':[{'page':1,'block_ids':[b['block_id'] for b in blocks],'object':put_blocks(p,blocks)}]})
            packages.append(p)
        self.source=self.root/'source.db';self.target=self.root/'grouped.db';self.packages=packages
        build(self.source,packages,experimental=True)

    def tearDown(self):self.temp.cleanup()

    def test_grouping_preserves_source_blocks_and_returns_complete_evidence(self):
        digest=sha(self.source.read_bytes());original=read_blocks(self.packages[0],principal='alice')
        result=build_owner_index(self.source,self.target)
        self.assertEqual(result['removed_standalone_entries'],4)
        self.assertEqual(result['source_blocks_removed'],0)
        self.assertEqual(sha(self.source.read_bytes()),digest)
        self.assertEqual(read_blocks(self.packages[0],principal='alice'),original)
        r=search(self.target,'captionneedle','alice',mode='lexical',experimental_units=True)
        self.assertEqual([h['evidence_id'] for h in r['recall_candidates']],['visible:chart'])
        self.assertEqual(set(r['expanded_evidence_ids']),{'visible:chart','visible:caption','visible:ocr'})
        self.assertTrue(r['evidence'][0]['requires_vision'])
        ocr=next(b for b in r['evidence'][0]['related'] if b['block_id']=='ocr')
        self.assertEqual(ocr['text'],'');self.assertFalse(ocr['ocr_verified'])
        self.assertIn('ocr',r['evidence'][0]['retrieval_hint']['provenance'])
        self.assertTrue(result['retained_rows_byte_identical'])
        with self.assertRaises(ValueError):build_owner_index(self.source,self.target)

    def test_experimental_gate_acl_and_unsupported_filters(self):
        build_owner_index(self.source,self.target)
        with self.assertRaises(ValueError):search(self.target,'captionneedle','alice',mode='lexical')
        with self.assertRaises(ValueError):search(self.target,'captionneedle','alice',filters={'kinds':['text']},mode='lexical',experimental_units=True)
        result=search(self.target,'captionneedle','outsider',mode='lexical',experimental_units=True)
        self.assertEqual(result['evidence'],[]);self.assertEqual(result['reason'],'no_authorized_evidence')
        self.assertTrue(search(self.source,'captionneedle','alice',mode='lexical')['evidence'])

    def test_dialogue_experiment_rejects_bad_plan_before_advancing(self):
        build_owner_index(self.source,self.target)
        folder=self.root/'run';start(folder,self.target,'Read caption','alice',experimental_units=True)
        task=read(read(folder/'pending.json')['task_path'])
        plan={'task_type':'fact','subquestions':[{'id':'main','query':'captionneedle','quota':1,'required':['caption'],
                                               'filters':{'kinds':['text']}}]}
        response={'task_id':task['task_id'],'task_sha256':sha(task),'actor':'GPT_dialogue','context_id':'unit-fixture','result':plan}
        path=self.root/'response.json';write(path,response)
        with self.assertRaises(ValueError):import_result(folder,path)
        self.assertEqual(read(read(folder/'pending.json')['task_path'])['task_id'],task['task_id'])
        plan['subquestions'][0].pop('filters');write(path,response);import_result(folder,path)
        state=resume(folder);self.assertEqual(state['pending']['phase'],'assess')
        bundle=read(folder/'evidence-0.json');self.assertEqual(bundle['evidence'][0]['block_id'],'chart')


if __name__=='__main__':unittest.main()
