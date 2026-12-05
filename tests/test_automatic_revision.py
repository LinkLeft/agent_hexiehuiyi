import copy,tempfile,unittest
from pathlib import Path
from research_agent.knowledge.store import read,write,put_object,put_blocks,read_blocks,read_evidence
from research_agent.knowledge.automatic_revision import revise
from research_agent.knowledge.group_revision import raw_blocks

class AutomaticRevisionTests(unittest.TestCase):
    def fixture(self,root):
        asset=put_object(root,b'unchanged-complete-native-container','.pdf')
        regions=[{'page':1,'bbox':[20,200,300,400]}]
        blocks=[{'block_id':'f','page':1,'kind':'chart','bbox':[20,200,300,400],'regions':regions,'text':'10%',
                 'asset':{**asset,'format':'native_pdf_regions','regions':regions}},
                {'block_id':'t','page':1,'kind':'text','bbox':[20,175,300,195],'text':'Exhibit 1: Forecast'}]
        obj=put_blocks(root,blocks)
        write(root/'manifest.json',{'document_id':'d','source_hash':'source','original_bytes':1000,'acl':['local-owner'],
            'page_context':{'asset':asset,'full_page_pixels_verified':True,'text_layer_exact':True},
            'pages':[{'page':1,'object':obj,'block_ids':['f','t']}],'figure_ids':['f']})
        return {'page':1,'width':600,'height':800,'source_hash':'source','blocks':[{k:v for k,v in b.items() if k!='asset'} for b in blocks]}
    def test_source_identity_and_unchanged_content(self):
        with tempfile.TemporaryDirectory() as td:
            source=Path(td)/'source';dest=Path(td)/'dest';page=self.fixture(source)
            bad=copy.deepcopy(page);bad['source_hash']='other'
            with self.assertRaises(ValueError):revise(source,dest,[bad])
            proof=revise(source,dest,[page]);self.assertTrue(proof['all_original_text_and_atom_ids_equal'])
            m,blocks=raw_blocks(dest);self.assertEqual(blocks[0]['member_ids'],['f','t'])
            self.assertEqual(m['status'],'needs_review');self.assertIn('reference_requirements',read_evidence(dest,['f']))
            self.assertEqual(read_blocks(source)[0]['bbox'],[20,200,300,400])
    def test_context_does_not_create_visual_ownership(self):
        from research_agent.knowledge.store import evidence_closure,reading_links
        blocks=[{'block_id':'f','asset':{'path':'some'},'member_ids':['f'],'context_ids':['context']},
                {'block_id':'context','text':'could happen if approved'}]
        reading_links(blocks);self.assertNotIn('visual_evidence_ids',blocks[1])
        by={b['block_id']:b for b in blocks};result=evidence_closure([blocks[0]],lambda ids:[by[k] for k in ids])
        self.assertEqual(result['related'],[blocks[1]]);self.assertEqual(result['primary_visual_resources'],['f'])
