import copy,tempfile,unittest
from pathlib import Path
from research_agent.knowledge.store import write,put_blocks,read
from research_agent.knowledge.evidence_binding import resolve_quote,validate_binding,validate_answer_bindings,bind_visual_observation

class EvidenceBindingTests(unittest.TestCase):
    def fixture(self,root):
        blocks=[{'block_id':'wrong','page':1,'kind':'text','text':'Unrelated paragraph.'},
                {'block_id':'right','page':2,'kind':'text','text':'Revenue could grow 14% if funding is available.'},
                {'block_id':'ocr','page':2,'kind':'text','text':'Revenue could grow 14%','extraction':'ocr_candidate'}]
        obj=put_blocks(root,blocks)
        write(root/'manifest.json',{'document_id':'doc','source_hash':'source','acl':['alice'],
            'pages':[{'object':obj,'block_ids':['wrong','right','ocr']}],'figure_ids':[]})
    def test_exact_match_generated_from_source_not_declared_wrong_block(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);self.fixture(root)
            self.assertEqual(resolve_quote(root,'could grow 14%',['wrong'],'alice')['status'],'needs_visual_or_source_review')
            result=resolve_quote(root,'could grow 14%',None,'alice')
            self.assertEqual(result['status'],'bound');binding=result['matches'][0]
            self.assertEqual(binding['reference']['block_id'],'right');self.assertEqual(binding['reference']['page'],2)
            self.assertTrue(validate_binding(root,binding,'alice'))
            answer={'evidence_checks':{'qualifiers':[{'source_binding':binding,'source_ref':binding['reference']['reference_id'],'source_quote':binding['quote']}]}}
            self.assertTrue(validate_answer_bindings(root,answer,'alice'))
            answer['evidence_checks']['qualifiers'][0]['source_ref']='wrong'
            with self.assertRaises(ValueError):validate_answer_bindings(root,answer,'alice')
            with self.assertRaises(PermissionError):resolve_quote(root,'could grow 14%',None,'bob')
            altered=copy.deepcopy(binding);altered['reference']['block_id']='wrong'
            with self.assertRaises(ValueError):validate_binding(root,altered,'alice')
            altered=copy.deepcopy(binding);altered['spans'][0]['source_text']='could grow 41%'
            with self.assertRaises(ValueError):validate_binding(root,altered,'alice')
            manifest=read(root/'manifest.json');manifest['version']=2;write(root/'manifest.json',manifest)
            with self.assertRaises(ValueError):validate_binding(root,binding,'alice')
    def test_ambiguous_quotes_are_not_arbitrarily_assigned(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            obj=put_blocks(root,[{'block_id':str(i),'page':i+1,'text':'Source: Company'} for i in range(2)])
            write(root/'manifest.json',{'document_id':'d','acl':['local-owner'],'pages':[{'object':obj,'block_ids':['0','1']}]})
            result=resolve_quote(root,'Source: Company')
            self.assertEqual(result['status'],'ambiguous');self.assertEqual(len(result['matches']),2)
    def test_visual_attestation_binds_image_without_certifying_ocr(self):
        import io
        from PIL import Image
        from research_agent.knowledge.store import put_object
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=io.BytesIO();Image.new('RGB',(40,40),'white').save(out,'PNG')
            asset=put_object(root,out.getvalue(),'.png')
            obj=put_blocks(root,[{'block_id':'f','page':1,'kind':'image','text':'','bbox':[0,0,40,40],
                                 'asset':{**asset,'format':'png'},'regions':[{'page':1,'bbox':[0,0,40,40]}]}])
            write(root/'manifest.json',{'document_id':'d','acl':['alice'],'pages':[{'object':obj,'block_ids':['f']}]})
            binding=bind_visual_observation(root,'f','May be 10%','model-review','record-hash','alice')
            self.assertFalse(binding['semantic_acceptance']);self.assertTrue(validate_binding(root,binding,'alice'))
            altered=copy.deepcopy(binding);altered['quote']='Definitely 10%'
            with self.assertRaises(ValueError):validate_binding(root,altered,'alice')
