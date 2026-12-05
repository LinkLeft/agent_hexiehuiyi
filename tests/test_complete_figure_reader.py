import tempfile
import unittest
from pathlib import Path
import fitz
from PIL import Image
from research_agent.knowledge.store import put_object,put_blocks,write,read_figure


class CompleteFigureReaderTests(unittest.TestCase):
    def package(self, root, ambiguous=False):
        with fitz.open() as pdf:
            p=pdf.new_page(width=200,height=200)
            p.insert_text((10,25),'Period 2026; unit USD/share')
            p.insert_text((10,150),'EPS -0.25')
            raw=pdf.tobytes()
        obj=put_object(root,raw,'.pdf')
        def visual(key,bbox,members):
            regions=[{'page':1,'bbox':bbox}]
            return {'block_id':key,'page':1,'kind':'table','text':'','bbox':bbox,'regions':regions,
                    'member_ids':members,'asset':{**obj,'format':'native_pdf_regions','regions':regions}}
        blocks=[visual('whole',[0,0,200,200],['whole','lower']),
                visual('lower',[0,100,200,200],['lower'])]
        if ambiguous:blocks.append(visual('second',[0,0,200,190],['second','lower']))
        page=put_blocks(root,blocks)
        write(root/'manifest.json',{'document_id':'fixture','acl':['local-owner'],
                                  'pages':[{'page':1,'object':page,'block_ids':[b['block_id'] for b in blocks]}]})

    def test_fragment_read_recovers_headers_without_original_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.package(root)
            full=read_figure(root,'lower')
            self.assertEqual(full['block_id'],'whole')
            self.assertEqual(full['requested_block_id'],'lower')
            self.assertEqual(full['context_resolution'],'explicit_owner')
            with Image.open(full['path']) as image:self.assertEqual(image.size,(500,500))
            self.assertFalse(full['context_completeness_verified'])
            partial=read_figure(root,'lower',exact_region=True)
            self.assertEqual(partial['block_id'],'lower')
            with Image.open(partial['path']) as image:self.assertEqual(image.size,(500,250))
            with self.assertRaises(PermissionError):read_figure(root,'lower','unauthorized')

    def test_multiple_owners_never_choose_arbitrarily(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.package(root,ambiguous=True)
            result=read_figure(root,'lower')
            self.assertEqual(result['block_id'],'lower')
            self.assertEqual(result['status'],'needs_context_resolution')
            self.assertEqual(result['context_resolution'],'ambiguous_owners')
            self.assertEqual(set(result['required_visual_resource_ids']),{'whole','second'})


if __name__=='__main__':unittest.main()
