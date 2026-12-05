import tempfile
import unittest
from pathlib import Path
from research_agent.knowledge.store import write,put_object,put_blocks,read_blocks,asset_bytes,read
from research_agent.knowledge.recompress import recompress_package

class RecompressTests(unittest.TestCase):
    def fixture(self,root):
        data=b'Preserve exact financial evidence 1.40 1.33 6% may suggest.\n'*2000
        asset=put_object(root,data,'.pdf')
        rows=[{'block_id':'a','page':1,'kind':'text','text':'may suggest; not proven'},
              {'block_id':'ocr','page':1,'kind':'text','text':'OCR may be uncertain 6%','extraction':'ocr_candidate','bbox':[2,2,30,10]},
              {'block_id':'b','page':1,'kind':'chart','text':'6%','asset':{**asset,'format':'native_pdf_regions','regions':[{'page':1,'bbox':[0,0,100,100]}]}}]
        obj=put_blocks(root,rows)
        write(root/'manifest.json',{'document_id':'sample','acl':['local-owner'],'version':1,'status':'completed',
            'pages':[{'page':1,'object':obj,'block_ids':['a','ocr','b']}],'figure_ids':['b'],
            'page_context':{'asset':{**asset,'format':'native_pdf_document'}}})
        return data

    def test_shared_resource_and_text_remain_readable_and_source_immutable(self):
        with tempfile.TemporaryDirectory() as td:
            source=Path(td)/'source';dest=Path(td)/'dest';data=self.fixture(source)
            before=(source/'manifest.json').read_bytes()
            proof=recompress_package(source,dest)
            self.assertTrue(proof['smaller'])
            self.assertEqual(len(proof['resource_proofs']),1)
            self.assertEqual((source/'manifest.json').read_bytes(),before)
            rows=read_blocks(dest)
            self.assertEqual(rows[0]['text'],'may suggest; not proven')
            self.assertEqual(rows[1]['ocr_candidate_text'],'OCR may be uncertain 6%')
            self.assertEqual(rows[1]['text'],'')
            self.assertEqual(asset_bytes(dest,rows[2]['asset']),data)
            manifest=read(dest/'manifest.json')
            self.assertEqual(manifest['page_context']['asset']['path'],rows[2]['asset']['path'])
            self.assertEqual(manifest['status'],'needs_review')
            with self.assertRaises(ValueError):recompress_package(source,dest)

    def test_corrupt_source_resource_cannot_get_new_integrity_label(self):
        with tempfile.TemporaryDirectory() as td:
            source=Path(td)/'source';self.fixture(source)
            block=read_blocks(source)[2]
            (source/block['asset']['path']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):recompress_package(source,Path(td)/'dest')

    def test_raster_assets_keep_directly_readable_encoding(self):
        with tempfile.TemporaryDirectory() as td:
            import io
            from PIL import Image
            source=Path(td)/'source';destination=Path(td)/'dest'
            buffer=io.BytesIO();Image.new('RGB',(100,100),'white').save(buffer,'PNG')
            asset=put_object(source,buffer.getvalue(),'.png')
            blocks=[{'block_id':'image','page':1,'kind':'image','text':'','asset':{**asset,'format':'png'}}]
            obj=put_blocks(source,blocks)
            write(source/'manifest.json',{'document_id':'raster','acl':['local-owner'],'pages':[{'page':1,'object':obj,'block_ids':['image']}],'figure_ids':['image']})
            recompress_package(source,destination)
            output=read_blocks(destination)[0]['asset']
            self.assertTrue(output['path'].endswith('.png'))
            self.assertNotIn('encoding',output)
            self.assertEqual((destination/output['path']).read_bytes(),buffer.getvalue())

if __name__=='__main__':unittest.main()
