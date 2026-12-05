import copy
import tempfile
import unittest
from pathlib import Path

import fitz
import zstandard as zstd

from research_agent.knowledge.store import read_page_context,read_evidence,put_object,put_blocks,write,sha
from research_agent.knowledge.full_context import validate_witness


class PageContextTests(unittest.TestCase):
    def test_partial_context_advertises_only_retained_pages(self):
        with tempfile.TemporaryDirectory() as td:
            package=Path(td)/'package'
            with fitz.open() as pdf:
                pdf.new_page(width=150,height=200).insert_text((15,20),'Retained page')
                pdf.new_page(width=150,height=200)
                raw=pdf.tobytes()
            asset=put_object(package,raw,'.pdf')
            pages=[]
            for n in (1,2):
                block={'block_id':f'paragraph-{n}','page':n,'text':f'Source page {n}','kind':'text'}
                pages.append({'page':n,'block_ids':[block['block_id']],'object':put_blocks(package,[block])})
            write(package/'manifest.json',{'document_id':'partial','source_hash':'fixture','acl':['alice'],
                'pages':pages,'page_context':{'asset':asset,'coverage':'selected_pages',
                    'full_page_pixels_verified':True,'verified_dpi':[180],
                    'pages':[{'page':1,'rotation':0,'bbox':[0.,0.,150.,200.]}]}})
            mixed=read_evidence(package,['paragraph-1','paragraph-2'],'alice')
            self.assertEqual(mixed['page_context_fallback']['pages'],[1])
            self.assertNotIn('page_context_fallback',read_evidence(package,['paragraph-2'],'alice'))
            retained=read_page_context(package,1,'alice')
            self.assertTrue(Path(retained['path']).is_file())
            with self.assertRaisesRegex(ValueError,'not retained'):
                read_page_context(package,2,'alice')

    def test_page_reads_only_package_and_preserves_pixels(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);source=root/'original.pdf';package=root/'package'
            with fitz.open() as pdf:
                page=pdf.new_page(width=300,height=400)
                page.insert_text((30,50),'Revenue -12.5% FY2026')
                page.draw_rect(fitz.Rect(30,100,150,200),color=(0,0,1))
                pdf.save(source)
            raw=source.read_bytes()
            with fitz.open(stream=raw,filetype='pdf') as pdf:
                expected=sha(pdf[0].get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False).samples)
            compressed=zstd.ZstdCompressor().compress(raw)
            asset=put_object(package,compressed,'.pdf.zst')
            asset.update(encoding='zstandard',uncompressed_sha256=sha(raw),uncompressed_bytes=len(raw),format='native_pdf_document')
            write(package/'manifest.json',{'document_id':'fixture','source_hash':sha(raw),'acl':['alice'],
                 'page_context':{'asset':asset,'full_page_pixels_verified':True,'verified_dpi':[144,180,216],
                                 'pages':[{'page':1,'rotation':0,'bbox':[0.,0.,300.,400.]}]}})
            # Only this test-generated original is removed; the package must be self-contained.
            source.unlink()
            result=read_page_context(package,1,'alice')
            pix=fitz.Pixmap(result['path'])
            self.assertEqual(sha(pix.samples),expected)
            self.assertFalse(result['source_pdf_required_at_read_time'])
            with self.assertRaises(PermissionError):read_page_context(package,1,'bob')
            for invalid in [0,2,True]:
                with self.assertRaises(ValueError):read_page_context(package,invalid,'alice')
            with self.assertRaises(ValueError):read_page_context(package,1,'alice',dpi=72)
            (package/asset['path']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):read_page_context(package,1,'alice')

    def test_witness_needs_all_pages_resolutions_and_exact_pixels(self):
        inventory={'pages':[{'page':1}]}
        record={'source_hash':'s','container_hash':'c','source_inventory':inventory,'candidate_inventory':inventory}
        samples=[{'dpi':dpi,'width':10,'height':20,'sha256':'same'} for dpi in [144,180,216]]
        source={'source_sha256':'s','groups':{'page-0001':samples}}
        candidate={'source_sha256':'c','groups':copy.deepcopy(source['groups'])}
        validate_witness(record,source,candidate,'s','c')
        changed=copy.deepcopy(candidate);changed['groups']['page-0001'][1]['sha256']='different'
        with self.assertRaises(ValueError):validate_witness(record,source,changed,'s','c')
        with self.assertRaises(ValueError):validate_witness(record,source,{'source_sha256':'c','groups':{}},'s','c')
        shortened=copy.deepcopy(source);shortened['groups']['page-0001'].pop()
        with self.assertRaises(ValueError):validate_witness(record,shortened,{'source_sha256':'c','groups':shortened['groups']},'s','c')


if __name__=='__main__':unittest.main()
