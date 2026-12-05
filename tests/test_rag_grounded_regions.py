"""Regression coverage for original-table and composite-figure retrieval."""
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import fitz

from research_agent.knowledge.store import put_blocks, put_object, write
from research_agent.rag.grounded_regions import (
    COMPOSITE_OCR_HINT, COVER_PAIRS_HINT, _table_rows, grounded_representations,
)
from research_agent.rag.index import augment_context, build
from research_agent.rag.search import search


def block(key, box, text='', **fields):
    return {'block_id': key, 'page': 1, 'bbox': box, 'text': text, 'kind': 'text', **fields}


def make_package(package):
    with fitz.open() as report:
        page = report.new_page()
        for y, label, value in [(50,'Stock Rating','Underweight'),
                                (65,'Price Target','$175.00'),
                                (80,'Close (Nov 24, 2026)','$179.23')]:
            page.insert_text((45,y), label, fontsize=8)
            page.insert_text((182,y), value, fontsize=8)
        page.insert_text((45,98), 'OUTSIDE TABLE', fontsize=8)
        native = put_object(package, report.tobytes(), '.pdf')
    table = [40,35,245,88]
    regions = [{'page':1,'bbox':table}]
    cover = {**block('cover',table,'175.00 179.23'),'kind':'table',
             'asset':{**native,'format':'native_pdf_regions','regions':regions}, 'regions':regions}
    diagram = put_object(package,b'fixture image','.png')
    composite = [35,150,340,300]
    rows = [
        cover,
        block('caption',[40,133,256,146],'Exhibit 2: MATRIX concept'),
        {**block('matrix',composite,role='figure'),
         'kind':'unknown','regions':[{'page':1,'bbox':composite}], 'asset':diagram},
        block('ocr',[40,154,250,166],'Edge inference sharded network',extraction='ocr_candidate'),
        block('wrong',[40,302,250,312],'Wrong linked caption',extraction='ocr_candidate'),
        block('inbounds_unlinked',[46,169,235,184],'Unlinked inside text'),
        {**block('frame',[25,335,350,475],role='figure'),'kind':'unknown','asset':diagram,
         'regions':[{'page':1,'bbox':[25,335,350,475]}]},
        block('overlay',[46,191,235,204],'Watermark',source_overlay=True),
    ]
    write(package/'manifest.json', {'document_id':'doc', 'acl':['alice'], 'source_hash':'source',
        'page_context':{'source_hash':'source','full_page_pixels_verified':True,'text_layer_exact':True,'asset':native},
        'pages':[{'page':1,'object':put_blocks(package,rows),'block_ids':[b['block_id'] for b in rows]}]})


class GroundedRegionsTests(unittest.TestCase):
    def test_native_cover_pairs_use_the_original_table_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/'pack'
            make_package(package)
            old = root/'old.db'
            new = root/'new.db'
            build(old,[package],experimental=True)
            proof = augment_context(old,new,grounded_regions=True)
            self.assertEqual(proof['grounded_region_rows'][COVER_PAIRS_HINT],1)
            with closing(sqlite3.connect(new)) as db:
                text, = db.execute('SELECT text FROM entries WHERE provenance=?',(COVER_PAIRS_HINT,)).fetchone()
            self.assertIn('Stock Rating | Underweight',text)
            self.assertIn('Price Target | $175.00',text)
            self.assertIn('Close (Nov 24, 2026) | $179.23',text)
            self.assertNotIn('OUTSIDE TABLE',text)
            answer = search(new,'cover price target close stock rating','alice',mode='lexical',
                            evidence_completion=True,limit=1)
            shown = answer['evidence'][0]
            self.assertEqual(shown['block_id'],'cover')
            self.assertTrue(shown['requires_vision'])
            self.assertEqual(shown['retrieval_hint']['provenance'],COVER_PAIRS_HINT)
            self.assertTrue(shown['retrieval_hint']['not_a_verified_fact'])
            self.assertEqual(shown['requested'][0]['text'],'175.00 179.23')

    def test_independent_composite_owner_uses_only_actual_group_text(self):
        rows = [
            {**block('matrix',[40,100,360,320],role='figure'),'kind':'unknown','asset':{'path':'matrix.png'}},
            block('caption',[42,85,205,97],'Exhibit 2: MATRIX concept'),
            block('ocr',[42,130,320,150],ocr_candidate_text='Edge inference sharded network',visual_evidence_ids=['matrix']),
            block('wrong',[40,322,250,332],ocr_candidate_text='Wrong linked caption',visual_evidence_ids=['matrix']),
            block('ambiguous',[40,156,250,166],ocr_candidate_text='Ambiguous ownership',visual_evidence_ids=['matrix','frame']),
            block('nearby',[40,179,250,196],'Unlinked inside text'),
        ]
        entry, = list(grounded_representations(None,{},rows,set()))
        self.assertEqual(entry['key'],'matrix')
        self.assertEqual(entry['provenance'],COMPOSITE_OCR_HINT)
        self.assertEqual(entry['source_ids'],['matrix','caption','ocr'])
        self.assertEqual(entry['text'],'Exhibit 2: MATRIX concept\nEdge inference sharded network')
        self.assertEqual(list(grounded_representations(None,{},rows,{'matrix'})),[])

    def test_repeated_multicolumn_layout_omits_incomplete_rows(self):
        cells = [
            (40, [(45,'Fiscal year'),(176,'2025'),(225,'2026'),(274,'2027')]),
            (58, [(45,'Revenue'),(176,'150'),(225,'167'),(274,'182')]),
            (76, [(45,'Operating income'),(176,'(15)'),(225,'-'),(274,'21')]),
            (94, [(45,'Incomplete row'),(176,'10'),(274,'40')]),
            (112,[(45,'Misaligned'),(171,'1'),(197,'2'),(245,'3')]),
        ]
        words = [ (x,y,x+max(5,len(value)*4),y+8,value)
                  for y,row in cells for x,value in row ]
        self.assertEqual(_table_rows(words,[40,32,305,131]),[
            ('Fiscal year','2025','2026','2027'),
            ('Revenue','150','167','182'),
            ('Operating income','(15)','-','21'),
        ])

    def test_unlabelled_composite_is_a_raw_hit_and_points_to_visible_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/'pack'
            make_package(package)
            base = root/'base.db'
            legacy = root/'legacy.db'
            candidate = root/'candidate.db'
            build(base,[package],experimental=True)
            augment_context(base,legacy)
            augment_context(base,candidate,grounded_regions=True)
            query = 'MATRIX concept edge inference sharded network'
            options = {'principal':'alice','mode':'lexical','evidence_completion':True,
                       'typed_delivery':True,'evidence_type':'visual','limit':1}
            before = search(legacy,query,**options)
            self.assertNotIn('doc:matrix',{hit['evidence_id'] for hit in before['recall_candidates']})
            after = search(candidate,query,**options)
            self.assertIn('doc:matrix',{hit['evidence_id'] for hit in after['recall_candidates']})
            shown, = after['evidence']
            self.assertEqual(shown['block_id'],'matrix')
            self.assertEqual(shown['primary_visual_resources'],['matrix'])
            self.assertEqual(shown['retrieval_hint']['provenance'],COMPOSITE_OCR_HINT)
            self.assertTrue(shown['retrieval_hint']['not_a_verified_fact'])
            self.assertNotIn('caption',{b['block_id'] for b in shown['requested']+shown['related']})

    def test_added_representations_preserve_legacy_index_rows_and_acl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/'pack'
            make_package(package)
            base = root/'base.db'
            shared = root/'shared.db'
            chosen = root/'chosen.db'
            build(base,[package],experimental=True)
            augment_context(base,shared)
            augment_context(base,chosen,grounded_regions=True)
            with closing(sqlite3.connect(shared)) as prior, closing(sqlite3.connect(chosen)) as candidate:
                for table in ['docs','entries','entry_context']:
                    original = prior.execute(f'SELECT rowid,* FROM {table} ORDER BY rowid').fetchall()
                    current = candidate.execute(f'SELECT rowid,* FROM {table} ORDER BY rowid LIMIT ?',
                                                (len(original),)).fetchall()
                    self.assertEqual(current,original)
            self.assertFalse(search(chosen,'cover price target','bob',mode='lexical')['recall_candidates'])


if __name__ == '__main__':
    unittest.main()

