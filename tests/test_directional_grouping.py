import copy
import unittest
from research_agent.knowledge.directional_grouping import group_page

def block(key,box,text='',kind='text',**kw):
    return dict(block_id=key,page=1,bbox=box,text=text,kind=kind,**kw)

class DirectionalTests(unittest.TestCase):
    def page(self,blocks,atoms=()):return dict(page=1,width=600,height=800,blocks=blocks,atoms=list(atoms))
    def test_title_down_note_up_and_order_independent(self):
        blocks=[block('upper',[20,90,250,250],kind='chart'),block('lower',[20,310,250,480],kind='chart'),
            block('note',[20,257,250,266],'Source: Company'),block('title',[20,280,250,303],'Exhibit 2: next')]
        result=group_page(self.page(blocks));reverse=group_page(self.page(list(reversed(blocks))))
        by={b['block_id']:b for b in result['blocks']};rev={b['block_id']:b for b in reverse['blocks']}
        self.assertEqual(by,rev);self.assertEqual(by['upper']['member_ids'],['upper','note'])
        self.assertEqual(by['lower']['member_ids'],['lower','title']);self.assertLess(by['upper']['bbox'][3],280)
    def test_long_note_chain_and_context_outside_crop(self):
        blocks=[block('f',[220,200,570,400],kind='table'),block('title',[220,180,570,195],'Exhibit 7: catalysts'),
            block('body',[220,130,570,170],'Could happen gradually, pending verification. '*3),
            block('source',[220,407,570,427],'Source: Research. Inclusion criteria...'),
            block('legend',[220,433,570,440],'Blue indicates included companies.'),
            block('caution',[220,445,570,464],'Returns are unaudited, past performance is not a guarantee.'),
            block('next',[220,480,570,493],'Exhibit 8: Other')]
        f=group_page(self.page(blocks))['blocks'][0]
        self.assertEqual(set(f['member_ids']),{'f','title','source','legend','caution'})
        self.assertEqual(f['context_ids'],['body']);self.assertGreater(f['bbox'][1],170)
    def test_model_box_not_allowed_to_move_native_note_to_icon(self):
        atoms=[{'id':'a','bbox':[225,405,400,414],'text':'Source: Research'}]
        blocks=[block('table',[225,200,570,400],kind='table'),block('icon',[199,450,237,480],kind='image'),
            block('source',[40,250,307,702],'Source: Research',atom_ids=['a'],extraction='native')]
        source=copy.deepcopy(blocks);out=group_page(self.page(blocks,atoms))
        self.assertIn('source',out['blocks'][0]['member_ids']);self.assertNotIn('source',out['blocks'][1]['member_ids'])
        self.assertEqual(blocks,source)
    def test_scan_section_excludes_footer_and_retains_ocr(self):
        blocks=[block('head',[40,200,390,215],'Limitations',role='section_header',extraction='ocr_candidate'),
            block('body',[40,220,390,400],'Unverified digits',role='text',extraction='ocr_candidate'),
            block('footer',[40,700,570,720],'Disclosure',role='page_footer',extraction='ocr_candidate')]
        out=group_page(self.page(blocks));s=next(b for b in out['blocks'] if b['block_id']=='head-section')
        self.assertEqual(s['member_ids'],['head-section','head','body']);self.assertLess(s['bbox'][3],410)
        self.assertEqual(out['blocks'][1]['extraction'],'ocr_candidate')
