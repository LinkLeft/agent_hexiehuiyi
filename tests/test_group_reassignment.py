import copy
import tempfile
import unittest
from pathlib import Path
import fitz
from research_agent.knowledge.group_revision import reassign
from research_agent.knowledge.store import sha, put_object, put_blocks, write, read_figure, read_evidence


class ReassignmentTests(unittest.TestCase):
    def blocks(self, asset=None):
        def group(key, bbox, members):
            regions = [{'page':1, 'bbox':bbox}]
            return {'block_id':key, 'page':1, 'kind':'image', 'text':'', 'bbox':bbox,
                    'regions':regions, 'member_ids':members, 'related_ids':[m for m in members if m != key],
                    'asset':{**(asset or {}), 'format':'native_pdf_regions', 'regions':regions}}
        return [group('icon',[0,0,100,80],['icon','caption']),
                group('chart',[0,50,200,180],['chart','caption','source']),
                {'block_id':'caption','page':1,'kind':'text','text':'Exhibit 1; FY 2026', 'bbox':[5,55,150,70]},
                {'block_id':'source','page':1,'kind':'text','text':'Source; units USD', 'bbox':[5,160,150,175]},
                {'block_id':'ballot','page':1,'kind':'text','text':'Survey invitation', 'bbox':[5,20,90,35]}]

    def change(self, blocks):
        return {'icon': {'previous_group_hash':sha(blocks[0]), 'reason':'Source-reviewed icon/caption separation',
                         'member_ids':['icon','ballot'], 'regions':[{'page':1,'bbox':[0,0,100,40]}]}}

    def test_reassignment_preserves_text_and_retains_correct_owner(self):
        blocks = self.blocks(); before = copy.deepcopy(blocks)
        result = reassign(blocks, self.change(blocks), {1:[0,0,200,200]})
        self.assertEqual(blocks, before)
        self.assertEqual(result[1:], blocks[1:])
        self.assertEqual(result[0]['member_ids'], ['ballot','icon'])
        self.assertEqual(result[0]['related_ids'], ['ballot'])
        self.assertEqual(result[0]['bbox'], [0,0,100,40])
        change = self.change(blocks)
        result = reassign(blocks, change, {1:[0,0,200,200]})
        change['icon']['regions'][0]['bbox'][0] = 20
        self.assertEqual(result[0]['bbox'], [0,0,100,40])

    def test_stale_unknown_clipped_and_orphaned_members_rejected(self):
        blocks = self.blocks()
        cases = []
        change = self.change(blocks); change['icon']['previous_group_hash'] = 'stale'; cases.append((blocks,change,'Stale'))
        change = self.change(blocks); change['icon']['member_ids'].append('missing'); cases.append((blocks,change,'existing IDs'))
        change = self.change(blocks); change['icon']['regions'][0]['bbox'] = [0,0,100,25]; cases.append((blocks,change,'clips'))
        altered = copy.deepcopy(blocks); altered[1]['member_ids'].remove('caption'); altered[1]['related_ids'].remove('caption')
        cases.append((altered,self.change(altered),'remaining visual owner'))
        for original, change, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError,message):
                reassign(original,change,{1:[0,0,200,200]})

    def test_cross_page_member_regions_and_cycles_not_silently_clipped(self):
        blocks = self.blocks(); blocks[4]['regions'] = [{'page':1,'bbox':[5,20,90,35]}, {'page':2,'bbox':[5,5,90,35]}]
        with self.assertRaisesRegex(ValueError,'clips'): reassign(blocks,self.change(blocks),{1:[0,0,200,200],2:[0,0,200,200]})
        blocks = self.blocks()
        for i in (0,1):
            blocks[i]['bbox'] = [0,0,200,200]; blocks[i]['regions'] = [{'page':1,'bbox':[0,0,200,200]}]
        change = {b['block_id']: {'previous_group_hash':sha(b), 'reason':'Synthetic cycle rejection',
                                  'member_ids':['icon','chart','caption','source','ballot'],
                                  'regions':[{'page':1,'bbox':[0,0,200,200]}]} for b in blocks[:2]}
        with self.assertRaisesRegex(ValueError,'Cyclic'): reassign(blocks,change,{1:[0,0,200,200]})

    def test_actual_reader_resolves_title_to_chart_and_invitation_to_icon(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with fitz.open() as pdf:
                p = pdf.new_page(width=200,height=200)
                p.insert_text((5,30),'Survey invitation'); p.insert_text((5,65),'Exhibit 1; FY 2026')
                p.insert_text((5,170),'Source; units USD'); raw = pdf.tobytes()
            asset = put_object(root,raw,'.pdf'); blocks = self.blocks(asset)
            blocks = reassign(blocks,self.change(blocks),{1:[0,0,200,200]})
            obj = put_blocks(root,blocks)
            write(root/'manifest.json',{'document_id':'synthetic','acl':['local-owner'],
                  'pages':[{'page':1,'object':obj,'block_ids':[b['block_id'] for b in blocks]}]})
            self.assertEqual(read_figure(root,'caption')['block_id'],'chart')
            self.assertEqual(read_figure(root,'ballot')['block_id'],'icon')
            evidence = read_evidence(root,['caption'])
            self.assertNotIn('icon', {b['block_id'] for b in evidence['requested']+evidence['related']})

    def test_partial_source_snippet_preserved_without_claiming_mixed_block(self):
        blocks=self.blocks();change=self.change(blocks)
        snippet={'page':1,'bbox':[5,5,50,15],'source_text':'Figure 1:', 'purpose':'Number inside mixed source block'}
        change['icon']['context_regions']=[snippet]
        result=reassign(blocks,change,{1:[0,0,200,200]})
        self.assertEqual(result[0]['context_snippets'],[snippet])
        snippet['bbox'][1]=100
        self.assertEqual(result[0]['context_snippets'][0]['bbox'][1],5)
        with self.assertRaisesRegex(ValueError,'clips source snippet'):
            reassign(blocks,change,{1:[0,0,200,200]})


if __name__ == '__main__': unittest.main()
