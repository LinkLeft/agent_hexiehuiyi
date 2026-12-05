import copy
import unittest
import tempfile
from pathlib import Path
import fitz

from research_agent.knowledge.group_revision import expand, validate_context_regions


class GroupRevisionTests(unittest.TestCase):
    def setUp(self):
        self.regions = [{"page":1,"bbox":[10,10,50,50]}]
        self.blocks = [
            {"block_id":"g","page":1,"text":"", "bbox":[10,10,50,50],
             "regions":self.regions,"asset":{"format":"native_pdf_regions","regions":self.regions},
             "member_ids":["g"],"related_ids":[]},
            {"block_id":"note","page":1,"bbox":[10,55,65,65],"text":"EPS -1.32; 2026e"}]

    def test_expansion_keeps_text_originals_and_links_members(self):
        original = copy.deepcopy(self.blocks)
        revised = expand(self.blocks,{"g":["note"]},{1:[0,0,100,100]})
        self.assertEqual(self.blocks,original)
        self.assertEqual(revised[1],original[1])
        self.assertEqual(revised[0]["regions"],[{"page":1,"bbox":[8.,8.,67.,67.]}])
        self.assertEqual(revised[0]["asset"]["regions"],revised[0]["regions"])
        self.assertEqual(revised[0]["member_ids"],["g","note"])
        self.assertEqual(revised[0]["related_ids"],["note"])

    def test_cross_page_note_retains_separate_source_region(self):
        self.blocks[1]["page"] = 2
        revised = expand(self.blocks,{"g":["note"]},{1:[0,0,100,100],2:[0,0,100,100]})
        self.assertEqual([r["page"] for r in revised[0]["regions"]],[1,2])
        self.assertEqual(revised[0]["regions"][1]["bbox"],[8.,53.,67.,67.])

    def test_distant_same_page_note_does_not_capture_intervening_chart(self):
        self.blocks[1]['bbox'] = [10,85,65,95]
        revised = expand(self.blocks, {'g':['note']}, {1:[0,0,100,100]},
                         separate_members={'g':['note']})
        self.assertEqual(revised[0]['regions'], [
            {'page':1,'bbox':[8.,8.,52.,52.]},
            {'page':1,'bbox':[8.,83.,67.,97.]},
        ])
        self.assertEqual(revised[0]['asset']['regions'], revised[0]['regions'])
        self.assertIn('note', revised[0]['member_ids'])
        self.assertEqual(revised[1], self.blocks[1])
        with self.assertRaises(ValueError):
            expand(self.blocks, {'g':['note']}, {1:[0,0,100,100]}, separate_members={'g':['unknown']})

    def test_unknown_or_outside_member_is_rejected(self):
        with self.assertRaises(KeyError):expand(self.blocks,{"g":["unknown"]},{1:[0,0,100,100]})
        self.blocks[1]["bbox"]=[10,55,101,65]
        with self.assertRaises(ValueError):expand(self.blocks,{"g":["note"]},{1:[0,0,100,100]})

    def test_refined_member_bounds_do_not_expand_to_coarse_model_rectangle(self):
        self.blocks[1]['bbox']=[0,0,95,95]
        result=expand(self.blocks,{'g':['note']},{1:[0,0,100,100]},
                      {'note':[10,55,65,65]})
        self.assertEqual(result[0]['bbox'],[8.,8.,67.,67.])
        self.assertEqual(result[1],self.blocks[1])
        with self.assertRaises(ValueError):
            expand(self.blocks,{'g':['note']},{1:[0,0,100,100]}, {'unknown':[10,55,65,65]})

    def test_context_snippet_binds_native_source_geometry_without_shrinking_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'source.pdf'
            pdf = fitz.open(); page = pdf.new_page(width=200, height=200)
            page.insert_text((20, 100), 'Company title')
            bbox = list(page.search_for('Company title')[0]); pdf.save(source); pdf.close()
            context = {'g': [{'page': 1, 'bbox': bbox, 'source_text': 'Company title', 'purpose': 'company identity'}]}
            validate_context_regions(source, context)
            result = expand(self.blocks, {'g': ['note']}, {1: [0,0,200,200]}, context_regions=context)
            self.assertEqual(len(result[0]['regions']), 2)
            self.assertEqual(result[1], self.blocks[1])
            self.assertEqual(result[0]['member_ids'], ['g', 'note'])
            context['g'][0]['bbox'][0] += 10
            with self.assertRaisesRegex(ValueError, 'source text geometry'): validate_context_regions(source, context)
            context['g'][0]['bbox'] = [0,0,210,20]
            with self.assertRaisesRegex(ValueError, 'outside original'): expand(self.blocks, {'g':['note']}, {1:[0,0,200,200]}, context_regions=context)


if __name__ == '__main__':unittest.main()
