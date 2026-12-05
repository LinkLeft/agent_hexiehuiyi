import unittest
from research_agent.knowledge.benchmark_mapping import propose_ref,exhibit_numbers


class MappingTests(unittest.TestCase):
    def test_cross_page_caption_and_ambiguous_owners_stay_unverified(self):
        blocks=[{'block_id':'caption','page':1,'text':'Exhibit 1: Forecasts','visual_evidence_ids':['table','other']},
                {'block_id':'table','page':1,'text':'','asset':{'path':'a'},'regions':[{'page':1},{'page':2}]},
                {'block_id':'other','page':1,'text':'','asset':{'path':'b'},'regions':[{'page':1}]},
                {'block_id':'body','page':2,'text':'continued'}]
        result=propose_ref({'page':2,'scope':'Exhibit 1'},blocks)
        self.assertIn('caption',result['candidate_ids'])
        self.assertIn('table',result['candidate_ids'])
        self.assertTrue(result['issues'])
        self.assertFalse(result['gold_evidence_verified'])

    def test_split_anchor_and_page_only_scope(self):
        blocks=[{'block_id':'a','page':1,'text':'Revenue growth'}, {'block_id':'b','page':1,'text':'remains uncertain'}]
        result=propose_ref({'page':1,'text_anchor':'growth remains'},blocks)
        self.assertEqual(result['candidate_ids'],['a','b'])
        self.assertEqual(propose_ref({'page':1},blocks)['candidate_ids'],[])
        self.assertEqual(exhibit_numbers('Exhibits 16–21'),list(range(16,22)))
        self.assertEqual(exhibit_numbers('Exhibits 7 and 8'),[7,8])
        self.assertEqual(exhibit_numbers('Exhibit 13, BVPS subtable'),[13])


if __name__=='__main__':unittest.main()
