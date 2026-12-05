"""Regression coverage for source-level rank fusion and context hints."""

import tempfile
import unittest
from pathlib import Path

from research_agent.knowledge.store import put_blocks, put_object, write
from research_agent.rag.index import build
from research_agent.rag.search import search


class FirstPassRankingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def package(self, document, blocks, principal='alice'):
        package = self.root / document
        data = [{'page': 1, 'bbox': [10, 10, 220, 40], 'kind': 'text', **block} for block in blocks]
        write(package / 'manifest.json', {
            'document_id': document, 'source_hash': document, 'acl': [principal], 'title': document,
            'pages': [{'page': 1, 'object': put_blocks(package, data), 'block_ids': [row['block_id'] for row in data]}]
        })
        return package

    def test_long_block_cannot_crowd_distinct_source_evidence_out_of_channel(self):
        p = self.package('doc', [
            {'block_id': 'large', 'text': ('margin ' * 100 + 'unit ') * 48},
            {'block_id': 'detail', 'text': 'margin ' + 'calibration basis adjustment ' * 12},
        ])
        database = self.root / 'inline.db'
        build(database, [p], experimental=True)
        baseline = search(database, 'margin', 'alice', mode='lexical')
        revised = search(database, 'margin', 'alice', mode='lexical', first_pass_ranking=True)
        self.assertEqual([row['evidence_id'] for row in baseline['recall_candidates']], ['doc:large'])
        self.assertEqual({row['evidence_id'] for row in revised['recall_candidates']}, {'doc:large', 'doc:detail'})
        self.assertEqual(revised['ranking_channels']['text'], 2)
        self.assertLessEqual(len(revised['recall_candidates']), 20)

    def test_publication_context_locates_original_line_and_honors_acl(self):
        first = self.package('visible', [
            {'block_id': 'stamp', 'text': '27 November 2026 | 7:20AM HKT'},
            {'block_id': 'body', 'text': 'The fiscal year runs for 12 months.'},
        ])
        second = self.package('blocked', [
            {'block_id': 'stamp', 'text': '28 November 2026 | 8:20AM HKT'},
        ], principal='bob')
        database = self.root / 'context.db'
        build(database, [first, second], experimental=True, contextual=True)
        query = 'publication date timezone'
        result = search(database, query, 'alice', mode='lexical', limit=1)
        self.assertEqual([x['evidence_id'] for x in result['recall_candidates']], ['visible:stamp'])
        self.assertEqual(result['evidence'][0]['requested'][0]['text'], '27 November 2026 | 7:20AM HKT')
        self.assertNotIn('publication', result['evidence'][0]['retrieval_hint']['text'])
        self.assertEqual(result['ranking_channels']['context'], 1)
        self.assertFalse(search(database, query, 'alice', mode='lexical', first_pass_ranking=False)['evidence'])

    def test_chart_title_context_preserves_visual_source_and_budget(self):
        asset = put_object(self.root / 'doc', b'chart resource', '.png')
        p = self.package('doc', [
            {'block_id': 'graphic', 'kind': 'image', 'asset': asset, 'text': 'Source: Research Department',
             'bbox': [20, 95, 350, 310]},
            {'block_id': 'title', 'role': 'section_header', 'text': 'Robotics output forecast chart',
             'bbox': [20, 65, 330, 90]},
            {'block_id': 'label', 'text': 'East market and West market unit output',
             'bbox': [40, 115, 245, 133]},
        ])
        database = self.root / 'context.db'
        build(database, [p], experimental=True, contextual=True)
        result = search(database, 'robotics output forecast chart', 'alice', mode='lexical', limit=1)
        self.assertLessEqual(len(result['evidence']), 1)
        self.assertIn('doc:graphic', [x['evidence_id'] for x in result['recall_candidates']])
        graphic = search(database, 'robotics output forecast chart', 'alice', {'kinds': ['image']}, mode='lexical', limit=1)
        self.assertTrue(graphic['evidence'][0]['requires_vision'])
        self.assertTrue(graphic['evidence'][0]['retrieval_hint']['not_a_verified_fact'])
        self.assertEqual(graphic['evidence'][0]['requested'][0]['text'], 'Source: Research Department')


if __name__ == '__main__':
    unittest.main()
