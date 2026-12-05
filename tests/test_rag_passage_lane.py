import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from research_agent.knowledge.store import put_blocks, sha, write
from research_agent.rag.index import build
from research_agent.rag.passage_lane import add_passage_lane
from research_agent.rag.ranking import diversify_delivery, preserve_direct_head
from research_agent.rag.search import search


def package(folder, did, principal):
    blocks = [
        {'block_id': 'heading', 'page': 1, 'kind': 'text', 'role': 'section_header',
         'bbox': [0, 20, 100, 40], 'text': 'Comparative outlook'},
        {'block_id': 'body', 'page': 1, 'kind': 'text',
         'bbox': [0, 52, 100, 72], 'text': 'Top 3 sectors reported revenue above forecast.'},
    ]
    root = folder / did
    write(root / 'manifest.json', {'document_id': did, 'source_hash': did, 'acl': [principal], 'title': did,
        'pages': [{'page': 1, 'object': put_blocks(root, blocks), 'block_ids': ['heading', 'body']}]})
    return root


class PassageLaneTests(unittest.TestCase):
    def test_passage_lane_preserves_indexes_and_only_delivers_retrieved_native_block(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            source = folder / 'context.sqlite3'
            target = folder / 'lane.sqlite3'
            build(source, [package(folder, 'visible', 'alice'), package(folder, 'secret', 'bob')], experimental=True, contextual=True)
            before = sha(source.read_bytes())
            report = add_passage_lane(source, target)
            self.assertEqual(report['source_sha256'], before)
            self.assertEqual(sha(source.read_bytes()), before)
            self.assertTrue(report['source_payloads_preserved'])
            with closing(sqlite3.connect(source)) as a, closing(sqlite3.connect(target)) as b:
                self.assertEqual(a.execute('SELECT * FROM entry_context ORDER BY rowid').fetchall(),
                                 b.execute('SELECT * FROM entry_context ORDER BY rowid').fetchall())
            self.assertFalse(search(source, 'ranked', 'alice', mode='lexical')['evidence'])
            changed = search(target, 'ranked', 'alice', mode='lexical', evidence_completion=True, limit=1)
            self.assertEqual(changed['ranking_channels']['passage'], 1)
            self.assertEqual([e['evidence_id'] for e in changed['recall_candidates']], ['visible:body'])
            self.assertEqual(len(changed['evidence']), 1)
            self.assertEqual(changed['expanded_evidence_ids'], ['visible:body'])
            self.assertEqual(changed['evidence'][0]['requested'][0]['text'], 'Top 3 sectors reported revenue above forecast.')

    def test_diversity_preserves_ranked_universe_and_favors_complementary_query_terms(self):
        query = 'forecast revenue guidance'
        ranked = [
            {'entry_id': 'disclosure', 'score': .06, 'document_id': 'doc'},
            {'entry_id': 'duplicate', 'score': .056, 'document_id': 'doc'},
            {'entry_id': 'detail', 'score': .05, 'document_id': 'doc'},
        ]
        entries = {'disclosure': {'text': 'forecast revenue', 'kind': 'text'},
                   'duplicate': {'text': 'forecast revenue', 'kind': 'text'},
                   'detail': {'text': 'guidance', 'kind': 'text'}}
        passages = {'disclosure': ['heading', 'disclosure'], 'duplicate': ['heading', 'duplicate']}
        result = diversify_delivery(query, ranked, entries, {}, passages)
        self.assertEqual([row['entry_id'] for row in result], ['disclosure', 'detail', 'duplicate'])
        self.assertEqual([row['entry_id'] for row in ranked], ['disclosure', 'duplicate', 'detail'])
        guarded = diversify_delivery(query, ranked, entries, {}, passages, preferred=['disclosure', 'duplicate'])
        self.assertEqual([row['entry_id'] for row in guarded], ['disclosure', 'duplicate', 'detail'])

    def test_direct_head_is_matched_by_source_block_across_different_chunks(self):
        entries = {
            'passage': {'doc': 'report', 'block': 'related'},
            'enhanced': {'doc': 'report', 'block': 'direct'},
            'base': {'doc': 'report', 'block': 'direct'},
        }
        order, direct = preserve_direct_head(['passage', 'enhanced'], ['base'], entries, head_size=1)
        self.assertEqual(order, ['enhanced', 'passage'])
        self.assertEqual(direct, ['enhanced'])


if __name__ == '__main__':
    unittest.main()
