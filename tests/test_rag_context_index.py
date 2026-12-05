"""Context retrieval hints remain separate from immutable document evidence."""
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from research_agent.knowledge.store import put_blocks, put_object, read_blocks, sha, write
from research_agent.rag.context_index import contextual_hints
from research_agent.rag.index import augment_context, build


def fixture_rows():
    def block(key, box, text='', **fields):
        return {'block_id': key, 'page': 1, 'bbox': box, 'text': text, 'kind': 'text', **fields}

    return [
        block('stamp', [40, 18, 225, 38], '27 November 2026 | 7:20AM HKT', role='page_header'),
        block('title', [55, 110, 362, 130], 'Robotics shipments by geography', role='section_header'),
        {**block('chart', [40, 132, 420, 316]), 'kind': 'image', 'asset': {'path': 'chart'}},
        block('legend', [200, 150, 300, 170], 'Mainland China'),
        block('candidate', [100, 188, 200, 208], ocr_candidate_text='Global ex-China'),
        block('overlay', [112, 200, 231, 230], 'Internal watermark', source_overlay=True),
        block('unrelated', [430, 115, 560, 190], 'Unrelated earnings in the adjacent column', role='section_header'),
        {**block('blank-border', [12, 70, 570, 700]), 'kind': 'unknown', 'role': 'figure', 'asset': {'path': 'frame'}},
    ]


class ContextIndexTests(unittest.TestCase):
    def test_only_supported_visual_hints_and_located_date(self):
        hints = {hint[0]: hint[1:] for hint in contextual_hints(fixture_rows())}
        self.assertEqual(hints['stamp'][:2], ('publication_line', ['stamp']))
        self.assertNotIn('blank-border', hints)
        role, keys, text, extra = hints['chart']
        self.assertEqual(role, 'visual_group')
        self.assertEqual(set(keys), {'chart', 'title', 'legend', 'candidate'})
        self.assertIn('shipments by geography', text)
        self.assertNotIn('watermark', text)
        self.assertTrue(extra['ocr'])

    def test_augment_keeps_existing_rows_and_returns_real_block_pointer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / 'package'
            rows = fixture_rows()
            for block in rows:
                if block.get('asset'):
                    block['asset'] = put_object(package, b'fixture image bytes', '.png')
                if 'ocr_candidate_text' in block:
                    block.update(text=block.pop('ocr_candidate_text'), extraction='ocr_candidate')
            object = put_blocks(package, rows)
            manifest = {'document_id': 'doc', 'source_hash': 'doc', 'acl': ['alice'], 'pages': [
                {'page': 1, 'object': object, 'block_ids': [b['block_id'] for b in rows]}]}
            write(package / 'manifest.json', manifest)
            old = root / 'old.sqlite3'
            new = root / 'new.sqlite3'
            build(old, [package], experimental=True)
            old_hash = sha(old.read_bytes())
            proof = augment_context(old, new)
            self.assertEqual(sha(old.read_bytes()), old_hash)
            self.assertEqual(proof['added_visual_rows'], 1)
            with closing(sqlite3.connect(new)) as db:
                result = db.execute('SELECT e.block,e.provenance,e.requires_vision FROM entries e JOIN context_terms t ON e.rowid=t.rowid WHERE context_terms MATCH ?', ('geography',)).fetchall()
                self.assertIn(('chart', 'visual_search_hint_with_ocr', 1), result)
            chart, = read_blocks(package, ['chart'], principal='alice')
            self.assertEqual(chart['text'], '')
            self.assertEqual(chart['bbox'], [40, 132, 420, 316])


if __name__ == '__main__':
    unittest.main()
