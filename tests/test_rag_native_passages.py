import unittest

from research_agent.rag.passage_index import native_passage_hints


class NativePassageTests(unittest.TestCase):
    def test_literal_continuations_keep_source_ids_and_scope(self):
        def block(key, text, box, **values):
            return {'block_id': key, 'text': text, 'bbox': box, 'page': 1, 'kind': 'text',
                    'role': 'paragraph', **values}

        data = [
            {**block('heading', 'Simulation evaluation', [20, 30, 300, 45]), 'role': 'section_header'},
            block('prior', 'Companies use real hardware for evaluation.', [20, 55, 302, 69]),
            block('fragment', 'It is hard to scale.', [20, 71, 299, 84]),
            block('other-column', 'Unrelated target price.', [330, 71, 535, 84]),
            block('unchecked', 'OCR could change a number.', [20, 86, 300, 100], extraction='ocr_candidate'),
            {**block('other-page', 'Different disclosure period.', [20, 87, 300, 101]), 'page': 2},
        ]
        entries = {key: (text, ids) for key, text, ids in native_passage_hints(data)}
        text, ids = entries['fragment']
        self.assertEqual(ids, ['fragment','heading','prior'])
        self.assertIn('real hardware', text)
        self.assertIn('It is hard to scale.', text)
        self.assertNotIn('target price', text)
        self.assertNotIn('Different disclosure period', text)
        self.assertNotIn('unchecked', entries)

    def test_financial_aliases_preserve_own_numbers(self):
        block = {'block_id': 'bullet', 'text': 'Outside of the Mag7, flows were -12.5%.',
                 'page': 1, 'kind': 'text', 'role': 'list_item', 'bbox': [20, 60, 300, 80]}
        key, text, ids = next(native_passage_hints([block]))
        self.assertEqual((key, ids), ('bullet',['bullet']))
        self.assertIn('Mag 7', text)
        self.assertIn('excluding', text)
        self.assertIn('-12.5%', text)


if __name__ == '__main__':
    unittest.main()
