import tempfile
import unittest
from pathlib import Path

from research_agent.knowledge.store import put_blocks, put_object, write
from research_agent.rag.index import build
from research_agent.rag.search import execute_plan, search


def package(folder, doc, blocks, principal='alice'):
    rows = [{'page': 1, 'kind': 'text', 'bbox': [0,20,220,40], **block} for block in blocks]
    path = folder/doc
    write(path/'manifest.json', {'document_id': doc, 'acl': [principal], 'title': doc, 'source_hash': doc,
        'pages': [{'page': 1, 'object': put_blocks(path, rows), 'block_ids': [row['block_id'] for row in rows]}]})
    return path


class TypedDeliveryTests(unittest.TestCase):
    def test_visual_evidence_recovers_lower_ranked_figure_under_same_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            asset = put_object(root/'report', b'illustrative figure bytes', '.png')
            p = package(root, 'report', [
                *[{'block_id': f'text{i:02}', 'text': 'profit margin profit margin forecast'} for i in range(11)],
                {'block_id': 'figure', 'kind': 'image', 'asset': asset, 'bbox': [30,90,350,250],
                 'text': 'profit margin percentage unit by category' + ' sample' * 30},
            ])
            database = root/'index.sqlite3'
            build(database, [p], experimental=True)
            before = search(database,'profit margin','alice',mode='lexical',limit=1,evidence_completion=True)
            result = search(database,'profit margin','alice',mode='lexical',limit=1,evidence_completion=True,
                            typed_delivery=True,evidence_type='visual')
            self.assertEqual(result['recall_candidates'],before['recall_candidates'])
            self.assertNotIn('report:figure', before['expanded_evidence_ids'])
            self.assertEqual(result['typed_delivery']['selected_ids'],['report:figure'])
            self.assertEqual(len(result['evidence']),1)
            self.assertTrue(result['evidence'][0]['requires_vision'])
            self.assertLessEqual(len(result['recall_candidates']),20)
            self.assertEqual(len(result['typed_delivery']['candidates']),len(result['recall_candidates']))
            self.assertIn('not_selected_budget',{c['disposition'] for c in result['typed_delivery']['candidates']})

    def test_text_route_prefers_citable_body_without_accidental_ocr_or_title(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = put_object(root/'report', b'exhibit bytes', '.png')
            p = package(root, 'report', [
                {'block_id': 'title', 'role': 'section_header', 'text': 'profit outlook'},
                {'block_id': 'figure', 'kind': 'chart', 'asset': image,'bbox':[20,90,260,280],
                 'text': 'profit outlook profit outlook chart projected EPS'},
                {'block_id': 'body', 'text': 'Outlook reflects strong profit but excludes foreign exchange effects.'},
            ])
            database = root/'index.sqlite3'
            build(database, [p], experimental=True)
            result = search(database,'profit outlook','alice',mode='lexical',limit=1,typed_delivery=True,evidence_type='text')
            self.assertEqual(result['typed_delivery']['selected_ids'],['report:body'])
            self.assertEqual(result['evidence'][0]['requested'][0]['text'],
                             'Outlook reflects strong profit but excludes foreign exchange effects.')

    def test_visual_preference_leaves_slots_for_source_assumptions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = put_object(root/'report', b'exhibit bytes', '.png')
            p = package(root, 'report', [
                {'block_id': 'assumption', 'text': 'Scenario prices and probability assume lower volatility.'},
                {'block_id': 'probability', 'text': 'Scenario probability reflects option prices.'},
                *[{'block_id':f'figure{i}', 'kind':'image', 'asset':image, 'bbox':[20,90,310,280],
                   'text': 'Scenario probability prices chart ' + ' category' * 20} for i in range(4)],
            ])
            database = root/'index.sqlite3'
            build(database, [p], experimental=True)
            result = search(database,'scenario prices probability','alice',mode='lexical',limit=3,
                            typed_delivery=True,evidence_type='visual')
            self.assertIn('report:assumption',result['typed_delivery']['selected_ids'])
            self.assertIn('report:probability',result['typed_delivery']['selected_ids'])
            self.assertEqual(sum(item['requires_vision'] for item in result['evidence']),1)

    def test_scoped_sides_and_prior_figure_coverage_do_not_add_slots(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            asset = put_object(root/'report', b'exhibit bytes', '.png')
            a = package(root, 'report', [
                {'block_id':'figure','kind':'chart','asset':asset,'text':'profit share', 'member_ids':['label']},
                {'block_id':'label','extraction':'ocr_candidate','text':'profit share legend'},
            ])
            b = package(root, 'other', [{'block_id':'method','text':'profit and share use audited method'}])
            denied = package(root, 'secret', [{'block_id':'method','text':'profit and share proprietary method'}], principal='bob')
            database = root/'index.sqlite3'
            build(database, [a,b,denied], experimental=True)
            plan = {'task_type':'comparison','subquestions':[
                {'id':'q1','query':'profit share','required':['graph'],'quota':1,'evidence_type':'visual',
                 'filters':{'document_ids':['report']}},
                {'id':'q2','query':'profit share','required':['method'],'quota':1,'evidence_type':'text',
                 'filters':{'document_ids':['report','other','secret']}}]}
            result=execute_plan(database,plan,'alice',{'document_ids':['report','other','secret']},mode='lexical',
                                evidence_completion=True,typed_delivery=True)
            self.assertEqual({e['document_id'] for e in result['evidence']},{'report','other'})
            self.assertEqual(len(result['evidence']),2)
            self.assertEqual(result['subquestions'][1]['delivery']['missing_documents'],['secret'])
            chart = result['subquestions'][0]['result']['typed_delivery']
            member = next(c for c in chart['candidates'] if c['evidence_id']=='report:label')
            self.assertEqual(member['disposition'],'covered_by_selected')
            self.assertNotIn('secret:', str(result['evidence']))


if __name__ == '__main__':
    unittest.main()
