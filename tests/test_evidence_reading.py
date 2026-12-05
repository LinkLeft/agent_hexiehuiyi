import copy
import tempfile
import unittest
from pathlib import Path

from research_agent.knowledge.store import write, put_blocks, read_blocks, read_evidence, evidence_closure, cross_page_owners
from research_agent.knowledge.workflow import package_hash
from research_agent.knowledge.retrieval import create_index, search_evidence


class EvidenceReadingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.package = self.root / "package"
        self.blocks = [
            {"block_id": "table", "kind": "table", "page": 1, "text": "2025 2026e",
             "asset": {"path": "not-rendered-in-this-test.png"},
             "member_ids": ["table", "header", "value"], "related_ids": []},
            {"block_id": "header", "kind": "text", "page": 1, "text": "EPS ($)**"},
            {"block_id": "value", "kind": "text", "page": 1, "text": "(1.32)"},
            {"block_id": "other", "kind": "text", "page": 1, "text": "Unrelated paragraph"},
        ]
        self.save(self.blocks)

    def tearDown(self):
        self.temp.cleanup()

    def save(self, blocks):
        obj = put_blocks(self.package, blocks)
        write(self.package / "manifest.json", {
            "document_id": "test", "acl": ["alice"], "lifecycle": {"effective_date": "2026-11-24"},
            "pages": [{"page": 1, "object": obj, "block_ids": [b["block_id"] for b in blocks]}]})

    def test_fragment_read_requires_table_and_preserves_package(self):
        before = package_hash(self.package)
        result = read_evidence(self.package, ["value"], "alice")
        value = result["requested"][0]
        self.assertEqual(value["text"], "(1.32)")
        self.assertTrue(value["requires_vision"])
        self.assertFalse(value["table_structure_verified"])
        self.assertEqual(result["visual_resources"], ["table"])
        self.assertEqual({b["block_id"] for b in result["related"]}, {"table", "header"})
        self.assertEqual(package_hash(self.package), before)
        with self.assertRaises(PermissionError):
            read_evidence(self.package, ["value"], "bob")

    def test_verified_flag_without_structured_data_is_not_enough(self):
        blocks = copy.deepcopy(self.blocks)
        blocks[0]["structured_verified"] = True
        self.save(blocks)
        self.assertTrue(read_blocks(self.package, ["value"], "alice")[0]["requires_vision"])
        blocks[0]["table"] = {"rows": [["EPS", "2026e"], ["EPS ($)**", "(1.32)"]]}
        self.save(blocks)
        value = read_blocks(self.package, ["value"], "alice")[0]
        self.assertNotIn("requires_vision", value)
        self.assertEqual(value["visual_evidence_ids"], ["table"])

    def test_search_hit_expands_table_members_without_unrelated_text(self):
        db = self.root / "index.db"
        create_index(db, [self.package], allow_candidates=True)
        result = search_evidence(db, "1.32", "alice")
        hit = next(r for r in result["evidence"] if r["block_id"] == "value")
        self.assertTrue(hit["block"]["requires_vision"])
        self.assertEqual({b["block_id"] for b in hit["related"]}, {"table", "header"})

    def test_nested_financial_summary_includes_shared_note_once(self):
        blocks = copy.deepcopy(self.blocks)
        blocks.extend([
            {"block_id":"summary","kind":"image","page":1,"text":"",
             "asset":{"path":"summary.png"},"member_ids":["summary","table","note"]},
            {"block_id":"note","kind":"text","page":1,"text":"e = estimates, USD"}])
        self.save(blocks)
        result = read_evidence(self.package,["value"],"alice")
        self.assertEqual(result["primary_visual_resources"],["summary"])
        self.assertEqual({b["block_id"] for b in result["related"]},{"table","header","summary","note"})
        self.assertEqual(len(result["related"]),4)
        self.assertEqual(result["unresolved_ids"],[])

    def test_cycles_and_missing_members_do_not_silently_truncate(self):
        a={"block_id":"a","asset":{},"visual_evidence_ids":["b"]}
        b={"block_id":"b","visual_evidence_ids":["a","missing"]}
        items={"a":a,"b":b}
        resolve=lambda ids:[items.get(k,{"block_id":k,"status":"not_found"}) for k in ids]
        result=evidence_closure([a],resolve)
        self.assertEqual(result['unresolved_ids'],['missing'])
        self.assertEqual(len(result['related']),2)
        with self.assertRaises(ValueError):evidence_closure([a],resolve,limit=1)
        with self.assertRaises(ValueError):evidence_closure([a,b],resolve,limit=1)

    def test_shared_note_does_not_pull_an_unrequested_sibling_table(self):
        blocks = copy.deepcopy(self.blocks)
        blocks[0]['member_ids'].append('note')
        blocks.extend([
            {'block_id':'sibling','kind':'table','page':1,'text':'Other data',
             'asset':{'path':'sibling.png'},'member_ids':['sibling','note']},
            {'block_id':'note','kind':'text','page':1,'text':'Shared units'}])
        self.save(blocks)
        result=read_evidence(self.package,['value'],'alice')
        self.assertNotIn('sibling',{b['block_id'] for b in result['related']})
        self.assertEqual(result['primary_visual_resources'],['table'])
        note=read_evidence(self.package,['note'],'alice')
        self.assertEqual(note['primary_visual_resources'],['sibling','table'])

    def test_continuation_fragment_loads_previous_header_and_final_source(self):
        blocks = copy.deepcopy(self.blocks)
        blocks[2]['page'] = 2
        blocks[0]['member_ids'].append('source')
        blocks.append({'block_id':'source','kind':'text','page':2,'text':'Source: audited financials'})
        pages = []
        for number in (1, 2):
            values = [b for b in blocks if b['page'] == number]
            pages.append({'page':number,'object':put_blocks(self.package,values),'block_ids':[b['block_id'] for b in values]})
        write(self.package/'manifest.json',{'document_id':'test','acl':['alice'],'pages':pages,
              'cross_page_owners':cross_page_owners(blocks),'lifecycle':{'effective_date':'2026-11-24'}})
        result = read_evidence(self.package,['value'],'alice')
        self.assertEqual(result['primary_visual_resources'],['table'])
        self.assertEqual({b['block_id'] for b in result['related']},{'table','header','source'})
        self.assertTrue(result['requested'][0]['requires_vision'])
        self.assertEqual(result['unresolved_ids'],[])
        self.assertNotIn('other',{b['block_id'] for b in result['related']})
        whole = {b['block_id']:b for b in read_blocks(self.package,principal='alice')}
        self.assertEqual(whole['value']['visual_evidence_ids'],['table'])
        db = self.root/'cross-page.db'
        create_index(db,[self.package],allow_candidates=True)
        hits = search_evidence(db,'1.32','alice')['evidence']
        value = next(hit for hit in hits if hit['block_id']=='value')
        self.assertIn('header',{b['block_id'] for b in value['related']})


if __name__ == "__main__":
    unittest.main()
