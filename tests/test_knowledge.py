import copy
import tempfile
import unittest
from pathlib import Path

import fitz

from research_agent.knowledge.store import write, read, sha, put_blocks, read_blocks, read_figure
from research_agent.knowledge.lifecycle import classify, validate_retention
from research_agent.knowledge.workflow import initialize, run_batch, validate_review, package_hash, migrate
from research_agent.knowledge.layout import group_page
from research_agent.knowledge.evaluation import retrieval_metrics, freeze, character_error_rate, compare_facts
from research_agent.knowledge.retrieval import create_index, search_evidence


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_calendar_and_earnings_boundaries(self):
        m = {"published_at": "2026-08-24", "ingested_at": "2026-11-24"}
        self.assertEqual(classify(m, "2026-11-24")["tier"], "old")
        m["published_at"] = "2025-11-24"
        self.assertEqual(classify(m, "2026-11-24")["tier"], "very_old")
        m.update(published_at="2026-11-20", primary_company="X", latest_earnings={"date": "2026-11-21", "source": "IR"})
        self.assertEqual(classify(m, "2026-11-24")["tier"], "old")
        m["latest_earnings"]["date"] = "2026-11-20"
        self.assertEqual(classify(m, "2026-11-24")["tier"], "new")
        m["published_at"] = "2026-11-25"
        self.assertEqual(classify(m, "2026-11-24")["tier"], "needs_review")
        self.assertEqual(classify({"ingested_at": "2024-02-29"}, "2025-02-28")["tier"], "old")

    def test_storage_acl_corruption_and_omission(self):
        blocks = [{"block_id": "b", "text": "利润 -12.5% USD 100"}]
        obj = put_blocks(self.root, blocks)
        write(self.root/"manifest.json", {"acl": ["alice"], "pages": [{"object": obj, "block_ids": ["b"]}],
                                          "omissions": [{"block_id": "old", "reason": "expired detail"}]})
        self.assertEqual(read_blocks(self.root, ["b"], "alice"), blocks)
        self.assertEqual(read_blocks(self.root, ["old"], "alice")[0]["status"], "discarded_by_policy")
        with self.assertRaises(PermissionError): read_blocks(self.root)
        (self.root/obj["path"]).write_bytes(b"bad")
        with self.assertRaises(ValueError): read_blocks(self.root, principal="alice")

    def test_caption_grouping_above_and_below(self):
        figure = {"block_id": "f", "kind": "chart", "bbox": [20, 100, 200, 200], "related_ids": []}
        title = {"block_id": "t", "kind": "text", "bbox": [20, 70, 200, 90], "text": "Exhibit 1: Sales"}
        foot = {"block_id": "s", "kind": "text", "bbox": [20, 205, 200, 225], "text": "Source: Company"}
        unrelated = {"block_id": "u", "kind": "text", "bbox": [220, 205, 390, 225], "text": "Source: Other chart"}
        page = group_page({"page": 1, "width": 400, "height": 400, "blocks": [figure, title, foot, unrelated]})
        f = page["blocks"][0]
        self.assertEqual(set(f["member_ids"]), {"f", "t", "s"})
        self.assertLess(f["bbox"][1], 70)
        self.assertGreater(f["bbox"][3], 225)
        self.assertEqual(f["review_status"], "needs_review")

    def test_retention_cannot_drop_evidence_or_new_report(self):
        blocks = [{"block_id": "a", "related_ids": ["b"]}, {"block_id": "b"}]
        p = {"keep_ids": ["a"], "omissions": [{"block_id": "b", "reason": "minor", "category": "detail"}],
             "facts": [{"statement": "fact", "evidence_ids": ["a"], "core": True}], "reviewer": "person", "independent_review_pass": True}
        with self.assertRaises(ValueError): validate_retention(blocks, p, "very_old")
        with self.assertRaises(ValueError): validate_retention(blocks, p, "new")

    def test_migration_creates_reviewable_version_and_tombstone(self):
        document = self.root/"original"
        package = document/"candidate"
        blocks = [{"block_id": "a", "page": 1, "text": "Core fact", "related_ids": []},
                  {"block_id": "b", "page": 1, "text": "Expired detail", "related_ids": []}]
        obj = put_blocks(package, blocks)
        write(package/"manifest.json", {"document_id": "test", "source_hash": "test-source", "version": 1,
              "acl": ["local-owner"], "retention": "full", "figure_ids": [], "omissions": [],
              "pages": [{"page": 1, "object": obj, "block_ids": ["a", "b"]}]})
        before = package_hash(package)
        write(document/"accepted.json", {"package_hash": before})
        write(document/"job.json", {"ingested_at": "2025-01-01", "original_bytes": 10000})
        proposal = {"source_package_hash": before, "keep_ids": ["a"],
                    "omissions": [{"block_id": "b", "category": "noncore_detail", "reason": "approved fixture policy"}],
                    "facts": [{"statement": "Core fact", "evidence_ids": ["a"], "core": True}],
                    "reviewer": "test-fixture", "independent_review_pass": True}
        result = migrate(package, self.root/"v2", proposal, "2026-11-24")
        self.assertFalse(result["accepted"])
        self.assertEqual(read_blocks(result["candidate"], ["b"])[0]["status"], "discarded_by_policy")
        self.assertTrue((self.root/"v2/review-task.json").exists())
        self.assertEqual(package_hash(package), before)

        # A later complete-page fallback must not silently retain every omitted
        # paragraph while a semantic migration claims it has discarded them.
        manifest = read(package/"manifest.json")
        manifest["page_context"] = {"full_page_pixels_verified": True}
        write(package/"manifest.json", manifest)
        updated_hash = package_hash(package)
        write(document/"accepted.json", {"package_hash": updated_hash})
        proposal["source_package_hash"] = updated_hash
        with self.assertRaisesRegex(ValueError, "Full-page resources"):
            migrate(package, self.root/"v3", proposal, "2026-11-24")

    def test_retrieval_metrics_require_all_evidence(self):
        result = retrieval_metrics({"evidence": ["a", "b"]}, ["a", "c"])
        self.assertEqual(result["recall"], .5)
        self.assertFalse(result["complete"])

    def test_ocr_and_fact_checks_do_not_ignore_signs_or_periods(self):
        self.assertEqual(character_error_rate("-12.5 %", "-12.5%"), 0)
        self.assertGreater(character_error_rate("-12.5%", "12.5%"), 0)
        fact = {"id": "f", "entity": "X", "metric": "margin", "period": "2026Q1", "value_raw": "-12.5",
                "unit": "%", "basis": "adjusted", "conditions": "excludes discontinued operations"}
        bad = {**fact, "period": "2026Q2"}
        self.assertFalse(compare_facts([fact], [bad])["passed"])

    def test_local_index_acl_dates_stale_and_candidate_gate(self):
        packages = []
        for name, acl, day in (("one", ["alice"], "2026-11-20"), ("two", ["bob"], "2026-01-01")):
            folder = self.root/name
            block = {"block_id": "b", "text": "公司收入 Revenue USD 100", "related_ids": []}
            obj = put_blocks(folder, [block])
            write(folder/"manifest.json", {"document_id": name, "acl": acl, "lifecycle": {"effective_date": day},
                                          "pages": [{"object": obj, "block_ids": ["b"]}]})
            packages.append(folder)
        with self.assertRaises(ValueError): create_index(self.root/"reject.db", packages)
        create_index(self.root/"index.db", packages, allow_candidates=True)
        result = search_evidence(self.root/"index.db", "Revenue", "alice")
        self.assertEqual([r["document_id"] for r in result["evidence"]], ["one"])
        self.assertFalse(search_evidence(self.root/"index.db", "Revenue", "alice", date_to="2026-01-01")["evidence"])
        write(packages[0]/"change.json", {"changed": True})
        with self.assertRaises(ValueError): search_evidence(self.root/"index.db", "Revenue", "alice")

    def test_hybrid_adapter_model_revision_and_rerank_gate(self):
        class Model:
            signature = "test-model-v1"
            def chunks(self, text): return [text]
            def encode(self, texts, query=False): return [[1., 0.] for _ in texts]
            def rerank(self, query, texts): return [1. for _ in texts]
        folder = self.root/"package"
        obj = put_blocks(folder, [{"block_id": "b", "text": "Revenue USD 100", "related_ids": []}])
        write(folder/"manifest.json", {"document_id": "test", "acl": ["alice"], "lifecycle": {"effective_date": "2026-11-24"},
                                      "pages": [{"object": obj, "block_ids": ["b"]}]})
        model = Model()
        create_index(self.root/"hybrid.db", [folder], models=model, allow_candidates=True)
        self.assertEqual(search_evidence(self.root/"hybrid.db", "sales", "alice", models=model)["evidence"][0]["block_id"], "b")
        with self.assertRaises(ValueError): search_evidence(self.root/"hybrid.db", "sales", "alice", models=model, use_reranker=True)
        model.signature = "changed"
        with self.assertRaises(ValueError): search_evidence(self.root/"hybrid.db", "sales", "alice", models=model)

    def test_full_graph_backup_pause_resume_and_no_auto_accept(self):
        source = self.root/"test.pdf"
        pdf = fitz.open(); page = pdf.new_page()
        page.insert_text((50, 50), "Revenue USD 100; change -12.5%.")
        pdf.save(source); pdf.close()
        manifest = self.root/"input.json"
        write(manifest, {"date": "2026-11-24", "downloads": [{"path": str(source), "name": "Report"}]})
        output = initialize(self.root, manifest, self.root/"output", "2026-11-24")
        first = run_batch(output)
        self.assertTrue(first["complete_candidates"])
        self.assertFalse(first["quality_accepted"])
        self.assertEqual(first["actual_reclaimed_bytes"], 0)
        doc = next((output/"documents").iterdir())
        self.assertEqual(read(doc/"status.json")["status"], "needs_review")
        before = package_hash(doc/"candidate")
        run_batch(output)
        self.assertEqual(before, package_hash(doc/"candidate"))
        task = read(doc/"review-task.json")
        with self.assertRaises(ValueError): validate_review(doc, task)
        self.assertEqual(source.read_bytes(), next((output/"backups").glob("*.pdf")).read_bytes())
        from research_agent.knowledge.store import read_page_context
        from research_agent.knowledge.audit import document_audit
        self.assertTrue(read_page_context(doc/"candidate", 1)["full_page_pixels_verified"])
        audit = document_audit(doc)
        self.assertTrue(audit["mechanical_checks_passed"])
        self.assertEqual(audit["whole_pages_verified"], 1)


if __name__ == "__main__": unittest.main()
