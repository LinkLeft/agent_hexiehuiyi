"""First-page sidebar exclusion and the dialogue-GPT report summary block (synthetic fixtures)."""
import tempfile
import unittest
from pathlib import Path

import fitz
from PIL import Image

from research_agent.knowledge.evidence_binding import resolve_quote
from research_agent.knowledge.layout import MS_SIDEBAR_RULE, extract
from research_agent.knowledge.store import (SUMMARY_ID, read, read_blocks, read_figure, read_page_context,
                                            read_summary, sha, write)
from research_agent.knowledge.summary import import_summary, pending_summaries
from research_agent.knowledge.workflow import initialize, package_hash, run_batch

LEFT = "Lower regulatory risk implies a positive scenario for transceiver companies."
SIDEBAR = [((525, 32), "Update", 12), ((384.5, 66), "Morgan Stanley Asia Limited+", 5.2),
           ((384.5, 77), "Andy Meng, CFA", 8.5), ((384.5, 88), "Equity Analyst", 5.2),
           ((384.5, 97), "Andy.Meng@morganstanley.com", 5.2), ((520, 97), "+852 2239-7689", 5.2),
           ((434.5, 140), "Morgan Stanley appreciates your support", 7),
           ((384.5, 200), "Stock Rating Overweight", 7), ((384.5, 214), "Price target Rmb165.00", 7)]


def ms_pdf(path, morgan=True):
    pdf = fitz.open()
    for number in (1, 2):
        page = pdf.new_page(width=612, height=792)
        page.insert_text((50, 120), LEFT, fontsize=9)
        page.insert_text((50, 140), "Revenue grew 14% year on year in 3Q.", fontsize=9)
        # The template rule is a thin filled rectangle (zero-area strokes are not graphics primitives).
        page.draw_rect(fitz.Rect(374, 50, 374.5, 750), color=None, fill=(0.6, 0.6, 0.6))
        if number == 1:
            for (x, y), text, size in SIDEBAR:
                page.insert_text((x, y), text if morgan else text.replace("morganstanley", "example"), fontsize=size)
            page.draw_rect(fitz.Rect(384, 120, 420, 150), color=(0, 0, 0), width=1)
        else:
            page.insert_text((384.5, 300), "Exhibit 3: chart label on page two", fontsize=7)
    pdf.save(path)
    pdf.close()


def texts(page):
    return "\n".join(b.get("text", "") for b in page["blocks"])


class SidebarRuleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.pdf = self.root/"ms.pdf"
        ms_pdf(self.pdf)
        self.hash = sha(self.pdf.read_bytes())

    def tearDown(self):
        self.temp.cleanup()

    def page(self, number, rules, docling=None, pdf=None, work="work"):
        pdf = pdf or self.pdf
        return extract(str(pdf), self.root/work, number, sha(pdf.read_bytes()), docling, rules)

    def test_sidebar_dropped_except_analyst_name_email_phone(self):
        page = self.page(1, (MS_SIDEBAR_RULE,))
        body = texts(page)
        for gone in ("Price target", "Stock Rating", "Equity Analyst", "Morgan Stanley Asia", "appreciates", "Update"):
            self.assertNotIn(gone, body)
        contacts = [b for b in page["blocks"] if b["role"] == "analyst_contacts"]
        self.assertEqual(len(contacts), 1)
        for kept in ("Andy Meng, CFA", "Andy.Meng@morganstanley.com", "+852 2239-7689"):
            self.assertIn(kept, contacts[0]["text"])
        self.assertIn(LEFT, body.replace("\n", " "))
        self.assertEqual(page["coverage_issues"], [])
        exclusion = page["layout_exclusions"][0]
        self.assertTrue(exclusion["rule"].startswith(MS_SIDEBAR_RULE))
        self.assertGreaterEqual(exclusion["dropped_atoms"], 5)
        self.assertGreaterEqual(exclusion["dropped_primitives"], 2)  # rule line and ballot box
        self.assertIn("Price target", texts(self.page(1, (), work="plain")))

    def test_other_pages_and_layouts_are_untouched(self):
        self.assertEqual(texts(self.page(2, (MS_SIDEBAR_RULE,))), texts(self.page(2, (), work="plain")))
        other = self.root/"other.pdf"
        ms_pdf(other, morgan=False)
        page = self.page(1, (MS_SIDEBAR_RULE,), pdf=other, work="other")
        self.assertIn("Price target", texts(page))
        self.assertNotIn("layout_exclusions", page)

    def test_docling_regions_keep_left_block_ids_stable(self):
        def region(l, t, r, b, label="text"):
            return {"label": label, "text": "", "prov": [{"page_no": 1, "bbox": {"l": l, "t": t, "r": r, "b": b, "coord_origin": "TOPLEFT"}}]}
        docling = {"texts": [region(380, 55, 560, 100), region(45, 100, 360, 150), region(380, 190, 560, 220)]}
        with_rule = self.page(1, (MS_SIDEBAR_RULE,), docling=docling, work="d1")
        without = self.page(1, (), docling=docling, work="d2")
        left = lambda page: {b["block_id"]: b["text"] for b in page["blocks"] if b["bbox"][2] < 370}
        self.assertEqual(left(with_rule), left(without))
        self.assertEqual(with_rule["coverage_issues"], [])
        self.assertNotIn("Price target", texts(with_rule))
        self.assertEqual([b["role"] for b in with_rule["blocks"] if "Andy.Meng" in b["text"]], ["analyst_contacts"])


class SummaryWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        source = self.root/"ms.pdf"
        ms_pdf(source)
        manifest = self.root/"input.json"
        write(manifest, {"date": "2026-12-05", "downloads": [{"path": str(source), "name": "Report"}]})
        self.output = initialize(self.root, manifest, self.root/"output", "2026-12-05", "native",
                                 summary=True, layout_rules=(MS_SIDEBAR_RULE,))
        run_batch(self.output)
        self.doc = next((self.output/"documents").iterdir())
        self.package = self.doc/"candidate"

    def tearDown(self):
        self.temp.cleanup()

    def respond(self, result, name="response.json", context="dialogue-summary"):
        task = read(self.doc/"summary-task.json")
        path = self.root/name
        write(path, {"task_id": task["task_id"], "task_sha256": sha(task), "actor": "GPT_dialogue",
                     "context_id": context, "result": result})
        return path

    def block_with(self, text):
        return next(b["block_id"] for b in read_blocks(self.package) if text in b.get("text", ""))

    def valid_result(self):
        left = self.block_with("Revenue grew 14%")
        return {"core_views": [{"text": "监管风险下降，对中国光模块公司偏正面。", "source_block_ids": [self.block_with("regulatory")]}],
                "argument_logic": [{"text": "禁令风险下降，供应链替代难度大。", "source_block_ids": [left]}],
                "key_evidence": [{"text": "3Q 营收同比增长 14%", "type": "data", "quote": "Revenue grew 14% year on year",
                                  "source_block_ids": [left]}]}

    def test_build_waits_for_summary_and_validates_import(self):
        self.assertEqual(read(self.doc/"status.json")["status"], "waiting_for_summary")
        pending = pending_summaries(self.output)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["response_template"]["task_sha256"], sha(read(self.doc/"summary-task.json")))
        task_blocks = {b["block_id"] for b in read(self.doc/"summary-task.json")["blocks"]}
        self.assertFalse(any("Price target" in b["text"] for b in read(self.doc/"summary-task.json")["blocks"]))
        bad = self.valid_result()
        bad["core_views"][0]["source_block_ids"] = ["p0001-invented"]
        with self.assertRaises(ValueError):
            import_summary(self.doc, self.respond(bad, "bad1.json"))
        bad = self.valid_result()
        del bad["key_evidence"][0]["quote"]
        with self.assertRaises(ValueError):
            import_summary(self.doc, self.respond(bad, "bad2.json"))
        bad = self.valid_result()
        bad["key_evidence"][0]["quote"] = "Revenue grew 41%"
        with self.assertRaises(ValueError):
            import_summary(self.doc, self.respond(bad, "bad3.json"))
        self.assertFalse((self.doc/"summary-response.json").exists())
        self.assertTrue(task_blocks)

    def test_summary_is_first_readable_block_but_never_evidence(self):
        before_blocks = read_blocks(self.package)
        import_summary(self.doc, self.respond(self.valid_result()))
        run_batch(self.output)
        self.assertEqual(read(self.doc/"status.json")["status"], "needs_review")
        manifest = read(self.package/"manifest.json")
        self.assertEqual(manifest["summary"]["block_id"], SUMMARY_ID)
        self.assertEqual(read(self.doc/"review-task.json")["package_hash"], package_hash(self.package))
        summary = read_summary(self.package)
        for heading in ("【核心观点】", "【核心论证思路】", "【关键论据】"):
            self.assertIn(heading, summary["text"])
        self.assertFalse(summary["citable"])
        self.assertNotIn("page", summary)
        # Ordinary scans (indexing, audits) are unchanged; the summary cannot be bound as a citation.
        self.assertEqual([b["block_id"] for b in read_blocks(self.package)], [b["block_id"] for b in before_blocks])
        self.assertEqual(resolve_quote(self.package, "监管风险下降")["matches"], [])
        run_batch(self.output)
        self.assertEqual(read(self.package/"manifest.json")["summary"], manifest["summary"])

    def test_page_renders_mask_dropped_sidebar_but_keep_contacts(self):
        layout = read(next((self.doc/"layout").glob("0001.json")))
        contact = next(b for b in layout["blocks"] if b["role"] == "analyst_contacts")["bbox"]
        for render in (lambda: read_page_context(self.package, 1, dpi=180),
                       lambda: read_figure(self.package, "@page:000001", exact_region=True)):
            result = render()
            image = Image.open(result["path"]).convert("L")
            scale = image.width/612
            crop = lambda r: image.crop(tuple(round(v*scale) for v in r))
            self.assertLess(min(crop(contact).getdata()), 128)        # analyst text still visible
            self.assertGreaterEqual(min(crop((384, 195, 560, 220)).getdata()), 250)  # rating/target blank
            self.assertGreaterEqual(min(crop((384, 118, 422, 152)).getdata()), 250)  # ballot box blank
            self.assertLess(min(crop((45, 110, 360, 145)).getdata()), 128)            # left column untouched


if __name__ == "__main__":
    unittest.main()
