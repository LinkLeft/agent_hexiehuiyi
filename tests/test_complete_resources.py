import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz

from research_agent.knowledge.complete_resources import choose_complete_resources
from research_agent.knowledge.store import asset_bytes, sha


class CompleteResourceTests(unittest.TestCase):
    def test_font_failure_keeps_source_and_shared_chart_resource(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.pdf"
            with fitz.open() as pdf:
                page = pdf.new_page()
                page.insert_text((50, 50), "Revenue -12.5% USD 100")
                page.draw_rect(fitz.Rect(50, 90, 120, 170), color=(1, 0, 0))
                pdf.save(source)
            source_hash = sha(source.read_bytes())
            block = {"block_id": "chart", "regions": [{"page": 1, "bbox": [40, 80, 130, 180]}],
                     "asset": {"path": "old.png", "bytes": 1}}
            with patch.object(fitz.Document, "subset_fonts", side_effect=RuntimeError("font fixture error")):
                result = choose_complete_resources(source, root/"work", root/"package", [block])
            self.assertEqual(result["native_selected"], 1)
            self.assertEqual(result["whole_pages_verified"], 1)
            self.assertEqual(result["page_context"]["asset"]["path"], block["asset"]["path"])
            self.assertEqual(asset_bytes(root/"package", block["asset"]), source.read_bytes())
            self.assertEqual(sha(source.read_bytes()), source_hash)
            self.assertTrue(result["rejected_candidates"])
            self.assertFalse(result["semantic_grouping_verified"])


if __name__ == "__main__":
    unittest.main()
