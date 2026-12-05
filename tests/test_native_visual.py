import tempfile
import unittest
from pathlib import Path

import fitz
from PIL import Image

from research_agent.knowledge.layout import reconcile_docling, extract
from research_agent.knowledge.store import read, write, sha, put_blocks, put_object, read_figure
from research_agent.knowledge.visual_layer import build
from research_agent.conversion.extract import coverage


class NativeVisualTests(unittest.TestCase):
    def test_caption_overlap_and_title_inside_explanatory_paragraph(self):
        from research_agent.knowledge.layout import group_page
        page = {"page": 1, "width": 400, "height": 400,
                "atoms": [{"id": "cap", "text": "Exhibit 3:", "bbox": [20,95,80,105]}], "blocks": [
            {"block_id": "chart", "kind": "chart", "bbox": [20,100,200,200], "related_ids": []},
            {"block_id": "overlap", "kind": "image", "bbox": [0,0,400,110], "related_ids": []},
            {"block_id": "title", "kind": "text", "bbox": [20,95,200,105], "text": "Exhibit 2: Complete title"},
            {"block_id": "explanation", "kind": "text", "bbox": [20,40,200,150],
             "atom_ids": ["cap"], "text": "The following plot explains the change. Exhibit 3: Forward P/E"}]}
        result = group_page(page)["blocks"][0]
        self.assertIn("title", result["member_ids"])
        self.assertIn("explanation", result["context_ids"])
        self.assertNotIn("explanation", result["member_ids"])
        self.assertEqual(result['partial_member_regions'][0]['block_id'], 'explanation')
        # Native caption atoms locate the embedded title; the mixed parser
        # paragraph no longer stretches the crop across unrelated prose.
        self.assertGreater(result["bbox"][1], 90)
        page["atoms"][0]["bbox"] = [20,250,80,260]
        result = group_page(page)["blocks"][0]
        self.assertNotIn("explanation", result["member_ids"])

    def test_long_path_asset_roundtrip_still_rejects_traversal(self):
        from research_agent.knowledge.store import safe_path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/("long-path-"*6)/("long-path-"*6)/("long-path-"*6)
            asset = put_object(root, b"chart bytes", ".webp")
            self.assertEqual(safe_path(root, asset["path"]).read_bytes(), b"chart bytes")
            with self.assertRaises(ValueError):
                safe_path(root, "../outside.bin")

    def test_overlapping_model_boxes_do_not_split_a_native_paragraph(self):
        page = {"page": 1, "width": 400, "height": 400, "decorations": [], "primitives": [], "blocks": [],
                "atoms": [{"id": "a", "text": "Intro", "bbox": [20, 20, 80, 30]},
                          {"id": "b", "text": "Revenue was", "bbox": [40, 120, 190, 130]},
                          {"id": "c", "text": "USD -12.5 million.", "bbox": [40, 140, 201, 150]}]}
        result = reconcile_docling(page, [
            {"kind": "texts", "bbox": [20, 15, 220, 175], "text": "Intro (badly merged watermark)", "label": "text"},
            {"kind": "texts", "bbox": [39, 119, 200, 151], "text": "Revenue was USD -12.5 million.", "label": "text"},
            {"kind": "texts", "bbox": [20, 19, 80, 31], "text": "ntro", "label": "text"}])
        owners = [b for b in result["blocks"] if "b" in b["atom_ids"]]
        self.assertEqual(owners[0]["atom_ids"], ["b", "c"])
        self.assertNotIn("Intro (badly merged watermark)", [b["text"] for b in result["blocks"]])
        self.assertFalse(coverage(result))

    def test_overlay_graphics_do_not_get_owned_twice(self):
        page = {"page": 1, "width": 100, "height": 100,
                "atoms": [{"id": "a", "text": "Revenue -12.5%", "bbox": [10, 50, 90, 60]}],
                "primitives": [{"id": "v", "bbox": [0, 0, 5, 40]}], "decorations": [],
                "blocks": [{"block_id": "overlay", "source_overlay": True, "kind": "image", "text": "",
                            "bbox": [0, 0, 5, 40], "atom_ids": [], "primitive_ids": ["v"]}]}
        result = reconcile_docling(page, [{"kind": "texts", "bbox": [10, 50, 90, 60], "text": "Revenue 12.5%", "label": "text"}])
        self.assertFalse(coverage(result))
        text = [b for b in result["blocks"] if b["kind"] == "text"]
        self.assertEqual(len(text), 1)
        self.assertEqual(text[0]["text"].strip(), "Revenue -12.5%")

    def test_native_layer_preserves_figure_and_reader_uses_region_and_page(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root/"input.pdf"
            with fitz.open() as pdf:
                for n in range(2):
                    page = pdf.new_page(width=300, height=300)
                    page.insert_text((10, 20), f"Body paragraph {n}")
                    page.draw_rect(fitz.Rect(50, 80, 250, 230), color=(1, 0, 0), width=2)
                    page.insert_text((60, 100), f"Chart {n}: -12.5% USD")
                pdf.save(source)
            for n in (1, 2):
                page = extract(source, root/"work", n, sha(source.read_bytes()))
                # Deterministic fixture: complete figure bounds include chart labels.
                chart = next(b for b in page["blocks"] if b["kind"] != "text")
                chart["regions"] = [{"page": n, "bbox": [45, 75, 255, 235]}]
                write(root/"layout"/f"{n:04d}.json", page)
            result = build(source, root/"layout", root/"native")
            self.assertIsNotNone(result["selected"])
            self.assertGreater(result["removed_body_atom_count"], 0)
            asset = put_object(root/"package", Path(result["selected"]["path"]).read_bytes(), ".pdf")
            block = {"block_id": "chart2", "regions": [{"page": 2, "bbox": [45, 75, 255, 235]}],
                     "asset": {**asset, "format": "native_pdf_regions", "regions": [{"page": 2, "bbox": [45, 75, 255, 235]}]}}
            obj = put_blocks(root/"package", [block])
            write(root/"package/manifest.json", {"acl": ["local-owner"], "pages": [{"object": obj, "block_ids": ["chart2"]}]})
            response = read_figure(root/"package", "chart2")
            actual = Image.open(response["path"]).convert("RGB")
            with fitz.open(source) as pdf:
                expected = pdf[1].get_pixmap(matrix=fitz.Matrix(2.5, 2.5), clip=fitz.Rect(45, 75, 255, 235), alpha=False)
            self.assertEqual(actual.size, (expected.width, expected.height))
            self.assertEqual(actual.tobytes(), expected.samples)
            import zstandard as zstd
            raw = Path(result["selected"]["path"]).read_bytes()
            compressed = zstd.ZstdCompressor(write_checksum=True).compress(raw)
            wrapped = put_object(root/"package", compressed, ".pdf.zst")
            block["asset"] = {**block["asset"], **wrapped, "encoding": "zstandard",
                              "uncompressed_bytes": len(raw), "uncompressed_sha256": sha(raw)}
            obj = put_blocks(root/"package", [block])
            write(root/"package/manifest.json", {"acl": ["local-owner"], "pages": [{"object": obj, "block_ids": ["chart2"]}]})
            decoded = read_figure(root/"package", "chart2")
            self.assertEqual(Image.open(decoded["path"]).convert("RGB").tobytes(), expected.samples)

    def test_unverified_ocr_is_not_exposed_as_verified_text(self):
        from research_agent.knowledge.store import read_blocks
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            blocks = [{"block_id": "ocr", "page": 1, "bbox": [20, 20, 50, 40], "text": "Profit 12.5%",
                       "extraction": "ocr_candidate"},
                      {"block_id": "figure", "regions": [{"page": 1, "bbox": [0, 0, 100, 100]}], "asset": {"path": "fixture"}}]
            obj = put_blocks(root, blocks)
            write(root/"manifest.json", {"acl": ["local-owner"], "pages": [{"object": obj, "block_ids": ["ocr", "figure"]}]})
            block = read_blocks(root, ["ocr"])[0]
            self.assertEqual(block["text"], "")
            self.assertEqual(block["ocr_candidate_text"], "Profit 12.5%")
            self.assertFalse(block["ocr_verified"])
            self.assertEqual(block["visual_evidence_ids"], ["figure"])


if __name__ == "__main__":
    unittest.main()
