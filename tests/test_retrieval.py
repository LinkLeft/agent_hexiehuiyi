import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pypdf import PdfWriter
from research_agent.file_store import allowed_rest_url, inspect_pdf
from research_agent import mcp_source
from research_agent.mcp_source import SourceError, redact
from research_agent.retrieval_graph import build_retrieval_graph


def sample_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class FakeSource:
    def __init__(self, has_file=True, wrong_group=False, corrupt=False):
        self.has_file, self.wrong_group, self.corrupt = has_file, wrong_group, corrupt
        self.calls = []
        self.data = sample_pdf()

    async def search(self, query, page, page_size=20):
        self.calls.append("search")
        return {"success": True, "total": 2, "data": [
            {"id": "111", "type": "zsxq", "source": "180K Research", "title": "测试资料", "date": "2026-11-15"},
            {"id": "222", "type": "zsxq", "source": "其他来源", "title": "不可读取"}]}

    async def read(self, item_id):
        self.calls.append("read")
        return {"success": True, "data": {"id": item_id, "type": "zsxq", "group": "180K Research",
            "group_id": "invalid" if self.wrong_group else "100000000001", "title": "测试资料",
            "summary": "摘要", "original_granted": True, "original": "真实正文测试",
            "files": [{"file_id": "333", "name": "测试.pdf", "size": len(self.data),
                       "ext": ".pdf", "downloadable": True}] if self.has_file else []}}

    async def file(self, file_id):
        self.calls.append("download")
        data = b"<html>login</html>" if self.corrupt else self.data
        return SimpleNamespace(isError=False, structuredContent={"success": True, "size": len(self.data)},
            content=[SimpleNamespace(type="resource", resource=SimpleNamespace(blob=base64.b64encode(data).decode()))])


class RetrievalTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Use fictitious group IDs; real IDs live only in untracked local configuration.
        patcher = mock.patch.dict(mcp_source.GROUPS, {"180K Research": "100000000001", "2030FY": "100000000002"})
        patcher.start()
        self.addCleanup(patcher.stop)

    async def run_graph(self, source, root, max_files=1):
        graph = build_retrieval_graph(source, root)
        return await graph.ainvoke({"query": "测试", "sources": ["180K Research"],
             "max_items": 2, "max_pages": 1, "max_files": max_files, "run_id": "test-run"})

    async def test_three_nodes_and_files_not_in_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root, source = Path(directory), FakeSource()
            state = await self.run_graph(source, root)
            self.assertEqual(source.calls, ["search", "read", "download"])
            self.assertEqual(state["status"], "completed")
            self.assertEqual(len(state["documents"]), 1)
            file = state["downloads"][0]
            self.assertEqual((root / file["path"]).read_bytes(), source.data)
            self.assertEqual(file["pages"], 1)
            self.assertNotIn("真实正文测试", json.dumps(state, ensure_ascii=False))
            self.assertNotIn(base64.b64encode(source.data).decode(), json.dumps(state))
            document = json.loads((root / state["documents"][0]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(document["original"], "真实正文测试")

    async def test_optional_download(self):
        for has_file, budget, status in [(False, 1, "no_pdf_attachments"), (True, 0, "disabled")]:
            with tempfile.TemporaryDirectory() as directory:
                source = FakeSource(has_file=has_file)
                state = await self.run_graph(source, Path(directory), budget)
                self.assertNotIn("download", source.calls)
                self.assertEqual(state["download_status"], status)

    async def test_unexpected_source_is_not_downloaded(self):
        with tempfile.TemporaryDirectory() as directory:
            source = FakeSource(wrong_group=True)
            state = await self.run_graph(source, Path(directory))
            self.assertEqual(state["status"], "failed")
            self.assertEqual(state["documents"], [])
            self.assertNotIn("download", source.calls)

    async def test_invalid_download_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            state = await self.run_graph(FakeSource(corrupt=True), Path(directory))
            self.assertEqual(state["status"], "partial")
            self.assertEqual(state["downloads"], [])
            self.assertEqual(list(Path(directory).rglob("*.pdf")), [])

    def test_size_and_destination_checks(self):
        with self.assertRaises(SourceError):
            inspect_pdf(sample_pdf(), 1)
        with self.assertRaises(SourceError):
            allowed_rest_url("https://other.example/secret", "https://example.com/mcp")
        self.assertEqual(allowed_rest_url("/file/123", "https://example.com/mcp"), "https://example.com/file/123")

    def test_credentials_are_redacted(self):
        result = redact({"url": "https://example.com/mcp?key=vis_src_example", "blob": "binary",
                         "message": "credential=vis_live_example"})
        self.assertNotIn("vis_src_", str(result))
        self.assertNotIn("vis_live_", str(result))
        self.assertNotIn("blob", result)

    async def test_unconfigured_group_is_rejected_before_any_call(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.dict(mcp_source.GROUPS, {"180K Research": None}):
            source = FakeSource()
            with self.assertRaises(SourceError):
                await self.run_graph(source, Path(directory))
            self.assertEqual(source.calls, [])

    def test_group_configuration_is_validated(self):
        with mock.patch.dict("os.environ", {"VISIONE_SOURCE_GROUPS": '{"2030FY": "123"}'}):
            self.assertEqual(mcp_source.load_groups(), {"180K Research": None, "2030FY": "123"})
        for bad in ('{"Other": "1"}', '{"2030FY": "abc"}', "not json"):
            with mock.patch.dict("os.environ", {"VISIONE_SOURCE_GROUPS": bad}), self.assertRaises(SourceError):
                mcp_source.load_groups()
