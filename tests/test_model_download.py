import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests
from research_agent.knowledge.models import range_download


class SegmentDownloadTests(unittest.TestCase):
    def test_resume_only_missing_and_corrupt_segments(self):
        payload = b"a"*(1024*1024)+b"b"*100
        starts = []
        fail_second = True
        class Response:
            status_code = 206
            def __init__(self, start, end):
                self.start, self.end = start, end
                self.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def iter_content(self, size):
                for i in range(self.start, self.end+1, size):
                    yield payload[i:min(i+size, self.end+1)]
        class Session:
            def get(self, url, headers, **kwargs):
                start, end = map(int, headers["Range"].split("=")[1].split("-"))
                starts.append(start)
                if fail_second and start:
                    raise requests.ConnectionError("simulated reset")
                return Response(start, end)
        with tempfile.TemporaryDirectory() as temp, patch("requests.Session", Session), patch("time.sleep"):
            output = Path(temp)/"model.part"
            with self.assertRaises(requests.ConnectionError):
                range_download("test://model", output, len(payload))
            self.assertTrue(output.with_name("model.part.segments").joinpath("000000000000.chunk").exists())
            fail_second = False
            starts.clear()
            range_download("test://model", output, len(payload))
            self.assertEqual(starts, [1024*1024])
            self.assertEqual(output.read_bytes(), payload)
            output.with_name("model.part.segments").joinpath("000000000000.chunk").write_bytes(b"x")
            starts.clear()
            range_download("test://model", output, len(payload))
            self.assertEqual(starts, [0])
            self.assertEqual(output.read_bytes(), payload)
            import hashlib
            starts.clear()
            range_download("test://model", output, len(payload), hashlib.sha256(payload).hexdigest())
            self.assertEqual(starts, [])
            self.assertEqual(output.read_bytes(), payload)
            with self.assertRaises(ValueError):
                range_download("test://different-source", output, len(payload))


if __name__ == "__main__": unittest.main()


class ProjectModelLayoutTests(unittest.TestCase):
    def test_fetch_models_writes_where_pipeline_reads(self):
        from research_agent.knowledge import models, layout
        from research_agent.knowledge.retrieval import EMBEDDER, RERANKER
        calls = []
        with tempfile.TemporaryDirectory() as cache, \
                patch.object(models, "fetch", side_effect=lambda repo, dest, rev="main", prefixes=(): calls.append((repo, Path(dest), rev, prefixes)) or str(dest)):
            models.fetch_project_models(with_retrieval=True, model_cache=cache)
            docling = Path(layout.__file__).resolve().parents[2]/"data/models/docling"
            self.assertEqual([(c[0], c[1]) for c in calls[:2]],
                             [("ds4sd/docling-layout-heron", docling/"ds4sd--docling-layout-heron"),
                              ("ds4sd/docling-models", docling/"ds4sd--docling-models")])
            self.assertEqual([(c[0], c[1]) for c in calls[2:]],
                             [(EMBEDDER, Path(cache)/EMBEDDER.split("/")[-1]), (RERANKER, Path(cache)/RERANKER.split("/")[-1])])
            self.assertTrue(all(len(c[2]) == 40 for c in calls))  # pinned commit revisions
            self.assertEqual(calls[1][3], ("model_artifacts/tableformer/accurate",))

    def test_docling_only_by_default(self):
        from research_agent.knowledge import models
        with patch.object(models, "fetch", side_effect=lambda *a, **k: "x") as fetch:
            models.fetch_project_models()
        self.assertEqual(fetch.call_count, 2)
