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
