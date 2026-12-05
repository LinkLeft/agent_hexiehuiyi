"""Finish two verified attachments via the REST route advertised by source_file."""
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlsplit, urlunsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from research_agent.mcp_source import load_endpoint
from research_agent.file_store import inspect_pdf, save_json
from research_agent.live import safe_error
import httpx

FOLDER = ROOT / "outputs" / "recent-20261115-3c78936e"
FILES = [
    {"file_id": "214811244852881", "name": "大摩- 内存观点.pdf", "size": 2338467,
     "source": "2030FY", "type": "zsxq", "item_id": "55521412582811424", "source_date": "2026-11-10 09:04"},
    {"file_id": "214814411148811", "name": "Citrini 最新：AI、主题、CapEx.pdf", "size": 6866951,
     "source": "2030FY", "type": "zsxq", "item_id": "22258454452888841", "source_date": "2026-11-05 08:53"},
]


def main():
    endpoint = urlsplit(load_endpoint())
    key = parse_qs(endpoint.query).get("key", [None])[0]
    if not key:
        raise RuntimeError("本机配置中没有可复用的服务密钥")
    # The server's source_file response explicitly documents this route and Bearer auth.
    route = urlunsplit((endpoint.scheme, endpoint.netloc, "/api/v1/source/file", "", ""))
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    records = []
    with httpx.Client(timeout=httpx.Timeout(120, connect=30), follow_redirects=False) as client:
        for file in FILES:
            chunks, count, last_progress = [], 0, 0
            with client.stream("GET", route, params={"type": "zsxq", "file_id": file["file_id"]},
                               headers={"Authorization": "Bearer " + key}) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"文件下载 HTTP {response.status_code}")
                for chunk in response.iter_bytes():
                    count += len(chunk)
                    if count > file["size"]:
                        raise RuntimeError("响应大小超过附件清单")
                    chunks.append(chunk)
                    if count - last_progress >= 1024 * 1024:
                        print(json.dumps({"file_id": file["file_id"], "received_bytes": count}), flush=True)
                        last_progress = count
            data = b"".join(chunks)
            validation = inspect_pdf(data, file["size"])
            relative = Path("data/files") / (validation["sha256"] + ".pdf")
            destination = ROOT / relative
            temporary = destination.with_name(destination.name + "." + uuid4().hex + ".part")
            try:
                temporary.write_bytes(data)
                os.replace(temporary, destination)
            finally:
                temporary.unlink(missing_ok=True)
            records.append({**file, **validation, "path": relative.as_posix(), "transport": "source_rest_bearer"})
            save_json(FOLDER / "rest_supplement.json", records)
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(safe_error(exc), flush=True)
        raise SystemExit(1) from None
