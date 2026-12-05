import base64
import hashlib
import io
import json
import logging
import os
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from uuid import uuid4

import httpx
from pypdf import PdfReader
from .mcp_source import SourceError, json_payload, redact

MAX_BYTES = 128 * 1024 * 1024


def save_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".part")
    try:
        temporary.write_text(json.dumps(redact(value), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def inspect_pdf(data: bytes, expected_size=None):
    if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-2048:]:
        raise SourceError("下载内容不是完整的 PDF：文件头或结束标记缺失")
    if expected_size is not None and int(expected_size) > 0 and len(data) != int(expected_size):
        raise SourceError(f"下载大小不一致：预期 {expected_size}，实际 {len(data)}")
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        reader = PdfReader(io.BytesIO(data), strict=True)
        if reader.is_encrypted and reader.decrypt("") == 0:
            raise SourceError("PDF 需要密码，暂不能验证完整页结构")
        pages = len(reader.pages)
        if not pages:
            raise SourceError("PDF 没有可读取的页面")
        # Force page content streams to be read, not only the catalog.
        for page in reader.pages:
            content = page.get_contents()
            if content is not None:
                content.get_data()
    except SourceError:
        raise
    except Exception:
        raise SourceError("PDF 解析或页面内容流校验失败") from None
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "pages": pages, "parse_ok": True, "size_matches_source":
            expected_size is not None and int(expected_size) > 0}


def allowed_rest_url(value: str, endpoint: str):
    url = urljoin(endpoint, value)
    target, origin = urlsplit(url), urlsplit(endpoint)
    if (target.scheme != "https" or target.hostname != origin.hostname or
            target.port != origin.port or target.username or target.password):
        raise SourceError("下载地址不是 MCP 服务同源 HTTPS 地址，未自动请求")
    return url


async def download_pdf(source, attachment, root: Path):
    result = await source.file(attachment["file_id"])
    metadata = json_payload(result)
    declared_size = metadata.get("size") or attachment.get("size")
    if declared_size and int(declared_size) > MAX_BYTES:
        raise SourceError("单文件超过本地 128 MiB 处理上限")
    data = None
    method = "mcp_inline"
    for block in result.content:
        if block.type == "resource" and getattr(block.resource, "blob", None):
            blob = block.resource.blob
            if len(blob) > (MAX_BYTES * 4 // 3 + 8):
                raise SourceError("附件超过本地大小上限")
            try:
                data = base64.b64decode(blob, validate=True)
            except ValueError:
                raise SourceError("附件 Base64 无效") from None
            break
    if data is None:
        # Only follow a URL explicitly returned by source_file; never synthesize an endpoint.
        link = next((metadata[k] for k in ("download_url", "rest_url", "url")
                     if isinstance(metadata.get(k), str)), None)
        if not link:
            raise SourceError("MCP 未内嵌文件，也未返回可识别的下载地址：" + str(redact(metadata.get("msg", ""))))
        url = allowed_rest_url(link, source.endpoint)
        method = "mcp_rest"
        async with httpx.AsyncClient(timeout=120, follow_redirects=False) as client:
            async with client.stream("GET", url) as response:
                if response.status_code != 200:
                    raise SourceError(f"MCP 提供的下载地址返回 HTTP {response.status_code}")
                chunks, size = [], 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise SourceError("下载内容超过本地大小上限")
                    chunks.append(chunk)
                data = b"".join(chunks)
    validation = inspect_pdf(data, declared_size)
    if attachment.get("size"):
        if len(data) != int(attachment["size"]):
            raise SourceError("下载大小与读取节点的附件清单不符")
    relative = Path("data") / "files" / (validation["sha256"] + ".pdf")
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == validation["sha256"]
    if not cached:
        temporary = path.with_name(path.name + "." + uuid4().hex + ".part")
        try:
            temporary.write_bytes(data)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return {**attachment, **validation, "path": relative.as_posix(),
            "transport": method, "reused_local_file": cached}
