"""Visione MCP client. Credentials never enter graph state or persisted results."""
import asyncio
import json
import logging
import os
import re
import time
import tomllib
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

SOURCE_NAMES = ("180K Research", "2030FY")
TOOL_NAMES = {"source_search", "source_get", "source_file"}
GROUPS_FILE = Path(__file__).resolve().parent.parent / "source_groups.local.json"


def redact(value):
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()
                if k.lower() not in {"key", "token", "authorization", "blob", "base64"}}
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        value = re.sub(r"vis_(?:src|live)_[A-Za-z0-9_-]+", "[REDACTED]", value)
        value = re.sub(r"(https?://[^\s\"<>?]+)\?[^\s\"<>]+", r"\1?[REDACTED]", value)
    return value


class SourceError(RuntimeError):
    pass


def load_groups() -> dict:
    """Map each allowed source name to its group ID from local configuration.

    IDs are read from the VISIONE_SOURCE_GROUPS environment variable (JSON) or
    the untracked source_groups.local.json, so source code carries no group IDs.
    Unconfigured sources map to None and are rejected before any MCP call.
    """
    raw = os.getenv("VISIONE_SOURCE_GROUPS")
    if not raw:
        path = Path(os.getenv("VISIONE_SOURCE_GROUPS_FILE", str(GROUPS_FILE)))
        raw = path.read_text(encoding="utf-8") if path.is_file() else "{}"
    try:
        configured = json.loads(raw)
    except ValueError:
        raise SourceError("来源群组配置不是有效的 JSON") from None
    if (not isinstance(configured, dict) or set(configured) - set(SOURCE_NAMES)
            or any(not str(v).isdigit() for v in configured.values())):
        raise SourceError("来源群组配置只能包含 180K Research / 2030FY 及其数字群组 ID")
    return {name: str(configured[name]) if name in configured else None for name in SOURCE_NAMES}


GROUPS = load_groups()


def require_groups(sources):
    missing = [s for s in sources if not GROUPS.get(s)]
    if missing:
        raise SourceError("未配置来源群组 ID：" + "、".join(missing) +
                          "；请设置环境变量 VISIONE_SOURCE_GROUPS 或创建 source_groups.local.json")


def load_endpoint() -> str:
    endpoint = os.getenv("VISIONE_MCP_URL")
    if not endpoint:
        config_path = Path(os.getenv("CODEX_HOME", str(Path.home() / ".codex"))) / "config.toml"
        try:
            config = tomllib.loads(config_path.read_text(encoding="utf-8"))
            endpoint = config["mcp_servers"]["visione-source"]["url"]
        except (OSError, ValueError, KeyError):
            raise SourceError("找不到外部知识库连接；请配置 VISIONE_MCP_URL 或本机 Codex 的 visione-source。") from None
    parts = urlsplit(endpoint)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise SourceError("知识库 MCP 必须使用有效的 HTTPS 地址。")
    return endpoint


def json_payload(result):
    if result.isError:
        messages = [b.text for b in result.content if b.type == "text"]
        raise SourceError(str(redact("；".join(messages)))[:1200] or "MCP 工具返回错误")
    payload = result.structuredContent
    if not isinstance(payload, dict):
        payload = None
        for block in result.content:
            if block.type == "text":
                try:
                    candidate = json.loads(block.text)
                except ValueError:
                    continue
                if isinstance(candidate, dict):
                    payload = candidate
                    break
    if not isinstance(payload, dict):
        raise SourceError("工具没有返回可识别的 JSON 元数据")
    if payload.get("success") is False:
        raise SourceError(str(redact({k: payload[k] for k in ("msg", "message", "error", "your_access") if k in payload})))
    return payload


class VisioneSource:
    def __init__(self, session, endpoint, server_info):
        self.session = session
        self.endpoint = endpoint
        self.server_info = server_info
        self.last_call = 0.0
        self.calls = []

    async def call(self, name, arguments):
        if name not in TOOL_NAMES:
            raise SourceError("不允许调用此工具")
        # Stay below the documented source-account rate; sequential calls avoid bursts.
        await asyncio.sleep(max(0.0, 3.2 - (time.monotonic() - self.last_call)))
        self.last_call = time.monotonic()
        try:
            result = await self.session.call_tool(
                name, arguments,
                read_timeout_seconds=timedelta(seconds=600 if name == "source_file" else 150),
            )
            json_payload(result)
        except Exception as exc:
            self.calls.append({"tool": name, "arguments": arguments, "status": "error"})
            if isinstance(exc, SourceError):
                raise
            detail = str(redact(str(exc)))[:400]
            raise SourceError(f"{name} 调用失败（{type(exc).__name__}）：{detail}") from None
        self.calls.append({"tool": name, "arguments": arguments, "status": "ok"})
        return result

    async def search(self, query, page, page_size=20):
        return json_payload(await self.call("source_search", {
            "q": query, "type": "zsxq", "page": page, "page_size": page_size}))

    async def read(self, item_id):
        return json_payload(await self.call("source_get", {
            "type": "zsxq", "id": item_id, "original": True}))

    async def file(self, file_id):
        return await self.call("source_file", {"type": "zsxq", "file_id": file_id})


@asynccontextmanager
async def connect_source():
    endpoint = load_endpoint()
    # HTTP request log messages may include the credential-bearing endpoint.
    for name in ("httpx", "httpcore", "mcp", "httpx_sse"):
        logging.getLogger(name).setLevel(logging.CRITICAL)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=30), follow_redirects=False) as client:
        async with streamable_http_client(endpoint, http_client=client) as streams:
            async with ClientSession(streams[0], streams[1], read_timeout_seconds=timedelta(seconds=150)) as session:
                initialization = await session.initialize()
                advertised = await session.list_tools()
                tools = {t.name: t for t in advertised.tools}
                if not TOOL_NAMES.issubset(tools):
                    raise SourceError("服务缺少搜索、读取或下载工具")
                info = {"name": initialization.serverInfo.name,
                        "version": initialization.serverInfo.version,
                        "protocol": initialization.protocolVersion,
                        "tools": [{"name": t.name, "input_schema": t.inputSchema}
                                  for t in advertised.tools if t.name in TOOL_NAMES]}
                yield VisioneSource(session, endpoint, info)
