"""Reusable three-stage retrieval subgraph; no model or investment conclusions."""
from pathlib import Path
from typing import Protocol, TypedDict
from langgraph.graph import END, START, StateGraph
from .file_store import MAX_BYTES, download_pdf, save_json
from .mcp_source import GROUPS, SourceError, redact, require_groups


class RetrievalSource(Protocol):
    async def search(self, query, page, page_size=20): ...
    async def read(self, item_id): ...
    async def file(self, file_id): ...


class RetrievalState(TypedDict, total=False):
    query: str
    sources: list[str]
    max_pages: int
    max_items: int
    max_files: int
    run_id: str
    hits: list[dict]
    documents: list[dict]
    attachments: list[dict]
    downloads: list[dict]
    errors: list[dict]
    search_pages: int
    search_total: int
    download_status: str
    status: str


def build_retrieval_graph(source: RetrievalSource, root: Path, checkpointer=None):
    async def search(state: RetrievalState):
        if not state.get("query", "").strip():
            raise ValueError("搜索词不能为空")
        if not state.get("sources") or not set(state["sources"]).issubset(GROUPS):
            raise ValueError("资料来源仅允许 180K Research 和 2030FY")
        require_groups(state["sources"])
        for name, lower, upper in (("max_pages", 1, 10), ("max_items", 1, 20), ("max_files", 0, 20)):
            if not lower <= state[name] <= upper:
                raise ValueError(f"{name} 超出允许范围")
        hits, seen, scanned, total = [], set(), 0, 0
        for page in range(1, state["max_pages"] + 1):
            result = await source.search(state["query"], page)
            items = result.get("data")
            if not isinstance(items, list):
                raise SourceError("搜索结果格式异常")
            scanned, total = page, int(result.get("total", 0))
            for item in items:
                if item.get("type") != "zsxq" or item.get("source") not in state["sources"]:
                    continue
                if not str(item.get("id", "")).isdigit() or str(item["id"]) in seen:
                    continue
                seen.add(str(item["id"]))
                hits.append({k: redact(item.get(k)) for k in ("id", "type", "title", "source", "date", "summary")})
                if len(hits) >= state["max_items"]:
                    break
            if len(hits) >= state["max_items"] or not items or page * 20 >= total:
                break
        return {"hits": hits, "search_pages": scanned, "search_total": total,
                "documents": [], "attachments": [], "downloads": [], "errors": [],
                "status": "running", "download_status": "not_started"}

    async def read(state: RetrievalState):
        documents, attachments, errors = [], [], list(state["errors"])
        for hit in state["hits"]:
            try:
                response = await source.read(str(hit["id"]))
                item = response.get("data", {})
                if (str(item.get("id")) != str(hit["id"]) or item.get("type") != "zsxq" or
                        item.get("group") not in state["sources"] or
                        str(item.get("group_id")) != GROUPS.get(item.get("group"))):
                    raise SourceError("读取结果与允许的来源或资料 ID 不一致")
                granted = item.get("original_granted") is True
                summary = item.get("summary") or item.get("ai_summary") or ""
                original = item.get("original", "") if granted else ""
                relative = Path("outputs") / state["run_id"] / "documents" / (str(hit["id"]) + ".json")
                document = {"id": str(hit["id"]), "type": "zsxq", "source": item["group"],
                            "group_id": str(item["group_id"]), "title": item.get("title", ""),
                            "date": item.get("create_time"), "date_kind": "source_post_time",
                            "original_granted": granted, "original_chars": len(original),
                            "summary_chars": len(summary), "path": relative.as_posix()}
                save_json(root / relative, {**document, "summary": summary, "original": original,
                                          "files": item.get("files", []),
                                          "access_message": item.get("msg"), "quota": item.get("quota")})
                documents.append(document)
                for file in item.get("files", []):
                    if (file.get("downloadable") is True and str(file.get("file_id", "")).isdigit()
                            and (str(file.get("ext", "")).lower() == ".pdf" or
                                 str(file.get("name", "")).lower().endswith(".pdf"))):
                        attachments.append({"file_id": str(file["file_id"]), "name": file.get("name"),
                                            "size": file.get("size"), "type": "zsxq",
                                            "item_id": document["id"], "source": document["source"]})
            except SourceError as exc:
                errors.append({"node": "read", "item_id": hit["id"], "message": str(exc)})
        return {"documents": documents, "attachments": attachments, "errors": errors}

    def after_read(state: RetrievalState):
        return "download" if state["max_files"] and state["attachments"] else "finish"

    async def download(state: RetrievalState):
        downloads, errors, seen = [], list(state["errors"]), set()
        attempted = 0
        # Prefer an attachment whose filename contains the query; otherwise retain server ordering.
        candidates = sorted(state["attachments"], key=lambda f: state["query"].casefold() not in str(f["name"]).casefold())
        for attachment in candidates:
            if attachment["file_id"] in seen:
                continue
            seen.add(attachment["file_id"])
            if attempted >= state["max_files"]:
                break
            attempted += 1
            try:
                if attachment.get("size") and int(attachment["size"]) > MAX_BYTES:
                    raise SourceError("单文件超过 128 MiB 上限")
                downloads.append(await download_pdf(source, attachment, root))
            except SourceError as exc:
                errors.append({"node": "download", "file_id": attachment["file_id"], "message": str(exc)})
        return {"downloads": downloads, "errors": errors,
                "download_status": "completed" if len(downloads) == attempted else "partial_or_failed"}

    def finish(state: RetrievalState):
        if not state["hits"]:
            status = "no_results"
        elif not state["documents"]:
            status = "failed"
        elif state["errors"]:
            status = "partial"
        else:
            status = "completed"
        download_status = state["download_status"]
        if download_status == "not_started":
            download_status = "disabled" if not state["max_files"] else "no_pdf_attachments"
        return {"status": status, "download_status": download_status}

    builder = StateGraph(RetrievalState)
    for name, node in (("search", search), ("read", read), ("download", download), ("finish", finish)):
        builder.add_node(name, node)
    builder.add_edge(START, "search")
    builder.add_edge("search", "read")
    builder.add_conditional_edges("read", after_read, {"download": "download", "finish": "finish"})
    builder.add_edge("download", "finish")
    builder.add_edge("finish", END)
    return builder.compile(checkpointer=checkpointer)
