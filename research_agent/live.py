import json
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from .file_store import save_json
from .mcp_source import GROUPS, SourceError, connect_source, redact
from .retrieval_graph import build_retrieval_graph


def safe_error(exc):
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(dict.fromkeys(safe_error(e) for e in exc.exceptions))
    if isinstance(exc, (SourceError, ValueError)):
        return str(redact(str(exc)))[:1200]
    return f"{type(exc).__name__}：连接或处理失败（已隐藏底层 URL 和凭据）"


def write_report(root, run_id, state):
    destination = root / "outputs" / run_id
    save_json(destination / "state.json", state)
    lines = ["# 真实资料接入记录", "", "本记录验证资料访问，不是模型生成的投研分析。", "",
             f"查询：{state['query']}", f"状态：{state['status']}",
             f"搜索总匹配数（过滤来源前）：{state['search_total']}",
             f"已读取：{len(state['documents'])}；已下载：{len(state['downloads'])}",
             f"下载状态：{state['download_status']}", "", "## 已读取资料", ""]
    for doc in state["documents"]:
        path = "documents/" + Path(doc["path"]).name
        lines += [f"- [{doc['title']}]({path}) — {doc['source']} / {doc['type']} / {doc['date']}；"
                  f"原文授权={doc['original_granted']}，正文 {doc['original_chars']} 字符。"]
    lines += ["", "日期为来源帖子时间，不代表附件原始发布日期。正文与摘要分别保存，不将摘要冒充原文。",
              "", "## 已下载 PDF", ""]
    for file in state["downloads"]:
        lines += [f"- [{file['name']}](../../{file['path']}) — {file['source']}；"
                  f"{file['bytes']:,} 字节，{file['pages']} 页；SHA-256：`{file['sha256']}`。"]
    lines += ["", "文件通过来源大小、文件头/结束标记及 PDF 页面内容流解析检查。"
              "该检查不能证明上游附件内容无缺页或金融观点正确。"]
    if state["errors"]:
        lines += ["", "## 未完成项", "", "```json", json.dumps(state["errors"], ensure_ascii=False, indent=2), "```"]
    (destination / "report.md").write_text("\n\n".join(lines), encoding="utf-8")


async def run_live(args, root: Path):
    root.joinpath("data").mkdir(exist_ok=True)
    if args.command == "live-show":
        async with AsyncSqliteSaver.from_conn_string(str(root / "data" / "retrieval.sqlite3")) as saver:
            graph = build_retrieval_graph(None, root, saver)
            snapshot = await graph.aget_state({"configurable": {"thread_id": args.thread_id}})
            if not snapshot.values:
                raise SourceError("没有找到真实检索运行记录")
            print(json.dumps(snapshot.values, ensure_ascii=False, indent=2))
        return 0
    async with connect_source() as source:
        if args.command == "mcp-check":
            print(json.dumps(source.server_info, ensure_ascii=False, indent=2))
            return 0
        run_id = uuid4().hex
        destination = root / "outputs" / run_id
        initial = {"query": args.query, "sources": list(GROUPS) if args.source == "both" else [args.source],
                   "max_pages": args.max_pages, "max_items": args.max_items,
                   "max_files": args.max_files, "run_id": run_id}
        config = {"configurable": {"thread_id": run_id}}
        save_json(destination / "connection.json", source.server_info)
        async with AsyncSqliteSaver.from_conn_string(str(root / "data" / "retrieval.sqlite3")) as saver:
            graph = build_retrieval_graph(source, root, saver)
            try:
                result = await graph.ainvoke(initial, config)
            except Exception as exc:
                save_json(destination / "error.json", {"message": safe_error(exc), "run_id": run_id})
                raise SourceError(f"运行 {run_id} 未完成：{safe_error(exc)}") from None
            finally:
                save_json(destination / "tool_calls.json", source.calls)
        write_report(root, run_id, result)
        print(json.dumps({"mode": "live-mcp", "run_id": run_id, "status": result["status"],
                          "search_hits": len(result["hits"]), "read_documents": len(result["documents"]),
                          "originals_granted": sum(d["original_granted"] for d in result["documents"]),
                          "download_status": result["download_status"], "downloaded_files": len(result["downloads"]),
                          "downloaded_bytes": sum(f["bytes"] for f in result["downloads"]),
                          "report": str(destination / "report.md")}, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "completed" else 1
