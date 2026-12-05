"""Download five additional recent PDFs per requested source using the MCP graph."""
import asyncio
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
sys.stdout.reconfigure(encoding="utf-8")

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from research_agent.mcp_source import GROUPS, connect_source, SourceError, require_groups
from research_agent.file_store import download_pdf, save_json
from research_agent.live import safe_error


async def main():
    require_groups(list(GROUPS))
    run_id = "recent-" + datetime.now().strftime("%Y%m%d-") + uuid4().hex[:8]
    folder = ROOT / "outputs" / run_id
    folder.mkdir(parents=True)
    known_ids = set()
    for path in (ROOT / "outputs").glob("*/state.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        known_ids.update(str(f["file_id"]) for f in record.get("downloads", []))
    known_hashes = {p.stem for p in (ROOT / "data" / "files").glob("*.pdf")}
    cutoff = (datetime.now() - timedelta(days=14)).strftime("%Y-%m-%d")
    async with connect_source() as source:
        async def search(state):
            hits = {}
            # The service exposes only a small result window for each query.
            for query in ["", "AI", "纪要", "研报", "机器人", "半导体", "财报", "投资"]:
                result = await source.search(query, 1)
                for item in result.get("data", []):
                    if (item.get("source") in GROUPS and item.get("type") == "zsxq"
                            and str(item.get("id", "")).isdigit()
                            and str(item.get("date", ""))[:10] >= cutoff):
                        hits[str(item["id"])] = {k: item.get(k) for k in ("id", "title", "source", "date", "type")}
                print(json.dumps({"stage": "search", "query": query, "recent_candidates": len(hits)}, ensure_ascii=False), flush=True)
            return {"hits": sorted(hits.values(), key=lambda x: x["date"], reverse=True),
                    "cutoff": cutoff, "run_id": run_id, "downloads": [], "errors": []}

        async def read(state):
            pools = {group: [] for group in GROUPS}
            documents, errors, seen = [], [], set(known_ids)
            for hit in state["hits"]:
                group = hit["source"]
                if len(pools[group]) >= 8:
                    continue
                try:
                    result = await source.read(str(hit["id"]))
                    item = result.get("data", {})
                    if str(item.get("group_id")) != GROUPS[group] or item.get("group") != group:
                        raise SourceError("资料来源与搜索结果不一致")
                    if str(item.get("id")) != str(hit["id"]):
                        raise SourceError("资料 ID 不一致")
                    save_json(folder / "documents" / (str(hit["id"]) + ".json"), item)
                    documents.append(hit)
                    for f in item.get("files", []):
                        file_id = str(f.get("file_id", ""))
                        if (f.get("downloadable") is True and file_id.isdigit() and file_id not in seen
                                and str(f.get("name", "")).lower().endswith(".pdf")):
                            seen.add(file_id)
                            pools[group].append({"file_id": file_id, "type": "zsxq", "name": f["name"],
                                 "size": f.get("size"), "source": group, "item_id": str(hit["id"]),
                                 "source_date": hit["date"], "topic_title": hit["title"]})
                    print(json.dumps({"stage": "read", "source": group, "date": hit["date"],
                                      "candidate_files": len(pools[group])}, ensure_ascii=False), flush=True)
                except SourceError as exc:
                    errors.append({"node": "read", "id": hit["id"], "message": str(exc)})
            save_json(folder / "candidates.json", pools)
            return {**state, "documents": documents, "pools": pools, "errors": errors}

        async def download(state):
            downloads, errors = [], list(state["errors"])
            hashes = set(known_hashes)
            for group, candidates in state["pools"].items():
                count = 0
                for candidate in candidates:
                    if count >= 5:
                        break
                    try:
                        record = await download_pdf(source, candidate, ROOT)
                        if record["sha256"] in hashes:
                            continue
                        hashes.add(record["sha256"])
                        downloads.append(record)
                        count += 1
                        save_json(folder / "downloads.json", downloads)
                        print(json.dumps({"stage": "download", "source": group, "count": count,
                                          "name": record["name"], "bytes": record["bytes"], "pages": record["pages"]}, ensure_ascii=False), flush=True)
                    except Exception as exc:
                        errors.append({"node": "download", "file_id": candidate["file_id"], "message": safe_error(exc)})
                        print(json.dumps(errors[-1], ensure_ascii=False), flush=True)
            counts = {g: sum(f["source"] == g for f in downloads) for g in GROUPS}
            return {**state, "downloads": downloads, "counts": counts, "errors": errors,
                    "status": "completed" if all(n == 5 for n in counts.values()) else "partial"}

        graph = StateGraph(dict)
        graph.add_node("search", search)
        graph.add_node("read", read)
        graph.add_node("download", download)
        graph.add_edge(START, "search")
        graph.add_edge("search", "read")
        graph.add_edge("read", "download")
        graph.add_edge("download", END)
        try:
            async with AsyncSqliteSaver.from_conn_string(str(ROOT / "data" / "recent.sqlite3")) as saver:
                result = await graph.compile(checkpointer=saver).ainvoke({}, {"configurable": {"thread_id": run_id}})
        finally:
            save_json(folder / "tool_calls.json", source.calls)
        save_json(folder / "state.json", result)
        lines = ["# 近期 PDF 下载清单", "", "每个来源新增 5 份；跳过本项目之前已下载的文件。日期为来源帖子时间，并非已核实的报告原始发布日期。", "",
                 f"状态：{result['status']}；文件数：{len(result['downloads'])}；合计字节：{sum(f['bytes'] for f in result['downloads'])}", "",
                 "| 来源 | 帖子日期 | PDF | 页数 | 字节数 |", "|---|---|---|---:|---:|"]
        for f in result["downloads"]:
            lines.append(f"| {f['source']} | {f['source_date']} | [{f['name']}](../../{f['path']}) | {f['pages']} | {f['bytes']:,} |")
        lines += ["", "全部文件经过来源大小匹配、PDF 文件头/结束标记、严格解析与页面内容流检查；记录 SHA-256 供去重与复核。"]
        (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
        print(json.dumps({"run_id": run_id, "status": result["status"], "counts": result["counts"],
                          "report": str(folder / "report.md")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        print(safe_error(exc), flush=True)
        raise SystemExit(1) from None
