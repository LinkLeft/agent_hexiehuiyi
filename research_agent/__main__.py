import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

# This scaffold runs locally without uploading traces, even if inherited from the shell.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from langgraph.checkpoint.sqlite import SqliteSaver
from .demo import DemoAnalyst, DemoSource
from .graph import build_graph

ROOT = Path(__file__).resolve().parent.parent


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="独立 LangGraph 投研编排：离线演示与真实 MCP 资料访问")
    sub = parser.add_subparsers(dest="command", required=True)
    from .conversion.cli import register, execute
    register(sub)
    demo = sub.add_parser("demo", help="运行离线样例，不调用模型/MCP")
    demo.add_argument("--question", default="验证投研资料检索与补充检索流程")
    demo.add_argument("--max-rounds", type=int, choices=range(1, 6), default=2)
    diagram = sub.add_parser("graph", help="输出 Mermaid 编排图")
    diagram.add_argument("--live", action="store_true", help="输出真实资料检索子图")
    sub.add_parser("mcp-check", help="连接真实 MCP 并检查三个工具，不读取资料")
    fetch = sub.add_parser("fetch", help="通过真实 MCP 搜索、读取和下载")
    fetch.add_argument("--query", required=True)
    fetch.add_argument("--source", choices=["both", "180K Research", "2030FY"], default="both")
    fetch.add_argument("--max-pages", type=int, choices=range(1, 11), default=1)
    fetch.add_argument("--max-items", type=int, choices=range(1, 21), default=2)
    fetch.add_argument("--max-files", type=int, choices=range(0, 21), default=2)
    live_show = sub.add_parser("live-show", help="读取真实检索运行状态")
    live_show.add_argument("thread_id")
    show = sub.add_parser("show", help="读取本地运行状态")
    show.add_argument("thread_id")
    args = parser.parse_args()
    if args.command == "convert":
        execute(args, ROOT)
        return
    if args.command in ("mcp-check", "fetch", "live-show"):
        from .live import run_live, safe_error
        try:
            raise SystemExit(asyncio.run(run_live(args, ROOT)))
        except Exception as exc:
            print(json.dumps({"error": safe_error(exc)}, ensure_ascii=False))
            raise SystemExit(1) from None
    source, analyst = DemoSource(), DemoAnalyst()
    if args.command == "graph":
        if args.live:
            from .retrieval_graph import build_retrieval_graph
            print(build_retrieval_graph(None, ROOT).get_graph().draw_mermaid())
        else:
            print(build_graph(source, analyst).get_graph().draw_mermaid())
        return
    (ROOT / "data").mkdir(exist_ok=True)
    with SqliteSaver.from_conn_string(str(ROOT / "data" / "checkpoints.sqlite3")) as saver:
        graph = build_graph(source, analyst, saver)
        if args.command == "show":
            snapshot = graph.get_state({"configurable": {"thread_id": args.thread_id}})
            if not snapshot.values:
                parser.error("未找到该运行记录")
            print(json.dumps(snapshot.values, ensure_ascii=False, indent=2))
            return
        thread_id = uuid4().hex
        result = graph.invoke({"question": args.question, "max_rounds": args.max_rounds},
                              {"configurable": {"thread_id": thread_id}, "recursion_limit": 32})
        destination = ROOT / "outputs" / thread_id
        destination.mkdir(parents=True)
        (destination / "report.md").write_text(result["report"], encoding="utf-8")
        (destination / "state.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"mode": "offline-demo", "thread_id": thread_id,
                          "status": result["status"], "rounds": result["rounds"],
                          "report": str(destination / "report.md")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
