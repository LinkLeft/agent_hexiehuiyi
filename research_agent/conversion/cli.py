import json
from pathlib import Path
from . import manager
from .storage import relative_path
from .vision import import_response


def register(sub):
    parser = sub.add_parser("convert", help="PDF 转 HTML：本地人工识别与 LangGraph 恢复")
    actions = parser.add_subparsers(dest="action", required=True)
    start = actions.add_parser("start")
    start.add_argument("--manifest", required=True)
    for name in ("status", "pending", "resume"):
        actions.add_parser(name).add_argument("--batch", required=True)
    load = actions.add_parser("import")
    load.add_argument("--batch", required=True)
    load.add_argument("--document", required=True)
    load.add_argument("--response", required=True)
    review = actions.add_parser("review")
    review.add_argument("--batch", required=True)
    review.add_argument("--document", required=True)
    review.add_argument("--decision", choices=["approve", "reject"], required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--all-pages", action="store_true")
    review.add_argument("--notes", default="")
    actions.add_parser("graph")
    rebuild = actions.add_parser("rebuild")
    rebuild.add_argument("--batch", required=True)
    rebuild.add_argument("--document", required=True)
    rebuild.add_argument("--resegment", action="store_true", help="重新提取页面，旧布局归档并重新验收")


def execute(args, root):
    if args.action == "start":
        folder = manager.initialize(root, args.manifest)
        result = manager.run_batch(folder)
    elif args.action == "graph":
        from .workflow import document_graph
        print(document_graph(None).get_graph(xray=1).draw_mermaid())
        return
    elif args.action == "import":
        result = {"imported": import_response(relative_path(Path(args.batch)/"documents", args.document), args.response)}
    elif args.action == "review":
        result = manager.review(args.batch, args.document, args.decision, args.reviewer, args.all_pages, args.notes)
    elif args.action == "rebuild":
        result = manager.rebuild(args.batch,args.document,args.resegment)
    else:
        result = {"status": manager.refresh, "pending": manager.pending, "resume": manager.run_batch}[args.action](args.batch)
    print(json.dumps(result, ensure_ascii=False, indent=2))
