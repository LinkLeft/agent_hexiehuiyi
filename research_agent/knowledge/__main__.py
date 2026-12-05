import argparse
import importlib.util
import json
import sys
from pathlib import Path

from .store import read, write, read_blocks, read_evidence, read_figure, read_page_context, get_document_manifest
from .workflow import initialize, run_batch, report, validate_review, migrate, revise_document
from .evaluation import annotation_tasks, freeze, preview, evaluate, enable_reranker


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="AI 文档压缩、生命周期与证据检索；不删除原件")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    fetch_models = sub.add_parser("fetch-models", help="下载入库所需的 Docling 模型（逐文件校验，不使用符号链接）")
    fetch_models.add_argument("--with-retrieval", action="store_true", help="同时下载混合检索用的向量与重排模型")
    fetch_models.add_argument("--model-cache", help="向量与重排模型目录，默认 data/models")
    build = sub.add_parser("build")
    build.add_argument("manifest"); build.add_argument("output"); build.add_argument("--as-of", required=True)
    build.add_argument("--parser", choices=["native", "docling"], default="docling")
    build.add_argument("--metadata", help="按 document_id 索引的日期/公司来源信息 JSON")
    build.add_argument("--no-summary", action="store_true", help="不生成报告开头的核心观点块（默认生成，需要对话 GPT 完成任务）")
    build.add_argument("--keep-sidebar", action="store_true", help="保留摩根士丹利模板第 1 页右栏（默认只留分析师姓名、邮箱、电话）")
    p = sub.add_parser("summary-tasks", help="列出等待 GPT 撰写核心观点的报告及结果模板"); p.add_argument("output")
    p = sub.add_parser("summary-import", help="导入 GPT 写好的核心观点结果，之后执行 resume")
    p.add_argument("document"); p.add_argument("response")
    for name in ("resume", "report", "annotate", "tasks"):
        p = sub.add_parser(name); p.add_argument("output")
    p = sub.add_parser("review"); p.add_argument("document"); p.add_argument("response")
    p = sub.add_parser("revise"); p.add_argument("document"); p.add_argument("destination"); p.add_argument("corrections")
    p = sub.add_parser("freeze"); p.add_argument("source"); p.add_argument("destination")
    p = sub.add_parser("enable-reranker"); p.add_argument("database"); p.add_argument("baseline"); p.add_argument("reranked")
    p = sub.add_parser("ocr"); p.add_argument("image"); p.add_argument("destination")
    p = sub.add_parser("read"); p.add_argument("package"); p.add_argument("--blocks", nargs="*"); p.add_argument("--principal", default="local-owner")
    p = sub.add_parser("read-evidence"); p.add_argument("package"); p.add_argument("blocks", nargs="+"); p.add_argument("--principal", default="local-owner")
    p = sub.add_parser("bind-quote"); p.add_argument("package"); p.add_argument("quote"); p.add_argument("--blocks", nargs="+"); p.add_argument("--principal", default="local-owner")
    p = sub.add_parser("check-bindings"); p.add_argument("package"); p.add_argument("answer"); p.add_argument("--principal", default="local-owner")
    p = sub.add_parser("figure"); p.add_argument("package"); p.add_argument("block"); p.add_argument("--principal", default="local-owner")
    p = sub.add_parser("page"); p.add_argument("package"); p.add_argument("page",type=int); p.add_argument("--principal",default="local-owner"); p.add_argument("--dpi",type=int,default=180)
    p = sub.add_parser("preview"); p.add_argument("package"); p.add_argument("destination")
    p = sub.add_parser("migrate"); p.add_argument("package"); p.add_argument("destination"); p.add_argument("proposal"); p.add_argument("--as-of", required=True)
    p = sub.add_parser("index"); p.add_argument("database"); p.add_argument("packages", nargs="+"); p.add_argument("--experimental-candidates", action="store_true"); p.add_argument("--lexical-only", action="store_true"); p.add_argument("--model-cache")
    p = sub.add_parser("search"); p.add_argument("database"); p.add_argument("query"); p.add_argument("--principal", default="local-owner"); p.add_argument("--lexical-only", action="store_true"); p.add_argument("--model-cache"); p.add_argument("--rerank", action="store_true"); p.add_argument("--date-from"); p.add_argument("--date-to"); p.add_argument("--latest", action="store_true")
    p = sub.add_parser("evaluate"); p.add_argument("database"); p.add_argument("suite"); p.add_argument("destination"); p.add_argument("--lexical-only", action="store_true"); p.add_argument("--model-cache"); p.add_argument("--rerank", action="store_true")
    args = parser.parse_args()
    c = args.command
    if c == "fetch-models":
        from .models import fetch_project_models
        result = fetch_project_models(args.with_retrieval, args.model_cache)
    elif c == "doctor":
        result = {m: importlib.util.find_spec(m) is not None for m in ("zstandard", "docling", "rapidocr_onnxruntime", "sentence_transformers", "jieba")}
    elif c == "build":
        root = Path(__file__).resolve().parents[2]
        from .layout import MS_SIDEBAR_RULE
        result = run_batch(initialize(root, args.manifest, args.output, args.as_of, args.parser,
                                      read(args.metadata) if args.metadata else None, summary=not args.no_summary,
                                      layout_rules=() if args.keep_sidebar else (MS_SIDEBAR_RULE,)))
    elif c == "summary-tasks":
        from .summary import pending_summaries
        result = pending_summaries(args.output)
    elif c == "summary-import":
        from .summary import import_summary
        result = import_summary(args.document, args.response)
    elif c == "resume": result = run_batch(args.output)
    elif c == "report": result = report(args.output)
    elif c == "annotate": result = annotation_tasks(args.output)
    elif c == "tasks": result = [read(p) for p in Path(args.output).glob("documents/*/review-task.json")]
    elif c == "review":
        response = read(args.response); validate_review(args.document, response)
        write(Path(args.document)/"review-response.json", response); result = {"imported": True, "next": "resume"}
        job = read(Path(args.document)/"job.json")
        if job.get("migration") or job.get("representation_revision"):
            from .workflow import package_hash
            from .store import size
            candidate = Path(args.document)/"candidate"
            write(Path(args.document)/"accepted.json", {"package_hash": package_hash(candidate), "review": response,
                    "replacement_eligible": size(candidate) < job["original_bytes"]})
            write(Path(args.document)/"status.json", {"status": "completed", "migration": True})
            result = {"imported": True, "status": "completed", "actual_reclaimed_bytes": 0}
    elif c == "revise": result = revise_document(args.document, args.destination, read(args.corrections))
    elif c == "read":
        result = read_blocks(args.package, args.blocks, args.principal)
        if args.blocks is None:
            from .store import read_summary
            summary = read_summary(args.package, args.principal)
            result = ([summary] if summary else []) + result
    elif c == "read-evidence": result = read_evidence(args.package, args.blocks, args.principal)
    elif c == "bind-quote":
        from .evidence_binding import resolve_quote
        result=resolve_quote(args.package,args.quote,args.blocks,args.principal)
    elif c == "check-bindings":
        from .evidence_binding import validate_answer_bindings
        result={'bindings_valid':validate_answer_bindings(args.package,read(args.answer),args.principal),
                'semantic_acceptance':False}
    elif c == "figure": result = read_figure(args.package, args.block, args.principal)
    elif c == "page": result = read_page_context(args.package,args.page,args.principal,args.dpi)
    elif c == "preview": result = preview(args.package, args.destination)
    elif c == "freeze": result = freeze(args.source, args.destination)
    elif c == "enable-reranker": result = enable_reranker(args.database, args.baseline, args.reranked)
    elif c == "ocr":
        from .layout import ocr_region
        result = ocr_region(args.image); write(args.destination, result)
    elif c == "migrate": result = migrate(args.package, args.destination, read(args.proposal), args.as_of)
    else:
        from .retrieval import LocalModels, create_index, search_evidence
        models = None if args.lexical_only else LocalModels(args.model_cache)
        if c == "index": result = create_index(args.database, args.packages, models, args.experimental_candidates)
        elif c == "search": result = search_evidence(args.database, args.query, args.principal, models, args.date_from, args.date_to, args.rerank, latest=args.latest)
        else:
            result = evaluate(args.database, args.suite, models, args.rerank)
            write(args.destination, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
