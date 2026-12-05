import html
import json
import sqlite3
import traceback
from pathlib import Path
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send
from .schema import BatchState
from .storage import read, write, digest, byte_size, tree_digest, relative_path
from .workflow import document_graph
from .vision import import_response
from .evaluate import metrics


def initialize(root, manifest):
    root=Path(root).resolve();manifest=Path(manifest).resolve();source=read(manifest)
    rows=source.get("downloads",source.get("documents",[]))
    if not rows:raise ValueError("输入清单中没有文件")
    records={}
    for row in rows:
        path=Path(row["path"])
        if not path.is_absolute():path=root/path
        sha=digest(path.read_bytes())
        if row.get("sha256") and row["sha256"]!=sha:raise ValueError("输入清单哈希不匹配")
        records[sha]={"source_path":str(path.resolve()),"source_hash":sha,"document_id":sha[:20],
                      "title":row.get("name",path.name),"source":row.get("source","local"),
                      "source_date":row.get("source_date"),"page_count":row.get("pages",0)}
    batch_id="conversion-"+digest({"sources":list(records),"pipeline":"v2"})[:16]
    folder=root/"outputs"/batch_id
    if (folder/"batch.json").exists():return folder
    docs=[]
    longest=max(records.values(),key=lambda r:r["page_count"])
    for record in records.values():
        docdir=folder/"documents"/record["document_id"]
        docdir.mkdir(parents=True,exist_ok=True)
        samples=[1]
        if record is longest and record["page_count"]>1:samples.append(2)
        if "Citrini" in record["title"] and record["page_count"]>=4:samples.append(4)
        record["sample_pages"]=samples
        write(docdir/"document.json",record)
        docs.append({"document_id":record["document_id"],"docdir":str(docdir),"status":"pending"})
    write(folder/"batch.json",{"batch_id":batch_id,"manifest_ref":str(manifest),"documents":docs,
          "created_at":datetime.now(timezone(timedelta(hours=8))).isoformat(),"mode":"manual_vision","file_concurrency":2,"block_concurrency":4})
    return folder


def run_document(job):
    docdir=Path(job["docdir"]);meta=read(docdir/"document.json")
    config={"configurable":{"thread_id":meta["document_id"]},"recursion_limit":10000,"max_concurrency":4}
    write(docdir/"status.json",{"document_id":meta["document_id"],"title":meta["title"],"docdir":str(docdir),"status":"running","page_count":meta["page_count"],"pauses":[]})
    try:
        with SqliteSaver.from_conn_string(str(docdir/"workflow.sqlite3")) as saver:
            graph=document_graph(saver)
            snapshot=graph.get_state(config)
            if snapshot.values:
                if snapshot.next:
                    graph.invoke(Command(resume=True) if snapshot.interrupts else None,config)
            else:
                graph.invoke({"document_id":meta["document_id"],"docdir":str(docdir),
                     "source_hash":meta["source_hash"],"source_path":meta["source_path"],
                     "sample_pages":meta["sample_pages"],"status":"pending"},config)
            snapshot=graph.get_state(config,subgraphs=True)
            pauses=[i.value for i in snapshot.interrupts]
            value=dict(snapshot.values)
            if pauses:
                value["status"]="needs_review" if pauses[0].get("kind")=="human_review" else "waiting_for_vision"
            record={"document_id":meta["document_id"],"title":meta["title"],"status":value.get("status","running"),
                    "phase":value.get("phase"),"page_cursor":value.get("page_cursor",0),"page_count":value.get("page_count"),
                    "pauses":pauses,"docdir":str(docdir),"next":list(snapshot.next)}
            write(docdir/"status.json",record)
            return record
    except Exception as exc:
        record={"document_id":meta["document_id"],"title":meta["title"],"status":"failed",
                "docdir":str(docdir),"error":type(exc).__name__+": "+str(exc)}
        write(docdir/"status.json",record)
        (docdir/"error.log").write_text(traceback.format_exc(),encoding="utf-8")
        return record


def refresh(folder):
    folder=Path(folder);batch=read(folder/"batch.json");records=[];counts={};totals={"original_bytes":0,"replacement_bytes":0,"actual_cloud_reclaimed_bytes":0}
    for job in batch["documents"]:
        docdir=Path(job["docdir"])
        status=read(docdir/"status.json") if (docdir/"status.json").exists() else job
        records.append(status);counts[status["status"]]=counts.get(status["status"],0)+1
        if (docdir/"metrics.json").exists():
            m=metrics(docdir,status["status"]=="completed");write(docdir/"metrics.json",m)
            totals["original_bytes"]+=m["original_bytes"];totals["replacement_bytes"]+=m["replacement_bytes"]
    totals["candidate_saving_bytes"]=totals["original_bytes"]-totals["replacement_bytes"]
    totals["working_directory_bytes"]=byte_size(folder)
    write(folder/"summary.json",{"batch_id":batch["batch_id"],"counts":counts,"documents":records,"metrics":totals})
    rows=[]
    for r in records:
        docdir=Path(r["docdir"]);relative="documents/"+r["document_id"]
        m=read(docdir/"metrics.json") if (docdir/"metrics.json").exists() else {}
        links=f'<a href="{relative}/review.html">逐页对照</a> · <a href="{relative}/package/index.html">阅读 HTML</a>' if (docdir/"package/index.html").exists() else '等待识别结果'
        rows.append(f'<tr><td>{html.escape(r.get("title",r["document_id"]))}</td><td>{r["status"]}</td><td>{r.get("page_cursor",0)}/{r.get("page_count","?")}</td><td>{m.get("replacement_bytes",0):,}</td><td>{links}</td></tr>')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>PDF 转换验收工作台</title><style>body{{font:15px/1.7 system-ui;margin:30px;color:#243440;background:#f4f7fa}}main{{max-width:1300px;margin:auto}}table{{border-collapse:collapse;background:white;width:100%}}td,th{{padding:12px;border-bottom:1px solid #ddd;text-align:left}}a{{color:#176d91}}h1{{color:#143a4c}}.notice{{background:#fff5d6;padding:16px}}</style><main><h1>PDF 转可编辑 HTML · 本地验收</h1><p class="notice">原件保留，云端回收为 0。候选体积变化不等于已经释放空间。每份报告须由人逐页确认后才可标为已验收。</p><p>状态：{html.escape(json.dumps(counts,ensure_ascii=False))}</p><p>原件：{totals['original_bytes']:,} B · 替代包：{totals['replacement_bytes']:,} B · 候选减少：{totals['candidate_saving_bytes']:,} B</p><table><tr><th>报告</th><th>状态</th><th>页进度</th><th>替代包字节</th><th>打开</th></tr>{''.join(rows)}</table><p><a href="summary.json">完整统计 JSON</a></p></main></html>'''
    (folder/"index.html").write_text(page,encoding="utf-8")
    report=["# PDF 转 HTML 批次报告", "", f"批次：`{batch['batch_id']}`", "",
        "这是本地转换候选。自动检查、视觉协助和人工验收分开记录；原 PDF 保留，实际云端回收为 0。", "",
        "| 文件 | 状态 | 原件字节 | 替代包字节 | 候选减少字节 | 自动检查 |", "|---|---|---:|---:|---:|---|"]
    routes={};warning_pages=0;reviewed=0
    for r in records:
        d=Path(r["docdir"]);meta=read(d/"document.json")
        m=read(d/"metrics.json") if (d/"metrics.json").exists() else {}
        e=read(d/"evaluation.json") if (d/"evaluation.json").exists() else {}
        title=meta["title"].replace("|","/")
        report.append(f"| [{title}](documents/{r['document_id']}/review.html) | {r['status']} | {m.get('original_bytes',0):,} | {m.get('replacement_bytes',0):,} | {m.get('candidate_saving_bytes',0):,} | {'通过' if e.get('automatic_pass') else '未通过或未完成'} |")
        for key,value in e.get("routes",{}).items():routes[key]=routes.get(key,0)+value
        warning_pages+=len(e.get("source_render_warning_pages",[]))
        reviewed+=r["status"]=="completed"
    report += ["",f"原件合计：{totals['original_bytes']:,} B。替代包合计：{totals['replacement_bytes']:,} B。候选差值：{totals['candidate_saving_bytes']:,} B（负数表示变大）。",
        f"工作目录占用快照：{totals['working_directory_bytes']:,} B，包括替代包、预览、候选、检查点和历史；不包括目录外保留的原 PDF。",
        "",f"块处理路线：`{json.dumps(routes,ensure_ascii=False)}`。",
        f"人工通过：{reviewed}/{len(records)}。来源渲染资源告警涉及 {warning_pages} 页，应打开原 PDF 进一步核对。",
        "", "## 如何解释", "",
        "- native_text / vision_transcription：可编辑文字。后者是导入转录，不代表配置了自动 OCR。",
        "- semantic_table / semantic_rebuild：可编辑表格/图表数据；仍需核对单位、图例和来源。",
        "- vector_preserve：保留矢量形状，未恢复原始数据。",
        "- raster_keep：保留区域图像，只能调整展示位置和尺寸。",
        "- 自动检查通过不能证明金融数据关系或阅读顺序完全正确。视觉检查范围见每份 vision-review.json；最终须逐页人工确认。",
        "- 每份 metrics.json 列出各类替代资源字节与额外工作目录占用。没有用传输压缩率代替磁盘统计。",
        "- 只有人工通过且替代包更小才有替换价值。本模块没有执行云端替换或删除。", ""]
    (folder/"batch-report.md").write_text("\n".join(report),encoding="utf-8")
    return {"batch":str(folder),"counts":counts,"metrics":totals}


def run_batch(folder):
    folder=Path(folder);batch=read(folder/"batch.json")
    def prepare(state):return {}
    def fanout(state):return [Send("document",job) for job in batch["documents"]]
    def worker(job):
        # Do not resume an unanswered interrupt merely because another document is ready.
        docdir=Path(job["docdir"])
        if (docdir/"status.json").exists():
            previous=read(docdir/"status.json")
            for pause in previous.get("pauses",[]):
                ids=pause.get("task_ids",[pause.get("task_id")])
                if pause.get("kind")=="vision" and any(t and not (docdir/"tasks"/t/"response.json").exists() for t in ids):
                    return {"documents":{job["document_id"]:previous}}
                if pause.get("kind")=="human_review" and not (docdir/"human-review.json").exists():
                    return {"documents":{job["document_id"]:previous}}
        result=run_document(job)
        print(json.dumps({"document":result["document_id"],"status":result["status"],"page":result.get("page_cursor"),"error":result.get("error")},ensure_ascii=False),flush=True)
        return {"documents":{job["document_id"]:result}}
    builder=StateGraph(BatchState);builder.add_node("prepare",prepare);builder.add_node("document",worker)
    builder.add_edge(START,"prepare");builder.add_conditional_edges("prepare",fanout,["document"]);builder.add_edge("document",END)
    builder.compile().invoke({"batch_id":batch["batch_id"],"documents":{}},{"max_concurrency":2,"recursion_limit":100})
    return refresh(folder)


def pending(folder):
    folder=Path(folder);result=[]
    for path in folder.glob("documents/*/tasks/*/task.json"):
        if not (path.parent/"response.json").exists() and not (path.parent/"superseded.json").exists():
            task=read(path);result.append({"document_id":path.parents[2].name,"task_id":task["task_id"],
                "role":task["role"],"pages":task["inputs"]["pages"],"task":str(path),"template":str(path.parent/"response.template.json")})
    return result


def rebuild(folder, document_id, resegment=False):
    """Invalidate approval and restart only this document after a local implementation fix."""
    from .extract import extract_page, fallback_page
    folder=Path(folder);docdir=relative_path(folder/"documents",document_id)
    meta=read(docdir/"document.json")
    if digest(Path(meta["source_path"]).read_bytes())!=meta["source_hash"]:
        raise ValueError("来源已改变，应新建批次")
    if (docdir/"human-review.json").exists():
        old=read(docdir/"human-review.json")
        write(docdir/"review-history"/(digest(old)+".json"),old)
        (docdir/"human-review.json").unlink()
    if resegment:
        for n in range(1,meta["page_count"]+1):
            old=docdir/"pages"/f"{n:04d}.json"
            if old.exists():write(docdir/"page-history"/(f"{n:04d}-"+digest(read(old))[:16]+".json"),read(old))
            page=extract_page(meta["source_path"],docdir,n,meta["source_hash"],force=True)
            if meta.get("text_layer_policy")=="raster_only":
                page=fallback_page(page);page["fallback_reason"]=meta.get("text_layer_warning","Untrusted text layer")
                write(docdir/"pages"/f"{n:04d}.json",page)
    for task in docdir.glob("tasks/*/task.json"):
        if not (task.parent/"response.json").exists():
            write(task.parent/"superseded.json",{"reason":"document_rebuild"})
    config={"configurable":{"thread_id":document_id}}
    with SqliteSaver.from_conn_string(str(docdir/"workflow.sqlite3")) as saver:
        graph=document_graph(saver)
        snapshot=graph.get_state(config)
        if not snapshot.values:raise ValueError("尚未启动文件任务")
        graph.update_state(config,{"page_cursor":meta["page_count"],"phase":"rebuild","status":"running",
                            "repairs":0,"human_decision":"","task_id":""},as_node="advance_page")
    result=run_document({"docdir":str(docdir)})
    refresh(folder)
    return result


def review(folder, document_id, decision, reviewer, all_pages, notes):
    folder=Path(folder);docdir=relative_path(folder/"documents",document_id)
    if not (docdir/"evaluation.json").exists():raise ValueError("尚未完成自动评估")
    status=read(docdir/"status.json")
    if not any(p.get("kind")=="human_review" for p in status.get("pauses",[])):
        raise ValueError("当前尚未到达人工验收节点")
    if not all_pages:raise ValueError("必须明确确认已经逐页人工检查")
    if not reviewer.strip():raise ValueError("必须记录实际人工验收者")
    if decision not in {"approve","reject"}:raise ValueError("验收结论无效")
    meta=read(docdir/"document.json")
    if digest(Path(meta["source_path"]).read_bytes())!=meta["source_hash"]:raise ValueError("来源文件已改变")
    if decision=="approve" and not read(docdir/"evaluation.json")["automatic_pass"]:
        raise ValueError("存在未解决的硬性检查问题，不能批准")
    write(docdir/"human-review.json",{"decision":decision,"reviewer":reviewer,"all_pages":True,"notes":notes,
             "package_digest":tree_digest(docdir/"package"),"source_hash":read(docdir/"document.json")["source_hash"],
             "at":datetime.now(timezone(timedelta(hours=8))).isoformat()})
    return run_batch(folder)
