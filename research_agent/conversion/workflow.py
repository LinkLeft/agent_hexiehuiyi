from pathlib import Path
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send, interrupt
from .schema import DocumentState, BlockPoolState
from .storage import read, write, digest, tree_digest
from .extract import preflight, extract_page, coverage, fallback_page
from .vision import ManualVision, apply_layout
from .render import process_block
from .evaluate import assemble, deterministic_checks, browser_checks, metrics, review_page

VISION = ManualVision()
create_task, get_response = VISION.submit, VISION.result


def page_graph():
    def extract(state):
        number=state["page_cursor"]+1
        page=extract_page(state["source_path"],state["docdir"],number,state["source_hash"])
        meta=read(Path(state["docdir"])/"document.json")
        if meta.get("text_layer_policy")=="raster_only":
            page=fallback_page(page);page["fallback_reason"]=meta.get("text_layer_warning","Untrusted text layer")
            write(Path(state["docdir"])/"pages"/f"{number:04d}.json",page)
        return {"page_number":number,"page_ref":f"pages/{number:04d}.json","status":"running"}

    def prepare_vision(state):
        page=read(Path(state["docdir"])/state["page_ref"])
        if state["page_number"] not in state["sample_pages"] and not coverage(page):
            return {"task_id":""}
        inputs={"pages":[state["page_number"]],"page_ref":state["page_ref"],
                "page_digest":digest(page),"source_preview":page["preview"],
                "blocks":[{k:b[k] for k in ("block_id","kind","role","bbox","order")} for b in page["blocks"]]}
        task_id=create_task(state["docdir"],"analyze_layout",state["source_hash"],inputs)
        return {"task_id":task_id,"status":"waiting_for_vision"}

    def await_vision(state):
        if state["task_id"]:
            response=get_response(state["docdir"],state["task_id"])
            if response is None:
                interrupt({"kind":"vision","task_id":state["task_id"],"document_id":state["document_id"]})
                response=get_response(state["docdir"],state["task_id"])
            if response is None: raise ValueError("恢复前必须导入对应识别结果")
            path=Path(state["docdir"])/state["page_ref"]
            page=apply_layout(read(path),response)
            write(path,page)
        return {"status":"running"}

    def check(state):
        path=Path(state["docdir"])/state["page_ref"];page=read(path)
        problems=coverage(page)
        if problems:
            page["coverage_repair_reason"]=problems
            page=fallback_page(page)
        write(path,page)
        if coverage(page):raise ValueError("整页回退后仍无法满足内容覆盖")
        page["processing_status"]="completed";write(path,page)
        write(Path(state["docdir"])/"progress.json",{"phase":"segment","completed_pages":state["page_number"],"total_pages":state["page_count"]})
        return {"status":"running"}

    builder=StateGraph(DocumentState)
    for name,node in (("extract",extract),("prepare_vision",prepare_vision),("await_vision",await_vision),("coverage",check)):
        builder.add_node(name,node)
    builder.add_edge(START,"extract");builder.add_edge("extract","prepare_vision")
    builder.add_edge("prepare_vision","await_vision");builder.add_edge("await_vision","coverage");builder.add_edge("coverage",END)
    return builder.compile()


def block_graph():
    def dispatch(state):return {}
    def fanout(state):return [Send("worker",job) for job in state["jobs"]]
    def worker(job):
        result=process_block(job)
        return {"results":{job["block_id"]:{"route":result["route"],"fingerprint":result["fingerprint"]}}}
    def join(state):
        expected={j["block_id"] for j in state["jobs"]}
        if not expected.issubset(state["results"]):raise ValueError("内容块未处理完整")
        write(Path(state["docdir"])/"block-results.json",state["results"])
        return {}
    builder=StateGraph(BlockPoolState)
    builder.add_node("dispatch",dispatch);builder.add_node("worker",worker);builder.add_node("join",join)
    builder.add_edge(START,"dispatch");builder.add_conditional_edges("dispatch",fanout,["worker"])
    builder.add_edge("worker","join");builder.add_edge("join",END)
    return builder.compile()


BLOCK_GRAPH=block_graph()


def materialize_blocks(state):
    docdir=Path(state["docdir"]);jobs=[]
    for path in sorted((docdir/"pages").glob("*.json")):
        page=read(path)
        for block in page["blocks"]:
            ref="blocks/"+block["block_id"]+".json"
            write(docdir/ref,block)
            jobs.append({"docdir":str(docdir),"source_path":state["source_path"],"source_hash":state["source_hash"],
                         "block_id":block["block_id"],"block_ref":ref})
    BLOCK_GRAPH.invoke({"docdir":str(docdir),"jobs":jobs,"results":{}},{"max_concurrency":4,"recursion_limit":100})
    return {"phase":"assemble","block_results_ref":"block-results.json"}


def assessment_graph():
    def deterministic(state):
        result=deterministic_checks(state["docdir"])
        write(Path(state["docdir"])/"evaluation.json",result)
        return {"evaluation_ref":"evaluation.json"}
    def browser(state):
        docdir=Path(state["docdir"]);result=read(docdir/"evaluation.json")
        try:result["browser"]=browser_checks(docdir)
        except Exception as exc:result["browser"]={"passed":False,"errors":[type(exc).__name__+": "+str(exc)[:400]],"pages":[]}
        result["automatic_pass"]=result["deterministic_pass"] and result["browser"]["passed"]
        write(docdir/"evaluation.json",result)
        write(docdir/"metrics.json",metrics(docdir))
        review_page(docdir)
        return {"output_digest":tree_digest(docdir/"package")}
    builder=StateGraph(DocumentState)
    builder.add_node("deterministic",deterministic);builder.add_node("browser",browser)
    builder.add_edge(START,"deterministic");builder.add_edge("deterministic","browser");builder.add_edge("browser",END)
    return builder.compile()


def document_graph(checkpointer):
    def inspect(state):
        docdir=Path(state["docdir"])
        info=preflight(state["source_path"],docdir)
        if info["source_hash"]!=state["source_hash"]:raise ValueError("输入文件哈希已改变")
        if any(not p["render_ok"] for p in info["pages"]):raise ValueError("来源存在无法渲染的页面")
        meta=read(docdir/"document.json");meta["page_count"]=info["page_count"];write(docdir/"document.json",meta)
        return {"page_count":info["page_count"],"page_cursor":0,"repairs":0,"status":"running","phase":"segment",
                "page_status_ref":"progress.json","layout_ref":"pages/"}
    def advance(state):return {"page_cursor":state["page_cursor"]+1}
    def page_route(state):return "segment_page" if state["page_cursor"]<state["page_count"] else "prepare_charts"
    def prepare_charts(state):
        docdir=Path(state["docdir"]);ids=[]
        for path in sorted((docdir/"pages").glob("*.json")):
            page=read(path)
            for b in page["blocks"]:
                if b["kind"]=="chart" and not b.get("chart") and not b.get("force_raster"):
                    inputs={"pages":[page["page"]],"block_id":b["block_id"],"bbox":b["bbox"],
                            "page_ref":path.relative_to(docdir).as_posix(),"source_preview":page["preview"],"block_digest":digest(b)}
                    ids.append(create_task(docdir,"interpret_chart",state["source_hash"],inputs))
        return {"chart_task_ids":ids,"status":"waiting_for_vision" if ids else "running","phase":"interpret_chart"}
    def await_charts(state):
        pending=[t for t in state["chart_task_ids"] if get_response(state["docdir"],t) is None]
        if pending:interrupt({"kind":"vision","task_ids":pending,"document_id":state["document_id"]})
        docdir=Path(state["docdir"])
        for task_id in state["chart_task_ids"]:
            response=get_response(docdir,task_id)
            if response is None:raise ValueError("图表任务尚未导入结果")
            task=read(docdir/"tasks"/task_id/"task.json")
            path=docdir/task["inputs"]["page_ref"];page=read(path)
            block=next(b for b in page["blocks"] if b["block_id"]==task["inputs"]["block_id"])
            if response["decision"] in {"fallback","needs_review"}:
                block["force_raster"]=True;block["vision_result"]=task_id
            else:
                if any(p["block_id"]!=block["block_id"] for p in response["patches"]):raise ValueError("图表任务不能修改其他块")
                page=apply_layout(page,{**response,"reading_order":None})
            write(path,page)
        return {"status":"running"}
    def assemble_node(state):return {"package_ref":"package/index.html","output_digest":assemble(state["docdir"])}
    def evaluate_route(state):
        result=read(Path(state["docdir"])/"evaluation.json")
        fixable=any(i.get("block_id") for i in result["issues"] if i["severity"]=="hard")
        return "repair" if fixable and state["repairs"]<2 else "prepare_review"
    def repair(state):
        docdir=Path(state["docdir"]);evaluation=read(docdir/"evaluation.json")
        ids={i["block_id"] for i in evaluation["issues"] if i.get("block_id") and i["severity"]=="hard"}
        # A failed block is rerendered conservatively; successful blocks retain their fingerprints.
        for path in (docdir/"pages").glob("*.json"):
            page=read(path)
            for block in page["blocks"]:
                if block["block_id"] in ids:
                    block["force_raster"]=True;block["repair_count"]=state["repairs"]+1
            write(path,page)
        return {"repairs":state["repairs"]+1,"status":"running"}
    def prepare_review(state):
        docdir=Path(state["docdir"])
        inputs={"pages":list(range(1,state["page_count"]+1)),"package_digest":state["output_digest"],
                "review_page":"review.html","source_previews":"previews/source-*.png",
                "rendered_previews":"previews/browser/*.png","evaluation_ref":"evaluation.json"}
        task_id=create_task(docdir,"review_conversion",state["source_hash"],inputs)
        return {"task_id":task_id,"status":"waiting_for_vision","phase":"review_conversion"}
    def await_review(state):
        response=get_response(state["docdir"],state["task_id"])
        if response is None:
            interrupt({"kind":"vision","task_id":state["task_id"],"document_id":state["document_id"]})
            response=get_response(state["docdir"],state["task_id"])
        if response is None:raise ValueError("缺少独立视觉评估结果")
        if tree_digest(Path(state["docdir"])/"package")!=state["output_digest"]:
            raise ValueError("产物已发生变化，需要重新生成评估任务")
        write(Path(state["docdir"])/"vision-review.json",response)
        return {"status":"needs_review","phase":"human_review"}
    def vision_route(state):
        response=read(Path(state["docdir"])/"vision-review.json")
        return "vision_repair" if response["decision"] in {"revise","fallback"} and state["repairs"]<2 else "human_gate"
    def vision_repair(state):
        docdir=Path(state["docdir"]);response=read(docdir/"vision-review.json")
        ids={i["block_id"] for i in response["issues"] if i.get("block_id")}
        for path in (docdir/"pages").glob("*.json"):
            page=read(path)
            if response["patches"]:
                local={**response,"patches":[p for p in response["patches"] if p["block_id"] in {b["block_id"] for b in page["blocks"]}],"reading_order":None,"decision":"revise"}
                page=apply_layout(page,local)
            for b in page["blocks"]:
                if b["block_id"] in ids: b["force_raster"]=True;b["repair_count"]=state["repairs"]+1
            write(path,page)
        return {"repairs":state["repairs"]+1,"status":"running"}
    def human_gate(state):
        docdir=Path(state["docdir"])
        decision_path=docdir/"human-review.json"
        if not decision_path.exists():
            interrupt({"kind":"human_review","document_id":state["document_id"],"review_page":str(docdir/"review.html")})
        if not decision_path.exists():raise ValueError("缺少人工验收记录")
        decision=read(decision_path)
        if decision["package_digest"]!=tree_digest(docdir/"package"):raise ValueError("人工验收对应的产物版本已过期")
        if decision["decision"]=="approve" and not read(docdir/"evaluation.json")["automatic_pass"]:
            raise ValueError("硬性检查未通过，不能批准")
        return {"human_decision":decision["decision"],"status":"completed" if decision["decision"]=="approve" else "needs_review"}
    def export(state):
        docdir=Path(state["docdir"])
        write(docdir/"metrics.json",metrics(docdir,state.get("human_decision")=="approve"))
        return {"phase":"finished"}
    builder=StateGraph(DocumentState)
    for name,node in (("preflight",inspect),("segment_page",page_graph()),("advance_page",advance),
         ("prepare_charts",prepare_charts),("await_charts",await_charts),
         ("process_blocks",materialize_blocks),("assemble",assemble_node),("evaluate",assessment_graph()),
         ("repair",repair),("prepare_review",prepare_review),("await_review",await_review),
         ("vision_repair",vision_repair),("human_gate",human_gate),("export",export)):
        builder.add_node(name,node)
    builder.add_edge(START,"preflight");builder.add_edge("preflight","segment_page")
    builder.add_edge("segment_page","advance_page")
    builder.add_conditional_edges("advance_page",page_route,["segment_page","prepare_charts"])
    builder.add_edge("prepare_charts","await_charts");builder.add_edge("await_charts","process_blocks")
    builder.add_edge("process_blocks","assemble");builder.add_edge("assemble","evaluate")
    builder.add_conditional_edges("evaluate",evaluate_route,["repair","prepare_review"])
    builder.add_edge("repair","process_blocks");builder.add_edge("prepare_review","await_review")
    builder.add_conditional_edges("await_review",vision_route,["vision_repair","human_gate"])
    builder.add_edge("vision_repair","process_blocks");builder.add_edge("human_gate","export");builder.add_edge("export",END)
    return builder.compile(checkpointer=checkpointer)
