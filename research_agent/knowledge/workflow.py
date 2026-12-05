import copy
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

import fitz
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import interrupt, Command

from .store import read, write, sha, size, put_blocks, read_blocks, get_document_manifest, cross_page_owners
from .lifecycle import classify, validate_retention
from .layout import extract, render_group, docling_layout, apply_group_review
from ..conversion.extract import PDF_LOCK
BLOCK_GATE = threading.BoundedSemaphore(4)


class State(TypedDict, total=False):
    job: str
    cursor: int
    page_count: int
    status: str
    task_id: str


def initialize(root, manifest, output, as_of, parser="native", metadata=None, *, summary=False, layout_rules=()):
    root, output = Path(root), Path(output).resolve()
    inputs = read(manifest)
    metadata = metadata or {}
    jobs = []
    seen = set()
    for row in inputs.get("downloads", inputs.get("documents", [])):
        source = Path(row["path"])
        source = source if source.is_absolute() else root/source
        raw = source.read_bytes()
        digest = sha(raw)
        if row.get("sha256") and row["sha256"] != digest:
            raise ValueError("Input hash mismatch")
        if digest in seen:
            continue
        seen.add(digest)
        doc_id = digest[:20]
        folder = output/"documents"/doc_id
        overrides = metadata.get(doc_id, {})
        allowed = {"published_at", "date_source", "date_conflict", "primary_company", "latest_earnings", "acl"}
        if set(overrides)-allowed:
            raise ValueError("Metadata may only override date/company/ACL fields")
        acl = overrides.get("acl", ["local-owner"])
        if not isinstance(acl, list) or not acl or any(not isinstance(x, str) or not x for x in acl):
            raise ValueError("ACL must contain explicit principal names")
        job = {"document_id": doc_id, "source_hash": digest, "source_path": str(source.resolve()),
               "original_bytes": len(raw), "title": row.get("name", source.name),
               "source": row.get("source", "local"), "as_of": as_of, "parser": parser,
               "ingested_at": inputs.get("date", as_of), "published_at": row.get("published_at"),
               "date_source": "input_published_at" if row.get("published_at") else "ingestion_fallback",
               "source_post_time": row.get("source_date"), "acl": ["local-owner"],
               **overrides, "folder": str(folder)}
        if layout_rules:
            job["layout_rules"] = sorted(layout_rules)
        if summary:
            job["summary"] = True
        if (folder/"job.json").exists():
            if read(folder/"job.json") != job:
                raise ValueError("Run configuration changed; use a new output directory")
        else:
            write(folder/"job.json", job)
        jobs.append(str(folder/"job.json"))
    if not jobs:
        raise ValueError("Empty manifest")
    write(output/"batch.json", {"jobs": jobs, "as_of": as_of, "file_concurrency": 2,
                               "block_concurrency": 4, "source_manifest": str(Path(manifest).resolve())})
    return output


def build_graph(saver):
    def prepare(state):
        job = read(state["job"])
        folder = Path(job["folder"])
        (folder/"work").mkdir(exist_ok=True)
        raw = Path(job["source_path"]).read_bytes()
        if sha(raw) != job["source_hash"]:
            raise ValueError("Source changed")
        backup = folder.parent.parent/"backups"/(job["source_hash"]+".pdf")
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            backup.write_bytes(raw)
        if sha(backup.read_bytes()) != job["source_hash"]:
            raise ValueError("Backup verification failed")
        with PDF_LOCK, fitz.open(stream=raw, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ValueError("Encrypted document requires authorized password")
            count = len(pdf)
            if count == 0:
                raise ValueError("Empty PDF")
        if job["parser"] == "docling" and not (folder/"work/docling.json").exists():
            docling_layout(job["source_path"], folder/"work")
        write(folder/"lifecycle.json", classify(job, job["as_of"]))
        return {"cursor": 0, "page_count": count, "status": "running"}

    def page_node(state):
        job = read(state["job"])
        folder = Path(job["folder"])
        number = state["cursor"]+1
        pagepath = folder/"layout"/f"{number:04d}.json"
        if not pagepath.exists():
            model = read(folder/"work/docling.json") if job["parser"] == "docling" else None
            page = extract(job["source_path"], folder/"work", number, job["source_hash"], model, job.get("layout_rules", ()))
            corrections = folder/"group-corrections.json"
            if corrections.exists():
                payload = read(corrections)
                if payload["source_hash"] != job["source_hash"]:
                    raise ValueError("Correction source mismatch")
                page = apply_group_review(page, payload.get("pages", {}).get(str(number), []))
            write(pagepath, page)
        return {"cursor": number}

    def pack(state):
        job = read(state["job"])
        folder = Path(job["folder"])
        package = folder/"candidate"
        pages, figures, issues, exclusions = [], [], [], []
        for path in sorted((folder/"layout").glob("*.json")):
            page = read(path)
            issues.extend(page["coverage_issues"])
            exclusions.extend(page.get("layout_exclusions", []))
            compact = []
            def convert(block):
                fingerprint = sha({"block": block, "source": job["source_hash"], "pipeline": "ai-package-v2"})
                cached = folder/"work/block-results"/(block["block_id"]+".json")
                if cached.exists():
                    previous = read(cached)
                    if previous["fingerprint"] == fingerprint:
                        b = previous["block"]
                        if "asset" not in b or (package/b["asset"]["path"]).exists():
                            return b
                b = {k: v for k, v in block.items() if k in {"block_id", "kind", "role", "page", "bbox", "order", "text", "related_ids", "regions", "member_ids", "review_status", "source_overlay", "table", "structured_verified", "extraction", "atom_ids"}}
                b["coordinate_space"] = "unrotated_pdf_points"
                if block["kind"] != "text" and not block.get("structured_verified"):
                    asset, metrics = render_group(job["source_path"], block, folder/"work", package)
                    b["asset"] = asset
                    write(folder/"work/asset-metrics"/(block["block_id"]+".json"), metrics)
                write(cached, {"fingerprint": fingerprint, "block": b})
                return b
            def bounded_convert(block):
                with BLOCK_GATE:
                    return convert(block)
            with ThreadPoolExecutor(max_workers=4) as pool:
                compact = list(pool.map(bounded_convert, sorted(page["blocks"], key=lambda b: b["order"])))
            figures.extend(b["block_id"] for b in compact if "asset" in b)
            pages.append({"page": page["page"], "rotation": page["original_rotation"],
                          "blocks": compact, "block_ids": [b["block_id"] for b in compact]})
        from .complete_resources import choose_complete_resources
        resource_audit = choose_complete_resources(job["source_path"], folder/"work", package,
                                                   [b for p in pages for b in p["blocks"]])
        write(folder/"resource-selection.json", resource_audit)
        cross_page = cross_page_owners([b for p in pages for b in p["blocks"]])
        referenced = {resource_audit["page_context"]["asset"]["path"]}
        for p in pages:
            compact = p.pop("blocks")
            p["object"] = put_blocks(package, compact)
            referenced.add(p["object"]["path"])
            referenced.update(b["asset"]["path"] for b in compact if "asset" in b)
        # Only remove unreferenced generated objects within this candidate. Source
        # PDFs, backups and comparison candidates stay in their separate folders.
        for obj in (package/"objects").glob("*"):
            if obj.is_file() and obj.relative_to(package).as_posix() not in referenced:
                obj.unlink()
        manifest = {"schema": "ai-document/1", "document_id": job["document_id"], "source_hash": job["source_hash"],
                    "title": job["title"], "original_bytes": job["original_bytes"], "acl": job["acl"],
                    "lifecycle": read(folder/"lifecycle.json"), "retention": "full", "version": 1,
                    "status": "needs_review", "pages": pages, "figure_ids": figures, "omissions": [],
                    "source_post_time": job.get("source_post_time"), "parser": job["parser"],
                    "resource_route": resource_audit["route"], "page_context": resource_audit["page_context"],
                    "cross_page_owners": cross_page}
        if exclusions:
            # Rule-based template exclusions with geometry; page renders mask them.
            manifest["layout_exclusions"] = exclusions
        write(package/"manifest.json", manifest)
        blocks = read_blocks(package)
        # Check round trips and ensure every original block has one stable identity.
        ids = [b["block_id"] for b in blocks]
        if len(ids) != len(set(ids)):
            issues.append({"code": "duplicate_block_id"})
        task = write_review_task(folder, job, figures)
        write(folder/"automatic-checks.json", {"issues": issues, "block_roundtrip": True,
                                              "quality_accepted": False, "block_count": len(ids)})
        return {"status": "needs_review", "task_id": task["task_id"]}

    def summary_node(state):
        job = read(state["job"])
        if not job.get("summary"):
            return {}
        from .summary import apply_summary, summary_task, validate_summary_response
        folder = Path(job["folder"])
        package = folder/"candidate"
        manifest = read(package/"manifest.json")
        applied = manifest.get("summary", {}).get("task_id")
        if applied and (folder/"summary-task.json").exists() and read(folder/"summary-task.json")["task_id"] == applied:
            return {}  # Re-execution after the summary was already written.
        task = summary_task(folder, job)
        response_path = folder/"summary-response.json"
        if not response_path.exists():
            interrupt({"kind": "summary", "task_id": task["task_id"], "task_path": str(folder/"summary-task.json")})
        if not response_path.exists():
            raise ValueError("Import the summary response before resume")
        response = read(response_path)
        validate_summary_response(folder, task, response)
        apply_summary(folder, task, response)
        review = write_review_task(folder, job, read(package/"manifest.json")["figure_ids"])
        return {"status": "needs_review", "task_id": review["task_id"]}

    def review_node(state):
        job = read(state["job"])
        folder = Path(job["folder"])
        task = read(folder/"review-task.json")
        response = folder/"review-response.json"
        if not response.exists():
            interrupt({"task_id": task["task_id"], "task_path": str(folder/"review-task.json"), "kind": "human_review"})
        if not response.exists():
            raise ValueError("Import review before resume")
        review = read(response)
        validate_review(folder, review)
        write(folder/"accepted.json", {"package_hash": package_hash(folder/"candidate"),
                                       "review": review, "replacement_eligible": size(folder/"candidate") < job["original_bytes"]})
        return {"status": "completed"}

    graph = StateGraph(State)
    for name, fn in (("prepare", prepare), ("page", page_node), ("pack", pack), ("summary", summary_node), ("review", review_node)):
        graph.add_node(name, fn)
    graph.add_edge(START, "prepare")
    graph.add_edge("prepare", "page")
    graph.add_conditional_edges("page", lambda s: "page" if s["cursor"] < s["page_count"] else "pack")
    graph.add_edge("pack", "summary")
    graph.add_edge("summary", "review")
    graph.add_edge("review", END)
    return graph.compile(checkpointer=saver)


def write_review_task(folder, job, figures):
    package = Path(folder)/"candidate"
    task = {"kind": "review_document", "source_hash": job["source_hash"],
            "package_hash": package_hash(package), "figure_ids": figures,
            "required_checks": ["all_content_covered", "key_data_exact", "figures_complete", "ocr_verified", "source_mapping_correct", "full_page_fallback_readable"],
            "reviewer": "", "checks": {}, "reviewed_figures": [], "issues": [],
            "ai_reading": {"total": 0, "correct": 0, "original_correct": 0, "critical_errors": None, "figure_regressions": None}}
    task["task_id"] = sha(task)
    write(Path(folder)/"review-task.json", task)
    return task


def package_hash(package):
    return sha({p.relative_to(package).as_posix(): sha(p.read_bytes()) for p in sorted(Path(package).rglob("*")) if p.is_file()})


def validate_review(folder, result):
    folder = Path(folder)
    task = read(folder/"review-task.json")
    for key in ("task_id", "source_hash", "package_hash"):
        if result.get(key) != task[key]:
            raise ValueError("Stale or unrelated review: "+key)
    if package_hash(folder/"candidate") != task["package_hash"]:
        raise ValueError("Candidate changed after review task")
    if not result.get("reviewer") or result.get("issues") or read(folder/"automatic-checks.json")["issues"]:
        raise ValueError("Unresolved review issues")
    if not all(result.get("checks", {}).get(k) is True for k in task["required_checks"]):
        raise ValueError("Missing required checks")
    if set(result.get("reviewed_figures", [])) != set(task["figure_ids"]):
        raise ValueError("All figure groups require review")
    from .reading_acceptance import validate_reading_bundle
    evidence = result.get("ai_reading", {}).get("evidence_bundle")
    if not evidence:
        raise ValueError("AI reading requires a bound evidence_bundle; summary scores are not evidence")
    evidence_path = Path(evidence)
    if not evidence_path.is_absolute():
        evidence_path = folder/evidence_path
    if result["ai_reading"].get("evidence_sha256") != sha(evidence_path.read_bytes()):
        raise ValueError("AI reading evidence bundle changed")
    metrics = validate_reading_bundle(evidence_path, folder/"candidate")
    if not metrics["passed"]:
        raise ValueError("AI reading gate failed: " + ", ".join(metrics["failures"]))


def pending_response(snapshot):
    kind = snapshot.interrupts[0].value.get("kind")
    return "summary-response.json" if kind == "summary" else "review-response.json"


def run_document(jobpath):
    job = read(jobpath)
    folder = Path(job["folder"])
    if job.get("representation_revision"):
        # Representation-only revisions already carry a bound review task. A
        # resume must never rebuild them through the older packaging pipeline.
        if (folder/"accepted.json").exists():
            if read(folder/"accepted.json")["package_hash"] != package_hash(folder/"candidate"):
                raise ValueError("Accepted representation changed")
            return {"document_id":job["document_id"],"status":"completed"}
        return read(folder/"status.json")
    config = {"configurable": {"thread_id": job["document_id"]}, "recursion_limit": 10000}
    try:
        with SqliteSaver.from_conn_string(str(folder/"workflow.sqlite3")) as saver:
            graph = build_graph(saver)
            snap = graph.get_state(config)
            if snap.interrupts and not (folder/pending_response(snap)).exists():
                state = snap.values
            else:
                initial = Command(resume=True) if snap.interrupts else (None if snap.values else {"job": jobpath})
                state = graph.invoke(initial, config)
            latest = graph.get_state(config)
            status = state.get("status")
            if latest.interrupts and pending_response(latest) == "summary-response.json":
                status = "waiting_for_summary"
            result = {"document_id": job["document_id"], "status": status, "pages": state.get("cursor", 0)}
    except Exception as exc:
        import traceback
        (folder/"error.log").write_text(traceback.format_exc(), encoding="utf-8")
        result = {"document_id": job["document_id"], "status": "failed", "error": repr(exc)}
    write(folder/"status.json", result)
    return result


def run_batch(output):
    output = Path(output)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_document, read(output/"batch.json")["jobs"]))
    return report(output, results)


def report(output, results=None):
    output = Path(output)
    records = []
    external_backups = set()
    for jobpath in read(output/"batch.json")["jobs"]:
        job = read(jobpath)
        if job.get("backup_reference"):
            backup = Path(job["backup_reference"]).resolve()
            if not backup.is_file():
                raise ValueError("Referenced original backup is missing")
            if not backup.is_relative_to(output.resolve()):
                external_backups.add(backup)
        folder = Path(job["folder"])
        records.append({"document_id": job["document_id"], "title": job["title"], "original_bytes": job["original_bytes"],
                        "package_bytes": size(folder/"candidate"), "work_bytes": size(folder/"work")+size(folder/"layout"),
                        "status": read(folder/"status.json") if (folder/"status.json").exists() else {"status": "pending"}})
    original = sum(r["original_bytes"] for r in records)
    packed = sum(r["package_bytes"] for r in records)
    complete = all((output/"documents"/r["document_id"]/"candidate/manifest.json").exists() for r in records)
    summary = {"documents": records, "original_bytes": original, "package_bytes": packed,
               "complete_candidates": complete, "candidate_saving_ratio": 1-packed/original if complete else None,
               "storage_target_met": complete and packed <= .9*original,
               "backup_bytes": size(output/"backups"), "total_experiment_bytes": size(output),
               "external_referenced_backup_bytes": sum(p.stat().st_size for p in external_backups),
               "external_referenced_backups": sorted(str(p) for p in external_backups),
               "actual_reclaimed_bytes": 0, "quality_accepted": all(r["status"]["status"] == "completed" for r in records)}
    write(output/"report.json", summary)
    lines = ["# AI 文档包本地运行报告", "", "候选体积不等于验收通过；原件已备份，实际回收 0 字节。", "",
             "|报告|原 PDF 字节|AI 包字节|状态|", "|---|---:|---:|---|"]
    lines += [f'|{r["title"]}|{r["original_bytes"]}|{r["package_bytes"]}|{r["status"]["status"]}|' for r in records]
    lines += ["", f"原件合计 {original:,} B；候选包 {packed:,} B。", "",
              f"本批次目录内备份 {summary['backup_bytes']:,} B；另引用仍保留在此前批次的备份 {summary['external_referenced_backup_bytes']:,} B。两者均不计入候选包，但属于实验保留成本。", "",
              "详细收益、备份及工作目录口径见 report.json。"]
    (output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def migrate(package, destination, proposal, as_of):
    package, destination = Path(package), Path(destination)
    if destination.exists():
        raise ValueError("Migration output must be a new version")
    manifest = get_document_manifest(package)
    acceptance = package.parent/"accepted.json"
    if not acceptance.exists() or read(acceptance)["package_hash"] != package_hash(package):
        raise ValueError("Full package must pass acceptance before semantic compression")
    if proposal["source_package_hash"] != package_hash(package):
        raise ValueError("Stale retention proposal")
    job = read(package.parent/"job.json")
    policy = classify(job, as_of)
    if policy["tier"] == "needs_review":
        raise ValueError("Resolve document date first")
    if manifest.get("retention") == policy["tier"]:
        raise ValueError("Do not summarize repeatedly within the same tier")
    blocks = read_blocks(package)
    keep = validate_retention(blocks, proposal, policy["tier"])
    if manifest.get("page_context") and len(keep) < len(blocks):
        raise ValueError("Full-page resources still contain omitted content; rebuild and verify retained resources before semantic migration")
    document = destination
    destination = document/"candidate"
    updated = copy.deepcopy(manifest)
    updated.update(version=manifest["version"]+1, retention=policy["tier"], lifecycle=policy,
                   previous_package_hash=package_hash(package), status="needs_review",
                   omissions=manifest.get("omissions", [])+proposal.get("omissions", []), pages=[])
    for p in manifest["pages"]:
        retained = [b for b in blocks if b["block_id"] in p["block_ids"] and b["block_id"] in keep]
        for block in retained:
            if "asset" in block:
                asset = block["asset"]
                target = destination/asset["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(package/asset["path"], target)
        updated["pages"].append({**p, "object": put_blocks(destination, retained), "block_ids": [b["block_id"] for b in retained]})
    updated["figure_ids"] = [x for x in manifest["figure_ids"] if x in keep]
    if manifest.get("summary"):
        from .summary import copy_summary_object
        updated["summary"] = copy_summary_object(package, destination, manifest["summary"])
    write(destination/"manifest.json", updated)
    write(document/"job.json", {**job, "folder": str(document.resolve()), "as_of": as_of, "migration": True})
    write(document/"retention-proposal.json", proposal)
    write(document/"automatic-checks.json", {"issues": [], "retention_mapping_valid": True, "quality_accepted": False})
    task = {"kind": "review_migration", "source_hash": manifest["source_hash"], "package_hash": package_hash(destination),
            "figure_ids": updated["figure_ids"], "reviewer": "", "reviewed_figures": [], "checks": {}, "issues": [],
            "required_checks": ["all_required_facts_retained", "key_data_exact", "figures_complete", "omissions_allowed", "source_mapping_correct"],
            "ai_reading": {"total": 0, "correct": 0, "original_correct": 0, "critical_errors": None, "figure_regressions": None}}
    task["task_id"] = sha(task)
    write(document/"review-task.json", task)
    write(document/"status.json", {"status": "needs_review", "migration": True})
    return {"candidate": str(destination), "bytes": size(destination), "accepted": False}


def revise_document(document, destination, corrections):
    """Fork a reviewed layout correction; old evidence and hashes remain untouched."""
    document, destination = Path(document), Path(destination).resolve()
    if destination.exists():
        raise ValueError("Revision requires a new document directory")
    job = read(document/"job.json")
    if corrections.get("source_hash") != job["source_hash"]:
        raise ValueError("Correction source mismatch")
    if not corrections.get("reviewer"):
        raise ValueError("Corrections must name the reviewer")
    round_number = job.get("repair_round", 0)+1
    if round_number > 2:
        raise ValueError("Two repair rounds exhausted; explicit manual redesign required")
    job.update(folder=str(destination), repair_round=round_number)
    write(destination/"job.json", job)
    for path in sorted((document/"layout").glob("*.json")):
        page = read(path)
        page = apply_group_review(page, corrections.get("pages", {}).get(str(page["page"]), []))
        write(destination/"layout"/path.name, page)
    if (document/"work/docling.json").exists():
        write(destination/"work/docling.json", read(document/"work/docling.json"))
    write(destination/"group-corrections.json", corrections)
    return run_document(str(destination/"job.json"))
