"""One local grouping repair, preserving accepted resource bytes when possible."""
import argparse
import copy
import shutil
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from .store import read, write, sha, read_blocks, put_blocks, asset_bytes
from .layout import extract, render_group
from .visual_layer import isolated_fingerprint
from .workflow import initialize, build_graph, package_hash, report


FIELDS = {"block_id", "kind", "role", "page", "bbox", "order", "text", "related_ids", "regions", "member_ids",
          "review_status", "source_overlay", "table", "structured_verified", "extraction", "atom_ids"}


def repair_document(old, new):
    old, new = Path(old), Path(new)
    if (new/"status.json").exists(): return read(new/"status.json")
    job = read(new/"job.json")
    old_manifest = read(old/"candidate/manifest.json")
    if job["source_hash"] != old_manifest["source_hash"] or sha(Path(job["source_path"]).read_bytes()) != job["source_hash"]:
        raise ValueError("Grouping repair source changed")
    repair_round = old_manifest.get("grouping_repair_round", 0)+1
    if repair_round > 2: raise ValueError("Two automatic grouping repair rounds exhausted")
    old_blocks = {b["block_id"]: b for b in read_blocks(old/"candidate")}
    model = read(old/"work/docling.json")
    (new/"work").mkdir(exist_ok=True)
    write(new/"work/docling.json", model)
    for name in ("docling-provenance.json", "docling-timing.json"):
        if (old/"work"/name).exists(): shutil.copyfile(old/"work"/name,new/"work"/name)
    for p in (old/"work/pages").glob("*.json"):
        dest = new/"work/pages"/p.name; dest.parent.mkdir(exist_ok=True); shutil.copyfile(p, dest)
    pages, blocks, issues = [], [], []
    for n in range(1, len(old_manifest["pages"])+1):
        page = extract(job["source_path"], new/"work", n, job["source_hash"], model)
        write(new/"layout"/f"{n:04d}.json", page)
        issues.extend(page["coverage_issues"])
        compact = []
        for block in sorted(page["blocks"], key=lambda b: b["order"]):
            b = {k:v for k,v in block.items() if k in FIELDS}
            b["coordinate_space"] = "unrotated_pdf_points"
            if b["block_id"] not in old_blocks: raise ValueError("Grouping repair must retain stable block identities")
            if "asset" in old_blocks[b["block_id"]]:
                b["asset"] = copy.deepcopy(old_blocks[b["block_id"]]["asset"])
                if b["asset"].get("format") == "native_pdf_regions": b["asset"]["regions"] = b["regions"]
            compact.append(b)
        pages.append({"page": n, "rotation": page["original_rotation"], "blocks": compact})
        blocks.extend(compact)
    if set(old_blocks) != {b["block_id"] for b in blocks}: raise ValueError("Grouping repair dropped blocks")
    figures = {b["block_id"]: b for b in blocks if "asset" in b}
    changed = {key:b["regions"] for key,b in figures.items() if b["regions"] != old_blocks[key]["regions"]}
    visual = new/"work/visual-layer"
    visual.mkdir(exist_ok=True)
    source_record = read(old/"work/visual-layer/source-pixels.json")
    write(visual/"changed-regions.json", changed)
    if changed:
        delta = isolated_fingerprint(job["source_path"], visual/"changed-regions.json", visual/"changed-source-pixels.json")
        source_record["groups"].update(delta["groups"])
    write(visual/"source-pixels.json", source_record)
    write(visual/"regions.json", {k:b["regions"] for k,b in figures.items()})
    native = {}
    for key in changed:
        asset = figures[key]["asset"]
        if asset.get("format") == "native_pdf_regions": native.setdefault(asset["path"], {})[key] = figures[key]["regions"]
    fallback = {key for key in changed if figures[key]["asset"].get("format") != "native_pdf_regions"}
    for i,(ref,regions) in enumerate(native.items()):
        asset = next(b["asset"] for b in figures.values() if b["asset"]["path"] == ref)
        decoded = visual/f"container-{i}.pdf"
        decoded.write_bytes(asset_bytes(old/"candidate", asset))
        task = visual/f"container-{i}-regions.json"; write(task, regions)
        pixels = isolated_fingerprint(decoded, task, visual/f"container-{i}-pixels.json")
        fallback.update(key for key in regions if pixels["groups"][key] != source_record["groups"][key])
    package = new/"candidate"
    for key,b in figures.items():
        if key in fallback:
            b["asset"], metrics = render_group(job["source_path"], b, new/"work", package)
            write(new/"work/asset-metrics"/(key+".json"), metrics)
        else:
            src = old/"candidate"/b["asset"]["path"]
            if sha(src.read_bytes()) != b["asset"]["sha256"]: raise ValueError("Corrupted source asset during repair")
            dest = package/b["asset"]["path"]
            if not dest.exists(): dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(src,dest)
    packed_pages = []
    for p in pages:
        content = p.pop("blocks")
        packed_pages.append({**p, "object": put_blocks(package, content), "block_ids": [b["block_id"] for b in content]})
    manifest = {**old_manifest, "pages": packed_pages, "version": old_manifest["version"]+1,
                "previous_package_hash": package_hash(old/"candidate"), "grouping_repair_round": repair_round}
    write(package/"manifest.json", manifest)
    write(new/"lifecycle.json", read(old/"lifecycle.json"))
    selection = read(old/"resource-selection.json")
    native_count = sum(b["asset"].get("format") == "native_pdf_regions" for b in figures.values())
    selection.update(native_selected=native_count, raster_fallback=[k for k,b in figures.items() if b["asset"].get("format") != "native_pdf_regions"],
                     grouping_repair_changed_regions=len(changed), grouping_repair_new_fallbacks=sorted(fallback),
                     resource_bytes=sum({b["asset"]["path"]:b["asset"]["bytes"] for b in figures.values()}.values()))
    write(new/"resource-selection.json", selection)
    write(new/"grouping-repair.json", {"source_document": str(old.resolve()), "changed_regions": sorted(changed),
                                      "fallback_after_expansion": sorted(fallback), "source_unchanged": True,
                                      "all_groups_semantically_accepted": False})
    write(new/"automatic-checks.json", {"issues": issues, "block_roundtrip": True, "quality_accepted": False, "block_count": len(blocks)})
    task = copy.deepcopy(read(old/"review-task.json"))
    task["package_hash"] = package_hash(package)
    task.pop("task_id", None); task["task_id"] = sha(task)
    write(new/"review-task.json", task)
    with SqliteSaver.from_conn_string(str(new/"workflow.sqlite3")) as saver:
        graph = build_graph(saver)
        config = {"configurable": {"thread_id": job["document_id"]}}
        graph.update_state(config, {"job": str((new/"job.json").resolve()), "cursor": len(pages), "page_count": len(pages),
                                   "status": "needs_review", "task_id": task["task_id"]}, as_node="pack")
        graph.invoke(None, config)
    result = {"document_id": job["document_id"], "status": "needs_review", "pages": len(pages), "repair_round": repair_round}
    write(new/"status.json", result)
    return result


def repair_batch(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    original = read(source/"batch.json")
    metadata = {}
    for p in original["jobs"]:
        job = read(p)
        metadata[job["document_id"]] = {k:job[k] for k in ("published_at","date_source","primary_company","latest_earnings","acl") if k in job}
    initialize(Path(__file__).resolve().parents[2], original["source_manifest"], output, original["as_of"], "docling", metadata)
    # Preserve independent backup files in this experiment for straightforward accounting.
    (output/"backups").mkdir(exist_ok=True)
    for p in (source/"backups").glob("*.pdf"):
        dest=output/"backups"/p.name
        if not dest.exists(): shutil.copyfile(p,dest)
        if sha(dest.read_bytes()) != p.stem: raise ValueError("Revision backup hash mismatch")
    for p in read(output/"batch.json")["jobs"]:
        job=read(p);doc=job["document_id"]
        print("REPAIR",doc,flush=True)
        repair_document(source/"documents"/doc, Path(job["folder"]))
    for name in ("development-spotchecks.json",):
        if (source/name).exists():shutil.copyfile(source/name,output/name)
    return report(output)


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("source");parser.add_argument("output")
    args=parser.parse_args();result=repair_batch(args.source,args.output)
    print({"package_bytes":result["package_bytes"],"saving":result["candidate_saving_ratio"]})
