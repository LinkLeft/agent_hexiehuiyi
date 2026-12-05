"""Explicit source-reviewed group expansion, after automatic grouping is exhausted.

No model guessing, text edits, or original deletion. Expanded native crops must
match the original at all audited resolutions before a candidate is emitted.
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import fitz
import zstandard as zstd

from .store import read, write, sha, put_blocks, asset_bytes, size, cross_page_owners
from .workflow import package_hash, report
from .visual_layer import isolated_fingerprint
from ..conversion.extract import extract_page


def raw_blocks(package):
    manifest = read(Path(package)/"manifest.json")
    blocks = []
    for page in manifest["pages"]:
        raw = (Path(package)/page["object"]["path"]).read_bytes()
        if sha(raw) != page["object"]["sha256"]:
            raise ValueError("Block object changed")
        blocks.extend(json.loads(zstd.ZstdDecompressor().decompress(raw)))
    return manifest, blocks


def native_member_bounds(source, source_hash, blocks, ids, work):
    """Bounds of all native text atoms, never a guessed partial sentence crop."""
    by_id={b['block_id']:b for b in blocks};pages={};result={}
    Path(work).mkdir(parents=True,exist_ok=True)
    for key in ids:
        b=by_id[key]
        if b.get('kind')!='text' or not b.get('atom_ids') or b.get('extraction')=='ocr_candidate':
            raise ValueError('Native bounds require a native text member')
        n=b['page']
        if n not in pages:
            page=extract_page(source,work,n,source_hash,force=True)
            pages[n]={a['id']:a for a in page['atoms']}
        atoms=[pages[n][aid] for aid in b['atom_ids']]
        # Match the unnormalised native extraction, including reversible overprint.
        from .overprint import restore_text
        if ''.join(a['text']+' ' for a in atoms)!=restore_text(b):
            raise ValueError('Native atom identity/text does not match member')
        rect=fitz.Rect(atoms[0]['bbox'])
        for a in atoms[1:]:rect|=fitz.Rect(a['bbox'])
        result[key]=list(rect)
    return result


def expand(blocks, corrections, page_bounds, member_bounds=None, separate_members=None, context_regions=None):
    result = copy.deepcopy(blocks)
    member_bounds=member_bounds or {}
    separate_members = separate_members or {}
    context_regions = context_regions or {}
    if set(context_regions) - set(corrections):
        raise ValueError('Context regions require a corresponding group correction')
    if set(separate_members) - set(corrections):
        raise ValueError('Separate regions require a corresponding group correction')
    for key, ids in separate_members.items():
        if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids) or set(ids) - set(corrections[key]):
            raise ValueError('Separate regions must name explicitly added members')
    if set(member_bounds)-{key for ids in corrections.values() for key in ids}:
        raise ValueError('Native bounds apply only to specified additional members')
    indexed = {b["block_id"]: b for b in result}
    for key, additional in corrections.items():
        group = indexed[key]
        if group.get("asset", {}).get("format") != "native_pdf_regions":
            raise ValueError("Manual expansion currently requires a native PDF container")
        if not additional or key in additional:
            raise ValueError("Specify nonempty additional member IDs")
        boxes = {}
        separate = []
        for region in group["regions"]:
            boxes.setdefault(region["page"], []).append(region["bbox"])
        for member_id in additional:
            member = indexed[member_id]  # Unknown identities must fail closed.
            region=member_bounds.get(member_id,member['bbox'])
            if member_id in member_bounds and not (fitz.Rect(member['bbox'])+(-.1,-.1,.1,.1)).contains(fitz.Rect(region)):
                raise ValueError('Refined native bounds escape member region')
            if member_id in separate_members.get(key, []):
                bounds = fitz.Rect(page_bounds[member['page']])
                rect = fitz.Rect(region)
                if rect.is_empty or not bounds.contains(rect):
                    raise ValueError('Separate member outside original page')
                separate.append({'page': member['page'], 'bbox': list((rect + (-2,-2,2,2)) & bounds)})
            else:
                boxes.setdefault(member["page"], []).append(region)
        regions = []
        for page, items in sorted(boxes.items()):
            bounds = fitz.Rect(page_bounds[page])
            merged = fitz.Rect(items[0])
            for item in items[1:]:
                if not bounds.contains(fitz.Rect(item)):
                    raise ValueError("Member outside original page")
                merged |= fitz.Rect(item)
            if not bounds.contains(merged):
                raise ValueError("Region outside original page")
            merged = (merged + (-2, -2, 2, 2)) & bounds
            regions.append({"page":page,"bbox":list(merged)})
        # Distant notes on the same page stay separate. read_figure labels each
        # source region instead of implying that the gap was continuous.
        regions.extend(separate)
        # Explicit source-reviewed snippets can supply a title when its parser
        # block also contains unrelated columns. Do not shrink that block or
        # imply that its entire text is represented by the snippet.
        for context in context_regions.get(key, []):
            if not context.get('source_text') or not context.get('purpose'):
                raise ValueError('Context region requires source text and purpose')
            page = context['page']; bounds = fitz.Rect(page_bounds[page]); rect = fitz.Rect(context['bbox'])
            if rect.is_empty or not bounds.contains(rect):
                raise ValueError('Context region outside original page')
            regions.append({'page': page, 'bbox': list((rect + (-2,-2,2,2)) & bounds)})
        group["regions"] = regions
        group["bbox"] = next(r["bbox"] for r in regions if r["page"] == group["page"])
        group["asset"]["regions"] = copy.deepcopy(regions)
        group["member_ids"] = sorted(set(group.get("member_ids", [key])) | set(additional))
        group["related_ids"] = sorted((set(group.get("related_ids", [])) | set(additional)) - {key})
    return result


def validate_context_regions(source, contexts):
    """A supplied snippet must match an actual native-text search rectangle."""
    if not contexts: return
    with fitz.open(source) as pdf:
        for entries in contexts.values():
            for entry in entries:
                page = pdf[entry['page']-1]; page.set_rotation(0)
                wanted = fitz.Rect(entry['bbox'])
                matches = page.search_for(entry['source_text'])
                if not any(max(abs(a-b) for a,b in zip(wanted, box)) < .01 for box in matches):
                    raise ValueError('Context region does not match source text geometry')


def reassign(blocks, replacements, page_bounds):
    """Replace reviewed ownership/regions without deleting a block or its text.

    Removing an association is allowed only if the member still has a visual
    owner. Geometry/pixels alone do not certify the human semantic judgment.
    """
    result = copy.deepcopy(blocks)
    indexed = {b['block_id']: b for b in result}
    removed = set()
    for key, change in replacements.items():
        if key not in indexed:
            raise ValueError('Unknown reassigned group')
        group = indexed[key]
        if change.get('previous_group_hash') != sha(group):
            raise ValueError('Stale group reassignment')
        if group.get('asset', {}).get('format') != 'native_pdf_regions' or not change.get('reason'):
            raise ValueError('Reassignment requires a native group and explicit reason')
        members, regions = change.get('member_ids'), change.get('regions')
        if (not isinstance(members, list) or any(not isinstance(m, str) for m in members)
                or len(set(members)) != len(members) or key not in members or set(members)-indexed.keys()):
            raise ValueError('Reassignment members must be unique existing IDs including the owner')
        if not isinstance(regions, list) or not regions:
            raise ValueError('Reassignment requires explicit source regions')
        for region in regions:
            if (set(region) != {'page', 'bbox'} or type(region['page']) is not int
                    or region['page'] not in page_bounds):
                raise ValueError('Invalid reassignment source page')
            box = fitz.Rect(region['bbox'])
            if box.is_empty or box.is_infinite or not fitz.Rect(page_bounds[region['page']]).contains(box):
                raise ValueError('Reassignment region outside original page')
        if not any(r['page'] == group['page'] for r in regions):
            raise ValueError('Reassignment must retain the owner source page')
        for member_id in members:
            if member_id == key: continue
            member = indexed[member_id]
            for part in member.get('regions') or [{'page':member['page'], 'bbox':member['bbox']}]:
                if not any(r['page'] == part['page'] and fitz.Rect(r['bbox']).contains(fitz.Rect(part['bbox'])) for r in regions):
                    raise ValueError('Reassignment clips a retained member')
        removed.update((set(group.get('member_ids', [])) | set(group.get('related_ids', []))) - set(members))
        group['member_ids'] = sorted(members)
        group['related_ids'] = sorted(set(members)-{key})
        group['regions'] = copy.deepcopy(regions)
        group['bbox'] = list(next(r['bbox'] for r in regions if r['page'] == group['page']))
        group['asset']['regions'] = copy.deepcopy(regions)
        if change.get('context_regions'):
            # A mixed native block can contain both a page logo and a figure
            # number. Preserve the block, and cite only the source-validated
            # snippet rather than claiming its entire text belongs to the plot.
            for snippet in change['context_regions']:
                if not snippet.get('source_text') or not snippet.get('purpose'):
                    raise ValueError('Reassignment snippet requires text and purpose')
                if not any(r['page']==snippet['page'] and fitz.Rect(r['bbox']).contains(fitz.Rect(snippet['bbox'])) for r in regions):
                    raise ValueError('Reassignment clips source snippet')
            group['context_snippets'] = copy.deepcopy(change['context_regions'])
    for member_id in removed:
        if not any(b.get('asset') and b['block_id'] != member_id and member_id in
                   (set(b.get('member_ids', [])) | set(b.get('related_ids', []))) for b in result):
            raise ValueError('Removed member has no remaining visual owner')
    # Reject newly edited ownership cycles: readers must not resolve A -> B -> A.
    for root in replacements:
        frontier = [root]; visited = set()
        while frontier:
            current = frontier.pop()
            if current in visited: continue
            visited.add(current)
            parent = indexed[current]
            children = (set(parent.get('member_ids', [])) | set(parent.get('related_ids', []))) - {current}
            for child in children:
                if child == root: raise ValueError('Cyclic group reassignment')
                if child in indexed and indexed[child].get('asset'): frontier.append(child)
    return result


def verify_pixels(source_pdf, old_package, blocks, changed_ids, work):
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    groups = {b["block_id"]:b for b in blocks if b["block_id"] in changed_ids}
    if not groups:
        return {"changed_regions":0,"all_pixel_exact":True}
    write(work/"regions.json", {key:b["regions"] for key,b in groups.items()})
    expected = isolated_fingerprint(source_pdf, work/"regions.json", work/"source-pixels.json")
    for key, b in groups.items():
        decoded = work/(key+".pdf")
        decoded.write_bytes(asset_bytes(old_package,b["asset"]))
        write(work/(key+"-regions.json"),{key:b["regions"]})
        actual = isolated_fingerprint(decoded,work/(key+"-regions.json"),work/(key+"-pixels.json"))
        if expected["groups"][key] != actual["groups"][key]:
            raise ValueError(f"Expanded group pixels changed: {key}; retain previous candidate and review")
    return {"changed_regions":len(groups),"all_pixel_exact":True,"dpi":[144,180,216]}


def audit_revision(document):
    document = Path(document)
    proof = read(document/"group-revision.json")
    old = Path(proof["source_document"])
    prior = read(old/"mechanical-audit.json")
    if package_hash(old/"candidate") != proof["source_package_hash"] or prior["package_sha256"] != proof["source_package_hash"] or not prior["mechanical_checks_passed"]:
        raise ValueError("Previous audit is not bound to source package")
    if sha(prior) != proof["previous_audit_sha256"] or package_hash(document/"candidate") != proof["package_hash"]:
        raise ValueError("Revision or audit changed")
    job = read(document/"job.json")
    if sha(Path(job["source_path"]).read_bytes()) != job["source_hash"]:
        raise ValueError("Original PDF changed")
    before, originals = raw_blocks(old/"candidate")
    after, candidates = raw_blocks(document/"candidate")
    with fitz.open(job["source_path"]) as pdf:
        bounds = {}
        for n,page in enumerate(pdf,1):
            page.set_rotation(0); bounds[n] = list(page.rect)
    refined=native_member_bounds(job['source_path'],job['source_hash'],originals,proof.get('native_bound_members',[]),document/'work/native-bound-audit')
    if refined!=proof.get('native_member_bounds',{}):raise ValueError('Native member bounds changed')
    validate_context_regions(job['source_path'], proof.get('context_regions', {}))
    replacements = proof.get('reassignments', {})
    validate_context_regions(job['source_path'], {k:v['context_regions'] for k,v in replacements.items() if v.get('context_regions')})
    if replacements and not before.get('page_context', {}).get('full_page_pixels_verified'):
        raise ValueError('Reassignment requires verified complete-page fallback')
    if set(replacements) & set(proof['corrections']):
        raise ValueError('Expansion and reassignment must target different groups')
    expected = expand(originals,proof["corrections"],bounds,refined,proof.get('separate_members'),proof.get('context_regions'))
    if reassign(expected,replacements,bounds) != candidates:
        raise ValueError("Revision changed content outside reviewed group associations")
    if [(p['page'],p['block_ids']) for p in before['pages']] != [(p['page'],p['block_ids']) for p in after['pages']]:
        raise ValueError("Revision changed page membership")
    if after.get('cross_page_owners', {}) != cross_page_owners(candidates):
        raise ValueError("Cross-page evidence index does not match actual groups")
    if after.get('page_context') != before.get('page_context'):
        raise ValueError("Group revision unexpectedly changed full-page evidence")
    seen = set()
    for b in candidates:
        if b.get("asset") and b["asset"]["path"] not in seen:
            asset_bytes(document/"candidate",b["asset"])
            seen.add(b["asset"]["path"])
    changed = set(proof['corrections']) | set(replacements)
    pixels = verify_pixels(job["source_path"], document/"candidate", candidates, changed, document/"work/group-revision-audit")
    result = {**prior,"package_sha256":proof["package_hash"],"package_bytes":size(document/"candidate"),
              "group_expansion_audit":pixels,"text_and_numbers_unchanged":True,
              "visual_verification_method":"unchanged groups inherit bound audit; modified regions freshly compared at 144/180/216 DPI",
              "quality_accepted":False}
    write(document/"mechanical-audit.json",result)
    return result


def build(source, destination, proposal):
    source,destination = Path(source).resolve(),Path(destination).resolve()
    if destination.exists():
        raise ValueError("Choose a new revision directory")
    if not proposal.get("reviewer") or not proposal.get("source_visual_examined"):
        raise ValueError("Explicit source-reviewed proposal required")
    batch = read(source/"batch.json"); jobs = []; records = []
    allowed = {read(p)["document_id"] for p in batch["jobs"]}
    if set(proposal["documents"])-allowed:
        raise ValueError("Unknown document in proposal")
    for old_path in batch["jobs"]:
        old = Path(old_path).parent; job = read(old_path)
        doc_id = job["document_id"]; new = destination/"documents"/doc_id
        package = new/"candidate"
        old_hash = package_hash(old/"candidate")
        instructions = proposal["documents"].get(doc_id)
        if instructions and (instructions["source_package_hash"] != old_hash or instructions["source_hash"] != job["source_hash"]):
            raise ValueError("Stale manual proposal")
        if sha(Path(job["source_path"]).read_bytes()) != job["source_hash"]:
            raise ValueError("Original PDF changed")
        corrections = instructions["groups"] if instructions else {}
        replacements = instructions.get('reassignments', {}) if instructions else {}
        validate_context_regions(job['source_path'], {k:v['context_regions'] for k,v in replacements.items() if v.get('context_regions')})
        if set(replacements) & set(corrections):
            raise ValueError('Expansion and reassignment must target different groups')
        changed = set(corrections) | set(replacements)
        manifest,blocks = raw_blocks(old/"candidate")
        if replacements and not manifest.get('page_context', {}).get('full_page_pixels_verified'):
            raise ValueError('Reassignment requires verified complete-page fallback')
        with fitz.open(job["source_path"]) as pdf:
            bounds = {}
            for n,page in enumerate(pdf,1):
                page.set_rotation(0); bounds[n] = list(page.rect)
        native_ids=instructions.get('native_bound_members',[]) if instructions else []
        refined=native_member_bounds(job['source_path'],job['source_hash'],blocks,native_ids,new/'work/native-bounds')
        separate = instructions.get('separate_members', {}) if instructions else {}
        contexts = instructions.get('context_regions', {}) if instructions else {}
        validate_context_regions(job['source_path'], contexts)
        revised = expand(blocks,corrections,bounds,refined,separate,contexts)
        revised = reassign(revised,replacements,bounds)
        verify_pixels(job["source_path"],old/"candidate",revised,changed,new/"work/group-revision-build")
        seen = set()
        for b in revised:
            if b.get("asset") and b["asset"]["path"] not in seen:
                asset_bytes(old/"candidate",b["asset"])
                dest = package/b["asset"]["path"];dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(old/"candidate"/b["asset"]["path"],dest);seen.add(b["asset"]["path"])
        indexed = {b["block_id"]:b for b in revised}
        cross_page = cross_page_owners(revised)
        if cross_page or 'cross_page_owners' in manifest:
            manifest['cross_page_owners'] = cross_page
        for page in manifest["pages"]:
            page["object"] = put_blocks(package,[indexed[key] for key in page["block_ids"]])
        if changed:
            manifest.update(version=manifest["version"]+1,previous_package_hash=old_hash,
                            manual_group_expansion={"reviewer":proposal["reviewer"],"groups":corrections,
                                                    "native_member_bounds":refined,
                                                    "separate_members":separate,
                                                    "context_regions":contexts,
                                                    "reassignments":replacements},status="needs_review")
        write(package/"manifest.json",manifest)
        job.update(folder=str(new),representation_revision=True,evidence_group_revision=True,full_context_revision=False)
        write(new/"job.json",job);jobs.append(str(new/"job.json"))
        if (old/"lifecycle.json").exists():shutil.copyfile(old/"lifecycle.json",new/"lifecycle.json")
        task = read(old/"review-task.json");task.pop("task_id",None);task["package_hash"] = package_hash(package)
        if corrections:task["required_checks"] = list(dict.fromkeys(task["required_checks"]+["manual_group_expansion_correct"]))
        if replacements:task["required_checks"] = list(dict.fromkeys(task["required_checks"]+["manual_group_reassignment_correct"]))
        task["task_id"] = sha(task);write(new/"review-task.json",task)
        write(new/"automatic-checks.json",{"issues":[],"text_roundtrip":True,"quality_accepted":False})
        write(new/"status.json",{"document_id":doc_id,"status":"needs_review","pages":len(manifest["pages"])})
        proof = {"source_document":str(old),"source_package_hash":old_hash,"package_hash":package_hash(package),
                 "previous_audit_sha256":sha(read(old/"mechanical-audit.json")),"corrections":corrections,
                 "native_bound_members":native_ids,"native_member_bounds":refined,"separate_members":separate,
                 "context_regions":contexts,
                 "reassignments":replacements,
                 "reviewer":proposal["reviewer"],"independent_human_accepted":False}
        write(new/"group-revision.json",proof)
        audit_revision(new)
        records.append({"document_id":doc_id,"changed_groups":sorted(changed),"package_bytes":size(package)})
        print(doc_id,len(changed),flush=True)
    write(destination/"batch.json",{**batch,"jobs":jobs,"previous_batch":str(source)})
    write(destination/"manual-group-proposal.json",proposal)
    write(destination/"group-revisions.json",records)
    return report(destination)


if __name__ == "__main__":
    p = argparse.ArgumentParser();p.add_argument("source");p.add_argument("destination");p.add_argument("proposal")
    a=p.parse_args();r=build(a.source,a.destination,read(a.proposal))
    print({k:v for k,v in r.items() if k!='documents'})
