import hashlib
import copy
import json
import os
from pathlib import Path

import zstandard as zstd

# Report summary written by the dialogue GPT; stored ahead of the page blocks.
SUMMARY_ID = "doc-summary"


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha(value):
    return hashlib.sha256(value if isinstance(value, bytes) else encoded(value)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(encoded(value))
    os.replace(tmp, path)


def size(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def safe_path(root, relative):
    base = Path(root).resolve()
    path = (base / relative).resolve()
    def comparable(value):
        text = str(value)
        # Windows may add its extended-length prefix only to the longer child
        # path. Normalize equivalent spellings for containment, after resolving
        # symlinks; do not weaken traversal/reparse-point checks.
        if os.name == "nt":
            if text.startswith("\\\\?\\UNC\\"):
                text = "\\\\"+text[8:]
            elif text.startswith("\\\\?\\"):
                text = text[4:]
        return Path(text)
    if not comparable(path).is_relative_to(comparable(base)):
        raise ValueError(f"Reference escapes package: root={base!s}, resolved={path!s}, ref={relative!r}")
    return path


def put_object(root, data, suffix):
    ref = "objects/" + sha(data) + suffix
    path = safe_path(root, ref)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        import uuid
        temporary = path.with_name(path.name+"."+uuid.uuid4().hex+".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)
    elif path.read_bytes() != data:
        raise ValueError("Object integrity failure")
    return {"path": ref, "sha256": sha(data), "bytes": len(data)}


def put_blocks(root, blocks):
    raw = encoded(blocks)
    compressed = zstd.ZstdCompressor(level=9, write_checksum=True).compress(raw)
    assert zstd.ZstdDecompressor().decompress(compressed) == raw
    return put_object(root, compressed, ".json.zst")


def get_document_manifest(package):
    return read(Path(package) / "manifest.json")


def authorize(manifest, principal):
    if principal not in manifest["acl"]:
        raise PermissionError("Principal cannot read this document")


def asset_bytes(package, asset):
    raw = safe_path(package, asset["path"]).read_bytes()
    if sha(raw) != asset["sha256"]:
        raise ValueError("Corrupted figure")
    if asset.get("encoding") == "zstandard":
        raw = zstd.ZstdDecompressor().decompress(raw, max_output_size=256*1024*1024)
        if len(raw) != asset["uncompressed_bytes"] or sha(raw) != asset["uncompressed_sha256"]:
            raise ValueError("Corrupted decoded figure")
    return raw


def reading_links(blocks):
    """Derive evidence links, without editing stored text or certifying cell order.

    A table's text layer may be distributed over many native blocks. Membership
    means those fragments must be interpreted together with the table resource;
    the presence of all numeric literals does not establish row/column meaning.
    """
    by_id = {b["block_id"]: b for b in blocks}
    for group in blocks:
        if "asset" not in group:
            continue
        ids = {group["block_id"], *group.get("member_ids", []), *group.get("related_ids", [])}
        unverified_table = group.get("kind") == "table" and not (
            group.get("structured_verified") is True and group.get("table"))
        for key in ids:
            if key not in by_id:
                continue
            member = by_id[key]
            member["visual_evidence_ids"] = sorted(set(member.get("visual_evidence_ids", [])) | {group["block_id"]})
            if unverified_table:
                member["requires_vision"] = True
                member["table_structure_verified"] = False
                member["interpretation_notice"] = "Table text is not verified cell data; read the complete table to associate values, headers, units and periods."


def cross_page_owners(blocks):
    """Small inverse index for explicit groups spanning multiple page objects."""
    by_id = {b["block_id"]: b for b in blocks}
    owners = {}
    for group in blocks:
        if not group.get("asset"):
            continue
        for key in set(group.get("member_ids", [])) | set(group.get("related_ids", [])):
            if key not in by_id:
                raise ValueError("Evidence group references an absent member")
            if by_id[key]["page"] != group["page"]:
                owners.setdefault(key, set()).add(group["block_id"])
    return {key: sorted(ids) for key, ids in sorted(owners.items())}


class PageBlockReader:
    """One authorized request, one verified decode per needed page object.

    Cache raw objects, not decorated OCR/ownership views. Never share this cache
    across requests or principals. finish() detects manifest changes mid-read.
    """
    def __init__(self, package, principal="local-owner"):
        self.package=Path(package);self.principal=principal
        self.manifest=get_document_manifest(package);authorize(self.manifest,principal)
        self.manifest_digest=sha(self.manifest);self.cache={}
        self.stats={'page_objects_read':0,'compressed_bytes_read':0,'decoded_bytes':0,'page_cache_hits':0}

    def page(self,obj):
        key=(obj['path'],obj['sha256'])
        if key not in self.cache:
            raw=safe_path(self.package,obj['path']).read_bytes()
            if sha(raw)!=obj['sha256']:raise ValueError('Corrupted block object')
            decoded=zstd.ZstdDecompressor().decompress(raw,max_output_size=64*1024*1024)
            self.cache[key]=json.loads(decoded)
            self.stats['page_objects_read']+=1;self.stats['compressed_bytes_read']+=len(raw)
            self.stats['decoded_bytes']+=len(decoded)
        else:self.stats['page_cache_hits']+=1
        return copy.deepcopy(self.cache[key])

    def read(self,block_ids=None):
        return _read_blocks(self.manifest,block_ids,self.page)

    def finish(self):
        current=get_document_manifest(self.package);authorize(current,self.principal)
        if sha(current)!=self.manifest_digest:raise ValueError('Document manifest changed during read')


def read_blocks(package, block_ids=None, principal="local-owner"):
    reader=PageBlockReader(package,principal)
    result=reader.read(block_ids);reader.finish()
    return result


def read_summary(package, principal="local-owner"):
    """The report summary block, or None. It is a reading guide and carries no citable reference."""
    blocks = read_blocks(package, [SUMMARY_ID], principal)
    return blocks[0] if blocks and blocks[0].get("status") != "not_found" else None


def layout_masks(manifest, page_number, clip):
    """Template exclusions (e.g. a report sidebar) that intersect a rendered clip of one page."""
    import fitz
    clip = fitz.Rect(clip)
    return [e for e in manifest.get("layout_exclusions", [])
            if e.get("page") == page_number and not (fitz.Rect(e["region"]) & clip).is_empty]


def apply_layout_masks(image, masks, clip, scale):
    """White out excluded regions in a rendered clip while restoring the kept sub-regions."""
    import fitz
    from PIL import ImageDraw
    clip = fitz.Rect(clip)
    def pixels(r):
        return (round((r.x0-clip.x0)*scale), round((r.y0-clip.y0)*scale),
                round((r.x1-clip.x0)*scale), round((r.y1-clip.y0)*scale))
    original = image.copy()
    draw = ImageDraw.Draw(image)
    for mask in masks:
        area = fitz.Rect(mask["region"]) & clip
        if area.is_empty:
            continue
        draw.rectangle(pixels(area), fill="white")
        for kept in mask.get("kept_regions", []):
            box = (fitz.Rect(kept) + (-1, -1, 1, 1)) & clip
            if not box.is_empty:
                box = pixels(box)
                image.paste(original.crop(box), box[:2])
    return image


def page_context_block(manifest, page_number):
    """Explicit, citable full-page view; never included in ordinary block scans."""
    context=manifest.get('page_context')
    if not context or not context.get('full_page_pixels_verified'):
        raise ValueError('Package has no verified complete-page representation')
    # Full pages must not resurrect material deliberately removed by policy.
    # Until omissions have verified geometry, deny the entire fallback.
    if manifest.get('omissions'):
        raise ValueError('Full-page context disabled for packages with policy omissions')
    if type(page_number) is not int or page_number<1:
        raise ValueError('Page number must be a positive integer')
    page=next((p for p in context.get('pages',[]) if p['page']==page_number),None)
    if page is None:
        if context.get('coverage') == 'selected_pages':
            if any(p['page'] == page_number for p in manifest.get('pages', [])):
                raise ValueError('Complete-page evidence was not retained for this source page')
        raise ValueError('Page does not exist')
    if 180 not in context.get('verified_dpi',[]):
        raise ValueError('Page evidence requires verified 180 DPI rendering')
    region={'page':page_number,'bbox':page['bbox']}
    asset={**context['asset'],'format':'native_pdf_regions','regions':[region]}
    return {'block_id':f'@page:{page_number:06d}','page':page_number,'bbox':page['bbox'],
            'kind':'image','role':'explicit_page_context','text':'','requires_vision':True,
            'extraction':'verified_page_context','asset':asset,'regions':[region],
            'coordinate_space':'unrotated_pdf_points','original_rotation':page['rotation'],
            'review_status':'needs_review'}


def _read_blocks(manifest, block_ids, load_page):
    wanted = set(block_ids) if block_ids is not None else None
    virtual=[]
    for key in sorted(wanted or []):
        if key.startswith('@page:'):
            suffix=key[len('@page:'):]
            if len(suffix)!=6 or not suffix.isascii() or not suffix.isdigit() or int(suffix)<1:
                raise ValueError('Invalid explicit page evidence ID')
            virtual.append(page_context_block(manifest,int(suffix)))
    load_ids = set(wanted) if wanted is not None else None
    if load_ids is not None:
        frontier = set(load_ids)
        owners = manifest.get("cross_page_owners", {})
        while frontier:
            parents = {parent for key in frontier for parent in owners.get(key, [])}
            frontier = parents - load_ids
            load_ids.update(frontier)
    removed = {v["block_id"]: v for v in manifest.get("omissions", [])}
    output = virtual
    if wanted is not None and SUMMARY_ID in wanted and manifest.get("summary"):
        output = load_page(manifest["summary"]["object"]) + output
    for page in manifest["pages"]:
        if load_ids is not None and not load_ids.intersection(page["block_ids"]):
            continue
        obj = page["object"]
        blocks = load_page(obj)
        for block in blocks:
            if block.get("extraction") != "ocr_candidate":
                continue
            # Unchecked OCR is a retrieval hint, never a verified financial fact.
            # The stored candidate is retained for review; readers get a clearly
            # separated field and links to the covering visual evidence.
            block["ocr_candidate_text"] = block.get("text", "")
            block["text"] = ""
            block["requires_vision"] = True
            block["ocr_verified"] = False
            bounds = block.get("bbox")
            parents = []
            if bounds:
                x0,y0,x1,y1 = bounds
                area = max(1, (x1-x0)*(y1-y0))
                for other in blocks:
                    if "asset" not in other: continue
                    for r in other.get("regions", []):
                        a,b,c,d = r["bbox"]
                        intersection = max(0,min(c,x1)-max(a,x0))*max(0,min(d,y1)-max(b,y0))
                        if r["page"] == block["page"] and intersection/area >= .9:
                            parents.append(other["block_id"])
            # Explicit section membership wins over overlapping full-page
            # fallback geometry. This does not certify the OCR transcription.
            explicit = [other['block_id'] for other in blocks if other.get('asset')
                        and block['block_id'] in other.get('member_ids', [])]
            block["visual_evidence_ids"] = sorted(set(explicit or parents))
        output.extend(blocks)
    # Derive links after reading the necessary pages, not independently per page.
    reading_links(output)
    if wanted is not None:
        output = [b for b in output if b["block_id"] in wanted]
    if wanted is not None:
        found = {b["block_id"] for b in output}
        for key in sorted(wanted - found):
            output.append({"block_id": key, "status": "discarded_by_policy" if key in removed else "not_found",
                           "reason": removed.get(key, {}).get("reason")})
    return output


def evidence_closure(requested, resolve, limit=10000):
    """Follow explicit visual membership, including nested tables and their notes.

    Never infer adjacency here. Cycles are visited once and excessive expansion
    raises an error rather than silently returning incomplete evidence.
    """
    wanted = {b["block_id"] for b in requested}
    loaded = {b["block_id"]: b for b in requested}
    if len(loaded) > limit:
        raise ValueError("Requested evidence exceeds read limit")
    def fetch(linked):
        missing = linked-loaded.keys()
        if len(loaded)+len(missing) > limit:
            raise ValueError("Evidence group exceeds read limit; request an explicit larger scope")
        if not missing:
            return
        received = resolve(sorted(missing))
        found = {b["block_id"] for b in received}
        if found != missing:
            raise ValueError("Evidence resolver omitted a required member")
        loaded.update((b["block_id"],b) for b in received)

    # Find owners of the requested evidence first. While filling their contents,
    # do not hop from a shared note to every other table that uses that note.
    # Such lateral expansion can accidentally load an entire page/report.
    frontier = set(wanted); seen = set()
    while frontier:
        seen.update(frontier)
        linked = {k for key in frontier for k in loaded[key].get("visual_evidence_ids", [])}
        fetch(linked)
        frontier = linked-seen
    ancestor_resources = {key for key,b in loaded.items() if b.get("asset")}
    frontier = set(ancestor_resources); seen = set()
    while frontier:
        seen.update(frontier)
        linked = {k for key in frontier for k in [*loaded[key].get("member_ids", []), *loaded[key].get("related_ids", []), *loaded[key].get("context_ids", [])]}
        fetch(linked)
        frontier = {key for key in linked if loaded[key].get("asset")}-seen
    resources = {key for key,b in loaded.items() if b.get("asset")}
    primary = {key for key in ancestor_resources if not ((set(loaded[key].get("visual_evidence_ids", []))-{key}) & ancestor_resources)}
    return {"requested": requested,
            "related": [loaded[key] for key in sorted(loaded.keys()-wanted)],
            "visual_resources": sorted(resources),
            "primary_visual_resources": sorted(primary or resources),
            "unresolved_ids": sorted(key for key,b in loaded.items() if b.get("status") in {"not_found","discarded_by_policy"}),
            "requires_vision": any(b.get("requires_vision") or b.get("asset") for b in loaded.values()),
            "status": "evidence_only_not_an_answer"}


def read_evidence(package, block_ids, principal="local-owner"):
    """Read complete explicit group context; figures stay on demand."""
    reader=PageBlockReader(package,principal)
    result=evidence_closure(reader.read(block_ids),reader.read)
    reader.finish()
    from .reader_policy import reading_requirements
    result['reading_requirements']=reading_requirements(result['requested']+result['related'])
    manifest=reader.manifest
    from .evidence_binding import catalog
    result['evidence_references']=catalog(manifest,result['requested']+result['related'])
    result['reference_requirements']={
        'policy':'tool-bound-quotes/1',
        'instructions':'Use the supplied reference IDs. Bind each native quote with resolve_quote; ambiguous or unmatched quotes require explicit source review. Visual quotations require a recorded image review. Do not invent block IDs or use nearest-block fallback.',
        'text_binding_tool':'research_agent.knowledge.evidence_binding.resolve_quote',
        'answer_validator':'research_agent.knowledge.evidence_binding.validate_answer_bindings'}
    context=manifest.get('page_context') or {}
    pages=[]
    if context.get('full_page_pixels_verified') and 180 in context.get('verified_dpi',[]) and not manifest.get('omissions'):
        context_pages={p['page'] for p in context.get('pages',[])}
        pages=sorted(context_pages & {b['page'] for b in result['requested']+result['related'] if 'page' in b})
    if pages:
        result['page_context_fallback']={'tool':'read_page_context','pages':pages,
            'purpose':'Read the complete source-page appearance when group boundaries or table relations are uncertain.'}
    return result


def read_page_context(package, page_number, principal="local-owner", dpi=180):
    """Render a verified full source page using package resources only."""
    manifest=get_document_manifest(package);authorize(manifest,principal)
    page_context_block(manifest,page_number)
    context=manifest.get('page_context')
    if not context or not context.get('full_page_pixels_verified'):
        raise ValueError('Package has no verified complete-page representation')
    if type(page_number) is not int or page_number<1:
        raise ValueError('Page number must be a positive integer')
    pages={p['page']:p for p in context['pages']}
    if page_number not in pages:
        raise ValueError('Page does not exist')
    if dpi not in context['verified_dpi']:
        raise ValueError('Requested DPI has not been verified')
    asset=context['asset'];raw=asset_bytes(package,asset)
    import fitz
    from ..conversion.extract import PDF_LOCK
    masks=layout_masks(manifest,page_number,pages[page_number]['bbox'])
    key=sha({'asset':asset['sha256'],'page':page_number,'dpi':dpi,'bounds':pages[page_number]}
            if not masks else {'asset':asset['sha256'],'page':page_number,'dpi':dpi,'bounds':pages[page_number],'masks':masks})
    path=Path(package).parent/'work/page-cache'/(key+'.png')
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with PDF_LOCK,fitz.open(stream=raw,filetype='pdf') as pdf:
            page=pdf[page_number-1]
            if page.rotation!=pages[page_number]['rotation']:
                raise ValueError('Page rotation differs from verified geometry')
            page.set_rotation(0)
            if list(page.rect)!=pages[page_number]['bbox']:
                raise ValueError('Page geometry differs from verified context')
            pix=page.get_pixmap(matrix=fitz.Matrix(dpi/72,dpi/72),alpha=False)
            if masks:
                import io
                from PIL import Image
                image=Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGB')
                apply_layout_masks(image,masks,pages[page_number]['bbox'],dpi/72).save(path)
            else:
                pix.save(path)
    return {'document_id':manifest['document_id'],'source_hash':manifest['source_hash'],
            'page':page_number,'path':str(path.absolute()),'dpi':dpi,
            'coordinate_space':'unrotated_pdf_points','original_rotation':pages[page_number]['rotation'],
            'requires_vision':True,'full_page_pixels_verified':True,'masked_layout_exclusions':masks,
            'source_pdf_required_at_read_time':False,'status':'candidate_not_semantically_accepted'}


def read_figure(package, block_id, principal="local-owner", *, exact_region=False):
    """Read a figure's explicit complete owner when it is unambiguous.

    A table fragment may itself have an asset. Rendering that fragment alone
    would discard the headers that its reviewed membership points to. Keep an
    exact-region mode for diagnostic before/after views, not normal AI reading.
    Multiple owners are reported rather than arbitrarily choosing one.
    """
    requested_id = block_id
    context = None
    if not exact_region:
        context = read_evidence(package, [block_id], principal)
        primary = context['primary_visual_resources']
        if len(primary) == 1:
            block_id = primary[0]
    block = read_blocks(package, [block_id], principal)[0]
    if "asset" not in block:
        return block
    asset = block["asset"]
    path = safe_path(package, asset["path"])
    raw = asset_bytes(package, asset)
    if path.suffix == ".pdf" or asset.get("format") == "native_pdf_regions":
        import fitz
        from ..conversion.extract import PDF_LOCK
        manifest = get_document_manifest(package)
        masks = {i: layout_masks(manifest, r["page"], r["bbox"]) for i, r in enumerate(asset.get("regions", []))
                 if asset.get("format") == "native_pdf_regions"}
        masks = {i: m for i, m in masks.items() if m}
        name = sha(asset) if not masks else sha({"asset": asset, "masks": masks})
        preview = Path(package).parent/"work/figure-cache"/(name+".png")
        preview.parent.mkdir(parents=True, exist_ok=True)
        if not preview.exists():
            with PDF_LOCK, fitz.open(stream=raw, filetype="pdf") as pdf:
                if asset.get("format") != "native_pdf_regions":
                    pdf[0].get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False).save(preview)
                else:
                    import io
                    from PIL import Image, ImageDraw
                    regions = asset["regions"]
                    images = []
                    for region in regions:
                        page = pdf[region["page"]-1]
                        page.set_rotation(0)
                        rect = fitz.Rect(region["bbox"])
                        if rect.is_empty or not page.rect.contains(rect):
                            raise ValueError("Figure region outside native container")
                        pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), clip=rect, alpha=False)
                        image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                        index = len(images)
                        if index in masks:
                            image = apply_layout_masks(image, masks[index], rect, 2.5)
                        images.append(image)
                    if len(images) == 1:
                        images[0].save(preview)
                    else:
                        canvas = Image.new("RGB", (max(im.width for im in images), sum(im.height+28 for im in images)), "white")
                        draw = ImageDraw.Draw(canvas)
                        top = 0
                        for region, im in zip(regions, images):
                            draw.text((4, top+5), f'Source page {region["page"]} / separate source region', fill="black")
                            canvas.paste(im, (0, top+28))
                            top += im.height+28
                        canvas.save(preview)
        path = preview
    result = {"block_id": block_id, "requested_block_id": requested_id,
            "path": str(path.absolute()), "regions": block["regions"],
            "text": block.get("text", ""), "requires_vision": True,
            "status": block.get("review_status", "needs_review")}
    if exact_region:
        result.update(context_resolution='diagnostic_exact_region', context_completeness_verified=False)
    else:
        primary = context['primary_visual_resources']
        ambiguous = len(primary) > 1
        result.update(context_resolution='ambiguous_owners' if ambiguous else
                      ('explicit_owner' if block_id != requested_id else 'requested_group'),
                      required_visual_resource_ids=primary,
                      context_completeness_verified=False,
                      interpretation_notice='Explicit membership is not semantic acceptance. If boundaries or units remain uncertain, read full source-page context.')
        if ambiguous:
            result['status']='needs_context_resolution'
            result['interpretation_notice']='Multiple explicit owners; this crop alone is insufficient. Read the required visual resources or full source-page context; do not choose an owner by proximity.'
        if context.get('page_context_fallback'):
            result['page_context_fallback']=context['page_context_fallback']
    return result
