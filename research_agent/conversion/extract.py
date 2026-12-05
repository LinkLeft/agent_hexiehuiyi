import math
import re
import threading
from pathlib import Path

import fitz
from .storage import digest, read, write

# MuPDF calls are serialized: document/block concurrency must not share its C state.
PDF_LOCK = threading.RLock()
fitz.TOOLS.mupdf_display_errors(False)


def rect_list(rect):
    return [round(float(x), 3) for x in rect]


def overlap(a, b):
    intersection = fitz.Rect(a) & fitz.Rect(b)
    return max(0, intersection.get_area())


def normalize(text):
    return re.sub(r"\s+", "", text)


def merge_regions(regions):
    current = [fitz.Rect(r) for r in regions if not fitz.Rect(r).is_empty]
    changed = True
    while changed:
        changed = False
        result = []
        for region in current:
            for i, previous in enumerate(result):
                expanded = previous + (-3, -3, 3, 3)
                if expanded.intersects(region):
                    result[i] = previous | region
                    changed = True
                    break
            else:
                result.append(region)
        current = result
    return sorted(current, key=lambda r: (r.y0, r.x0))


def preflight(source, docdir):
    source = Path(source)
    if not source.is_file():
        raise ValueError("原 PDF 不存在")
    with PDF_LOCK, fitz.open(source) as pdf:
        if pdf.needs_pass:
            raise ValueError("PDF 需要密码；未尝试移除权限")
        if not len(pdf):
            raise ValueError("PDF 没有页面")
        record = {"source_hash": digest(source.read_bytes()), "source_bytes": source.stat().st_size,
                  "page_count": len(pdf), "pages": [], "warnings": []}
        for i, page in enumerate(pdf):
            fitz.TOOLS.mupdf_warnings(reset=True)
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(0.35, 0.35), alpha=False)
                ok = pix.width > 0 and pix.height > 0
                error = None
            except Exception as exc:
                ok, error = False, type(exc).__name__
            warnings = fitz.TOOLS.mupdf_warnings(reset=True)
            record["pages"].append({"page": i + 1, "render_ok": ok, "render_error": error,
                 "warnings": warnings, "rotation": page.rotation,
                 "cropbox": rect_list(page.cropbox), "mediabox": rect_list(page.mediabox),
                 "display_rect": rect_list(page.rect),
                 "rotation_matrix": list(page.rotation_matrix), "derotation_matrix": list(page.derotation_matrix)})
        write(Path(docdir) / "preflight.json", record)
        return record


def reading_order(blocks, width):
    overlays = [b for b in blocks if b.get("source_overlay")]
    blocks = [b for b in blocks if not b.get("source_overlay")]
    # Full-width blocks divide the page into bands; columns are read within a band.
    anchors = sorted([b for b in blocks if b["bbox"][2] - b["bbox"][0] > width * .64], key=lambda b: b["bbox"][1])
    rest = [b for b in blocks if b not in anchors]
    output = []
    for anchor in anchors + [None]:
        limit = anchor["bbox"][1] if anchor else math.inf
        band = [b for b in rest if b["bbox"][1] < limit]
        rest = [b for b in rest if b not in band]
        left = [b for b in band if (b["bbox"][0]+b["bbox"][2])/2 <= width*.53]
        right = [b for b in band if (b["bbox"][0]+b["bbox"][2])/2 > width*.53]
        two_columns = len(left) >= 2 and len(right) >= 2 and len(left) + len(right) == len(band)
        if two_columns:
            output += sorted(left, key=lambda b: b["bbox"][1]) + sorted(right, key=lambda b: b["bbox"][1])
        else:
            output += sorted(band, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        if anchor:
            output.append(anchor)
    return [b["block_id"] for b in output + overlays]


def extract_page(source, docdir, page_number, source_hash, force=False):
    docdir = Path(docdir)
    target = docdir / "pages" / f"{page_number:04d}.json"
    if target.exists() and not force:
        cached = read(target)
        if cached["source_hash"] == source_hash:
            return cached
    with PDF_LOCK, fitz.open(source) as pdf:
        page = pdf[page_number - 1]
        # Extraction and bboxes use the unrotated page. Rendering records the original transform.
        rotation = page.rotation
        page.set_rotation(0)
        bounds = page.rect
        fitz.TOOLS.mupdf_warnings(reset=True)
        raw = page.get_text("dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
        text_blocks, atoms = [], []
        sizes = []
        for index, block in enumerate(raw["blocks"]):
            if block["type"] != 0:
                continue
            lines, atom_ids, spans = [], [], []
            for line_index, line in enumerate(block["lines"]):
                texts = []
                for span_index, span in enumerate(line["spans"]):
                    text = span["text"]
                    atom_id = f"p{page_number:04d}-t{index}-{line_index}-{span_index}"
                    atoms.append({"id": atom_id, "text": text, "bbox": rect_list(span["bbox"]),
                                  "font": span["font"], "size": span["size"], "flags": span["flags"]})
                    atom_ids.append(atom_id)
                    spans.append(span)
                    texts.append(text)
                    if text.strip(): sizes.append(span["size"])
                lines.append("".join(texts))
            if not any(line.strip() for line in lines):
                continue
            text_blocks.append({"bbox": rect_list(block["bbox"]), "text": "\n".join(lines),
                                "atom_ids": atom_ids, "font_size": max((s["size"] for s in spans), default=10),
                                "bold": any(s["flags"] & 16 for s in spans),
                                "nonhorizontal": any(abs(line.get("dir",(1,0))[1]) > .1 for line in block["lines"]),
                                "cell_rows": len({round(a["bbox"][1]) for a in spans for b in spans
                                    if abs(a["bbox"][1]-b["bbox"][1])<2 and b["bbox"][0]-a["bbox"][2]>9})})
        regions, primitives, tables = [], [], []
        for text in text_blocks:
            r = fitz.Rect(text["bbox"])
            text["source_overlay"] = text["nonhorizontal"] and (r.x1 < 25 or (r.width > 100 and r.height > 100))
            # Encoded logo glyphs, rotated overlays and multi-cell rows cannot safely
            # become plain paragraphs. Preserve their visible region, including overlaps.
            if not text["source_overlay"] and (text["font_size"] > 60 or text["nonhorizontal"] or text["cell_rows"] >= 2):
                r = fitz.Rect(text["bbox"]) & bounds
                if not r.is_empty:
                    regions.append(r)
        for i, info in enumerate(page.get_image_info()):
            rect = fitz.Rect(info["bbox"]) & bounds
            if rect.is_empty or rect.get_area() < 4:
                continue
            regions.append(rect)
            primitives.append({"id": f"p{page_number}-image-{i}", "kind": "image", "bbox": rect_list(rect)})
        drawings = page.get_drawings()
        for i, d in enumerate(drawings):
            r = fitz.Rect(d["rect"]) & bounds
            if not r.is_empty and r.get_area() > 1:
                primitives.append({"id": f"p{page_number}-vector-{i}", "kind": "vector", "bbox": rect_list(r)})
        try:
            clusters = page.cluster_drawings(drawings=drawings)
        except Exception:
            clusters = []
        for r in clusters:
            r = fitz.Rect(r) & bounds
            if r.width >= 55 and r.height >= 28 and r.get_area() >= 2500:
                # A page-wide background is decorative, not one enormous figure block.
                if r.get_area() < bounds.get_area() * .88:
                    regions.append((r + (-8, -8, 8, 8)) & bounds)
        if len(atoms) > 10:
            try:
                for table in page.find_tables().tables:
                    if table.row_count >= 2 and table.col_count >= 2:
                        r = fitz.Rect(table.bbox) & bounds
                        tables.append({"bbox": rect_list(r), "rows": table.extract()})
                        regions.append((r + (-5, -5, 5, 5)) & bounds)
            except Exception:
                pass
        regions = merge_regions(regions)
        # Keep a native paragraph intact if it intersects a figure, avoiding lost edge labels.
        for _ in range(len(text_blocks)+1):
            before = [rect_list(r) for r in regions]
            for i, region in enumerate(regions):
                for text in text_blocks:
                    if text["source_overlay"]: continue
                    tr = fitz.Rect(text["bbox"])
                    if overlap(region, tr) / max(1, tr.get_area()) > .01:
                        region |= tr
                regions[i] = region & bounds
            regions = merge_regions(regions)
            if before == [rect_list(r) for r in regions]: break
        blocks, assigned = [], set()
        for i, r in enumerate(regions):
            inside = [t for t in text_blocks if not t["source_overlay"] and overlap(r, t["bbox"]) / max(1, fitz.Rect(t["bbox"]).get_area()) > .01]
            ids = [a for t in inside for a in t["atom_ids"]]
            assigned.update(ids)
            table = next((t for t in tables if overlap(r, t["bbox"]) > fitz.Rect(t["bbox"]).get_area() * .9), None)
            blocks.append({"block_id": f"p{page_number:04d}-g{i:03d}", "kind": "table" if table else "unknown",
                "role": "figure", "bbox": rect_list(r), "atom_ids": ids,
                "text": "\n".join(t["text"] for t in inside), "extraction": "native_region",
                "related_ids": [], "table_candidate": table, "confidence": "needs_visual_review"})
        overlay_ids={a for t in text_blocks if t["source_overlay"] for a in t["atom_ids"]}
        median = body_font_size(atoms,overlay_ids)
        for i, text in enumerate(text_blocks):
            ids = [a for a in text["atom_ids"] if a not in assigned]
            if not ids:
                continue
            # Partial ownership is repaired by coverage checks instead of duplicating text.
            content = text["text"] if len(ids) == len(text["atom_ids"]) else "".join(a["text"] for a in atoms if a["id"] in ids)
            role = "heading" if text["font_size"] > median * 1.25 and len(content) < 250 else "paragraph"
            if text["font_size"] < median * .8: role = "footnote"
            if re.match(r"^\s*(?:[•●▪]|\d+[.)])\s", content): role = "list"
            if text["bbox"][1] > bounds.height * .95: role = "footer"
            if text["source_overlay"]: role = "footer"
            blocks.append({"block_id": f"p{page_number:04d}-b{i:03d}", "kind": "text", "role": role,
                "bbox": rect_list(fitz.Rect(text["bbox"]) & bounds), "atom_ids": ids, "text": content,
                "font_size": text["font_size"], "source_overlay":text["source_overlay"],
                "related_ids": [], "extraction": "native_text"})
        if not blocks:
            blocks = [{"block_id": f"p{page_number:04d}-fallback", "kind": "unknown", "role": "figure",
                       "bbox": rect_list(bounds), "text": "", "atom_ids": [], "related_ids": [], "extraction": "page_fallback"}]
        # Assign every graphic primitive, including decorative rules, to a visible owner or decoration record.
        decorations = []
        for p in primitives:
            r = fitz.Rect(p["bbox"])
            if p["kind"] == "vector" and r.width <= 8 and r.height <= 8:
                neighbor = next((b for b in blocks if b["kind"] == "text" and
                    0 <= b["bbox"][0]-r.x1 < 16 and abs(b["bbox"][1]-r.y0)<8), None)
                if neighbor:
                    neighbor["role"] = "list"
                    neighbor.setdefault("primitive_ids", []).append(p["id"])
                    continue
            owners = [b for b in blocks if overlap(p["bbox"], b["bbox"]) >= fitz.Rect(p["bbox"]).get_area() * .85]
            if owners:
                owner = min(owners, key=lambda b: fitz.Rect(b["bbox"]).get_area())
                owner.setdefault("primitive_ids", []).append(p["id"])
            else:
                r = fitz.Rect(p["bbox"])
                if p["kind"] == "vector" and (r.height < 3 or r.width < 3 or
                        (r.height <= 16 and r.width > 100) or r.get_area() > bounds.get_area()*.88):
                    decorations.append({**p, "reason": "rule_or_page_background", "needs_review": True})
                else:
                    blocks.append({"block_id": f"p{page_number:04d}-v{len(blocks):03d}", "kind": "unknown",
                        "role": "figure", "bbox": p["bbox"], "text": "", "atom_ids": [], "primitive_ids": [p["id"]],
                        "related_ids": [], "extraction": "unclassified_vector"})
        order = reading_order(blocks, bounds.width)
        for b in blocks:
            b.update({"page": page_number, "source_hash": source_hash, "version": 1,
                      "order": order.index(b["block_id"]), "repair_count": 0})
            if b["kind"] != "text":
                candidates = [t for t in blocks if t["kind"] == "text" and
                              abs(t["bbox"][1]-b["bbox"][3]) < 24 and t["bbox"][0] < b["bbox"][2]]
                for caption in candidates[:1]:
                    b["related_ids"].append(caption["block_id"])
        preview = Path("previews") / f"source-{page_number:04d}.png"
        (docdir / preview).parent.mkdir(exist_ok=True)
        page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False).save(docdir / preview)
        result = {"page": page_number, "source_hash": source_hash, "width": bounds.width, "height": bounds.height,
                  "original_rotation": rotation, "coordinate_space": "unrotated_pdf_points",
                  "preview": preview.as_posix(), "atoms": atoms, "primitives": primitives,
                  "decorations": decorations, "blocks": blocks, "reading_order": order,
                  "warnings": fitz.TOOLS.mupdf_warnings(reset=True), "layout_review": "unreviewed"}
        write(target, result)
        return result


def body_font_size(atoms, excluded=None):
    weighted=sorted((a["size"],len(a["text"].strip())) for a in atoms if a["id"] not in (excluded or set()) and a["text"].strip())
    halfway=sum(w for _,w in weighted)/2;current=0
    for size,weight in weighted:
        current+=weight
        if current>=halfway:return size
    return 10


def coverage(page):
    issues = []
    counts = {}
    for b in page["blocks"]:
        for atom in b["atom_ids"]: counts[atom] = counts.get(atom, 0) + 1
        owned_atoms = [a for a in page["atoms"] if a["id"] in b["atom_ids"] and a["text"].strip()]
        for atom in owned_atoms:
            bounds = fitz.Rect(b["bbox"]) + (-1, -1, 1, 1)
            visible = fitz.Rect(atom["bbox"]) & fitz.Rect(0, 0, page["width"], page["height"])
            if not visible.is_empty and not bounds.contains(visible):
                issues.append({"code": "clipped_text_region", "block_id": b["block_id"], "atom_id": atom["id"]})
        x0, y0, x1, y1 = b["bbox"]
        if not (0 <= x0 < x1 <= page["width"]+.1 and 0 <= y0 < y1 <= page["height"]+.1):
            issues.append({"code": "invalid_bbox", "block_id": b["block_id"]})
    for atom in page["atoms"]:
        if atom["text"].strip() and counts.get(atom["id"], 0) != 1:
            issues.append({"code": "text_ownership", "atom_id": atom["id"], "count": counts.get(atom["id"], 0)})
    ids = [b["block_id"] for b in page["blocks"]]
    if len(set(page["reading_order"])) != len(ids) or set(page["reading_order"]) != set(ids):
        issues.append({"code": "reading_order_not_permutation"})
    ownership=[p for b in page["blocks"] for p in b.get("primitive_ids", [])]+[p["id"] for p in page["decorations"]]
    owned=set(ownership)
    if len(ownership)!=len(owned):issues.append({"code":"duplicate_graphic_ownership"})
    if owned != {p["id"] for p in page["primitives"]}:
        issues.append({"code": "graphic_coverage"})
    return issues


def fallback_page(page):
    page["blocks"] = [{"block_id": f"p{page['page']:04d}-fallback", "kind": "unknown", "role": "figure",
        "bbox": [0, 0, page["width"], page["height"]], "text": "\n".join(a["text"] for a in page["atoms"]),
        "atom_ids": [a["id"] for a in page["atoms"]], "primitive_ids": [p["id"] for p in page["primitives"]],
        "page": page["page"], "source_hash": page["source_hash"], "order": 0, "version": 1,
        "related_ids": [], "extraction": "page_fallback", "repair_count": 2}]
    page["reading_order"] = [page["blocks"][0]["block_id"]]
    page["decorations"] = []
    page["layout_review"] = "conservative_fallback"
    return page
