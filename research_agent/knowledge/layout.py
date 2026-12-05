"""Conservative grouping: candidates are never equivalent to human annotations."""
import copy
import io
import re
import threading
from pathlib import Path

import fitz
from PIL import Image, ImageDraw

from ..conversion.extract import PDF_LOCK, extract_page, coverage, reading_order
from ..conversion.render import image_asset
from .store import put_object, read, write, sha

CAPTION = re.compile(r"^\s*(?:figure|fig\.?|exhibit|chart|图[表]?|source|sources|note|notes|来源|资料来源|注[：:]|说明)", re.I)
EMBEDDED_TITLE = re.compile(r"(?:^|\s)(?:exhibit|figure|chart|图[表]?)\s*\d+\s*[:：]", re.I)
DOCLING_LOCK = threading.RLock()
_converter = None


def docling_layout(source, work):
    """Real pretrained local pipeline; missing dependencies/model downloads fail visibly."""
    # PDFium calls are serialized. Other extraction/packaging tasks can continue.
    with DOCLING_LOCK:
        return _docling_layout(source, work)


def _docling_layout(source, work):
    global _converter
    import os
    import importlib.util
    if importlib.util.find_spec("hf_transfer") is None:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
    options = PdfPipelineOptions()
    local_models = Path(__file__).resolve().parents[2]/"data/models/docling"
    if (local_models/"ds4sd--docling-layout-heron/download-provenance.json").exists() and (local_models/"ds4sd--docling-models/download-provenance.json").exists():
        options.artifacts_path = local_models
    options.do_ocr = True
    # Full-level compression keeps unverified tables as visual evidence. Running
    # TableFormer cell inference here adds substantial CPU time but its cells are
    # not approved for publication. Enable it explicitly for table-review work.
    options.do_table_structure = os.environ.get("KNOWLEDGE_DOCLING_TABLE_STRUCTURE") == "1"
    import rapidocr_onnxruntime
    ocr_models = Path(rapidocr_onnxruntime.__file__).parent/"models"
    keys = local_models/"ocr/ppocr_keys_v1.txt"
    if not keys.exists():
        # The exact recognition alphabet ships in this ONNX model's metadata.
        import onnxruntime as ort
        session = ort.InferenceSession(str(ocr_models/"ch_PP-OCRv4_rec_infer.onnx"), providers=["CPUExecutionProvider"])
        alphabet = session.get_modelmeta().custom_metadata_map["character"]
        keys.parent.mkdir(parents=True, exist_ok=True)
        keys.write_text(alphabet, encoding="utf-8")
    options.ocr_options = RapidOcrOptions(backend="onnxruntime",
        det_model_path=str(ocr_models/"ch_PP-OCRv4_det_infer.onnx"),
        rec_model_path=str(ocr_models/"ch_PP-OCRv4_rec_infer.onnx"),
        cls_model_path=str(ocr_models/"ch_ppocr_mobile_v2.0_cls_infer.onnx"), rec_keys_path=str(keys))
    # The C++ parser resource lookup fails for non-ASCII Windows installation paths.
    # PDFium is a supported Docling backend and keeps the layout/OCR models unchanged.
    if _converter is None:
        _converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options, backend=PyPdfiumDocumentBackend)})
    result = _converter.convert(source)
    data = result.document.export_to_dict()
    write(Path(work)/"docling-provenance.json", {"table_structure_inference": options.do_table_structure,
          "ocr": True, "backend": "pypdfium2", "artifacts": str(local_models),
          "status": str(result.status), "scope": "layout_and_ocr_candidates_not_semantic_acceptance"})
    write(Path(work) / "docling.json", data)
    return data


def docling_regions(data, page_number, height):
    result = []
    for kind in ("pictures", "tables", "texts"):
        for item in data.get(kind, []):
            for prov in item.get("prov", []):
                if prov["page_no"] != page_number:
                    continue
                r = prov["bbox"]
                bbox = [r["l"], r["t"], r["r"], r["b"]]
                if str(r.get("coord_origin", "")).upper() == "BOTTOMLEFT":
                    bbox = [r["l"], height-r["t"], r["r"], height-r["b"]]
                result.append({"kind": kind, "bbox": bbox, "text": item.get("text", ""),
                               "label": item.get("label"), "ref": item.get("self_ref")})
    return result


def reconcile_docling(page, suggestions):
    """Use model boundaries while accounting for every native atom and graphic primitive."""
    if not suggestions:
        return page
    page = copy.deepcopy(page)
    bounds = fitz.Rect(0, 0, page["width"], page["height"])
    overlays = [copy.deepcopy(b) for b in page["blocks"] if b.get("source_overlay")]
    overlay_atoms = {a for b in overlays for a in b.get("atom_ids", [])}
    overlay_primitives = {p for b in overlays for p in b.get("primitive_ids", [])}
    blocks = overlays
    for i, item in enumerate(suggestions):
        box = fitz.Rect(item["bbox"]) & bounds
        if box.is_empty:
            continue
        kind = {"pictures": "image", "tables": "table", "texts": "text"}[item["kind"]]
        blocks.append({"block_id": f'p{page["page"]:04d}-d{i:04d}', "page": page["page"], "bbox": list(box),
                       "kind": kind, "role": item.get("label") or ("figure" if kind != "text" else "paragraph"),
                       "text": "", "model_text": item.get("text", ""), "atom_ids": [], "primitive_ids": [],
                       "proposal_bbox": list(box),
                       "related_ids": [], "extraction": "docling_layout_native_content", "review_status": "needs_review"})
    def owner(box):
        r = fitz.Rect(box)
        matches = [(max(0, (r & fitz.Rect(b.get("proposal_bbox", b["bbox"]))).get_area())/max(1, r.get_area()), b) for b in blocks if not b.get("source_overlay")]
        # Competing model regions often overlap after a diagonal watermark has
        # enlarged one paragraph. Near-complete containment chooses the more
        # specific original proposal; incremental expansion must not steal lines.
        matches.sort(key=lambda pair: (pair[0] >= .9, -fitz.Rect(pair[1].get("proposal_bbox", pair[1]["bbox"])).get_area()
                                      if pair[0] >= .9 else pair[0]), reverse=True)
        return matches[0][1] if matches and matches[0][0] >= .5 else None
    for atom in page["atoms"]:
        if atom["id"] in overlay_atoms:
            continue
        if not atom["text"].strip():
            continue
        box = fitz.Rect(atom["bbox"]) & bounds
        if box.is_empty:
            # Keep off-page text in a source-note block without rendering an invalid crop.
            box = fitz.Rect(0, 0, 1, 1)
        b = owner(box)
        if b is None:
            b = {"block_id": f'p{page["page"]:04d}-a{len(blocks):04d}', "page": page["page"], "bbox": list(box),
                 "kind": "text", "role": "paragraph", "text": "", "model_text": "", "atom_ids": [],
                 "primitive_ids": [], "related_ids": [], "extraction": "unassigned_native_atom"}
            blocks.append(b)
        b["atom_ids"].append(atom["id"])
        if atom.get("size", 0) > 60:
            # Oversized custom-font glyphs may encode an entire logo as one letter.
            b["kind"] = "unknown"
        b["text"] += atom["text"] + " "
        b["bbox"] = list((fitz.Rect(b["bbox"]) | box) & bounds)
    decorations = {p["id"] for p in page["decorations"]}
    for primitive in page["primitives"]:
        if primitive["id"] in decorations or primitive["id"] in overlay_primitives:
            continue
        b = owner(primitive["bbox"])
        if b is None:
            b = {"block_id": f'p{page["page"]:04d}-v{len(blocks):04d}', "page": page["page"],
                 "bbox": primitive["bbox"], "kind": "unknown", "role": "figure", "text": "", "model_text": "",
                 "atom_ids": [], "primitive_ids": [], "related_ids": [], "extraction": "unassigned_graphic"}
            blocks.append(b)
        b["primitive_ids"].append(primitive["id"])
        if b["kind"] == "text":
            # A graphic inside a text block must not disappear because the model labelled it text.
            b["kind"] = "unknown"
        b["bbox"] = list((fitz.Rect(b["bbox"]) | fitz.Rect(primitive["bbox"])) & bounds)
    for b in blocks:
        if not b["text"].strip() and b.get("model_text", "").strip():
            box = fitz.Rect(b["bbox"])
            native_overlap = any(a["text"].strip() and not (box & fitz.Rect(a["bbox"])).is_empty for a in page["atoms"])
            if native_overlap:
                # Docling text may already originate from the PDF text layer.
                # Do not publish its mangled/duplicated reading as new OCR facts.
                b["extraction"] = "overlapping_model_text_suppressed"
            else:
                b["text"] = b["model_text"]
                b["extraction"] = "ocr_candidate"
                b["review_status"] = "needs_review"
        if "\ufffd" in b["text"] and not b.get("source_overlay"):
            b["kind"] = "unknown"
            b["extraction"] = "native_encoding_uncertain"
            b["review_status"] = "needs_review"
    blocks = [b for b in blocks if b["text"].strip() or b.get("primitive_ids") or b["kind"] != "text"]
    page["blocks"] = blocks
    page["reading_order"] = reading_order(blocks, page["width"])
    for b in blocks:
        b["order"] = page["reading_order"].index(b["block_id"])
    return page


def group_page(page, suggestions=()):
    from .directional_grouping import group_page as directional
    return directional(page, suggestions)


def apply_group_review(page, corrections):
    blocks = {b["block_id"]: b for b in page["blocks"]}
    for patch in corrections:
        block = blocks[patch["block_id"]]
        if block["kind"] == "text":
            raise ValueError("Only figure groups can be corrected here")
        if patch.get("content_type") == "pure_text":
            transcription = patch.get("transcription", "")
            if not transcription.strip() or patch.get("source_checked") is not True:
                raise ValueError("Verified transcription is required before removing an image")
            from ..conversion.extract import normalize
            if block.get("text", "").strip() and normalize(transcription) != normalize(block["text"]):
                raise ValueError("Transcription differs from native text; resolve extraction conflict first")
            block.update(kind="text", role="paragraph", text=transcription,
                         extraction="reviewed_transcription", review_status="reviewed")
            continue
        if patch.get("content_type") == "table":
            from ..conversion.render import table_html
            if patch.get("source_checked") is not True:
                raise ValueError("Table structure requires source verification")
            table_html(patch["table"], block.get("text", ""))
            block.update(table=patch["table"], structured_verified=True)
        regions = patch["regions"]
        if not regions or not set(patch["member_ids"]).issubset(blocks):
            raise ValueError("Invalid group members")
        for region in regions:
            rect = fitz.Rect(region["bbox"])
            if rect.is_empty or rect.is_infinite or region["page"] < 1:
                raise ValueError("Invalid region")
        block.update(regions=regions, member_ids=patch["member_ids"],
                     related_ids=[x for x in patch["member_ids"] if x != block["block_id"]],
                     review_status="reviewed", group_version=block.get("group_version", 1)+1)
        local = [fitz.Rect(r["bbox"]) for r in regions if r["page"] == page["page"]]
        if not local:
            raise ValueError("A group must retain its original page region")
        box = local[0]
        for r in local[1:]: box |= r
        block["bbox"] = list(box)
    page["coverage_issues"] = coverage(page)
    return page


def render_group(source, block, work, package):
    regions = block["regions"]
    with PDF_LOCK, fitz.open(source) as pdf:
        for region in regions:
            if not 1 <= region["page"] <= len(pdf):
                raise ValueError("Invalid source page")
            page = pdf[region["page"]-1]
            page.set_rotation(0)
            if not page.rect.contains(fitz.Rect(region["bbox"])):
                raise ValueError("Region exceeds source bounds")
    if len(regions) == 1:
        region = regions[0]
        with PDF_LOCK, fitz.open(source) as pdf:
            page = pdf[region["page"]-1]
            page.set_rotation(0)
            pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), clip=fitz.Rect(region["bbox"]), alpha=False)
            png = pix.tobytes("png")
        # Release the PDF lock before CPU-heavy encoding; four block workers can
        # encode independently. Unapproved resize trials are a separate experiment.
        image = Image.open(io.BytesIO(png)).convert("RGB")
        out = io.BytesIO()
        image.save(out, "WEBP", lossless=True, method=4)
        webp = out.getvalue()
        exact = Image.open(io.BytesIO(webp)).convert("RGB").tobytes() == image.tobytes()
        data, suffix = (webp, ".webp") if exact and len(webp) < len(png) else (png, ".png")
        return put_object(package, data, suffix), [
            {"format": "png", "bytes": len(png), "pixel_exact": True},
            {"format": "webp_lossless", "bytes": len(webp), "pixel_exact": exact},
            {"lossy_resize": "not_run_in_lossless_batch"}]
    images = []
    with PDF_LOCK, fitz.open(source) as pdf:
        for region in regions:
            page = pdf[region["page"]-1]
            page.set_rotation(0)
            rect = fitz.Rect(region["bbox"])
            if not page.rect.contains(rect):
                raise ValueError("Group region outside page")
            pix = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), clip=rect, alpha=False)
            images.append((region["page"], Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")))
    canvas = Image.new("RGB", (max(im.width for _, im in images), sum(im.height+28 for _, im in images)), "white")
    draw = ImageDraw.Draw(canvas)
    top = 0
    for number, im in images:
        draw.text((4, top+5), f"Source page {number} / separate source region", fill="black")
        canvas.paste(im, (0, top+28))
        top += im.height+28
    out = io.BytesIO()
    canvas.save(out, "WEBP", lossless=True, exact=True, method=4)
    return put_object(package, out.getvalue(), ".webp"), [{"format": "composite_lossless", "requires_review": True}]


def region_pdf(source, region):
    """Keep native vectors/fonts/JPEG streams; expose a rendered image to the reader.

    PDF clipping may retain hidden page resources, so size and rendering are both checked.
    This is a region resource, never claimed as restoration of underlying chart data.
    """
    with PDF_LOCK, fitz.open(source) as pdf:
        page = pdf[region["page"]-1]
        page.set_rotation(0)
        clip = fitz.Rect(region["bbox"])
        original = page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), clip=clip, alpha=False)
        with fitz.open() as target:
            output = target.new_page(width=clip.width, height=clip.height)
            output.show_pdf_page(output.rect, pdf, region["page"]-1, clip=clip)
            data = target.tobytes(garbage=4, deflate=True, use_objstms=1)
        with fitz.open(stream=data, filetype="pdf") as test:
            rendered = test[0].get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False)
        exact = (rendered.width, rendered.height, rendered.samples) == (original.width, original.height, original.samples)
        return (data if exact else None), {"format": "native_region_pdf", "bytes": len(data), "pixel_exact": exact,
                                           "data_recovered": False, "requires_vision": True}


def ocr_region(path):
    from rapidocr_onnxruntime import RapidOCR
    result, timing = RapidOCR()(str(path))
    return {"lines": [{"bbox": box, "text": text, "confidence": float(conf)} for box, text, conf in result or []],
            "verified": False, "timing": timing}


def extract(source, work, number, source_hash, docling=None):
    Path(work).mkdir(parents=True, exist_ok=True)
    page = extract_page(source, work, number, source_hash)
    suggestions = docling_regions(docling or {}, number, page["height"])
    if docling:
        page = reconcile_docling(page, suggestions)
    page = group_page(page, suggestions)
    page["coverage_issues"] = coverage(page)
    page["docling_items"] = suggestions
    # reconcile_docling already emits one candidate for each model text region.
    # Appending model text again on a whitespace mismatch duplicated native prose
    # and could put an unverified OCR reading beside a correct native number.
    return page
