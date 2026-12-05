"""Conservative full-content resource selection for ordinary LangGraph builds.

An unverified layout must never be the only surviving visual representation.
Select the smallest verified complete PDF container, shared by all figure crops.
The source PDF itself is the fallback; larger packages remain review candidates.
"""
from pathlib import Path

import fitz
import zstandard as zstd

from ..conversion.extract import PDF_LOCK
from .store import sha, read, write, put_object


def choose_complete_resources(source, work, package, blocks):
    # Local imports avoid cycles with the workflow and revision audit modules.
    from .page_audit import compare
    from .full_context import validate_witness, verify_changed_crops

    source, work, package = Path(source), Path(work), Path(package)
    directory = work / "complete-resources"
    directory.mkdir(parents=True, exist_ok=True)
    source_hash = sha(source.read_bytes())
    candidates = [source]
    errors = []
    optimized = directory / "source-subset.pdf"
    try:
        with PDF_LOCK, fitz.open(source) as pdf:
            pdf.subset_fonts()
            # A partial previous attempt is generated work, never an input.
            if optimized.exists():
                optimized.unlink()
            pdf.save(optimized, garbage=4, deflate=True, use_objstms=1)
        candidates.append(optimized)
    except Exception as exc:
        errors.append({"candidate": "source-subset.pdf", "error": str(exc)})

    options = []
    for candidate in candidates:
        raw = candidate.read_bytes()
        packed = zstd.ZstdCompressor(level=9, write_checksum=True).compress(raw)
        if zstd.ZstdDecompressor().decompress(packed) != raw:
            raise ValueError("Complete resource roundtrip failed")
        encoding = "zstandard" if len(packed) + 512 < len(raw) else "identity"
        options.append((len(packed) if encoding == "zstandard" else len(raw),
                        candidate, raw, packed if encoding == "zstandard" else raw, encoding))

    selected = None
    for _, candidate, raw, stored, encoding in sorted(options, key=lambda item: item[0]):
        witness = directory / sha(raw)
        try:
            result = compare(source, candidate, witness)
            source_pixels = read(witness / "source-pixels.json")
            candidate_pixels = read(witness / "candidate-pixels.json")
            validate_witness(result, source_pixels, candidate_pixels, source_hash, sha(raw))
            # Whole-page rounding does not imply that every clipped raster is
            # identical, so check actual figure regions independently as well.
            verified_crops = verify_changed_crops(source, raw, blocks, witness / "crops")
            selected = candidate, raw, stored, encoding, result, source_pixels, candidate_pixels, verified_crops
            break
        except (ValueError, RuntimeError, KeyError, FileNotFoundError) as exc:
            errors.append({"candidate": str(candidate), "error": str(exc)})
    if selected is None:
        write(directory / "failures.json", errors)
        raise ValueError("No complete resource passed page and figure checks")

    candidate, raw, stored, encoding, result, source_pixels, candidate_pixels, verified_crops = selected
    write(work / "visual-layer/source-pixels.json",
          read(directory / sha(raw) / "crops/source-pixels.json"))
    asset = put_object(package, stored, ".pdf.zst" if encoding == "zstandard" else ".pdf")
    if encoding == "zstandard":
        asset.update(encoding=encoding, uncompressed_bytes=len(raw), uncompressed_sha256=sha(raw))
    for block in blocks:
        if block.get("asset"):
            block["asset"] = {**asset, "format": "native_pdf_regions", "regions": block["regions"],
                              "pixel_exact_dpi": [144, 180, 216]}
    context = {"asset": {**asset, "format": "native_pdf_document"},
               "pages": [{k: page[k] for k in ["page", "bbox", "rotation"]}
                         for page in result["source_inventory"]["pages"]],
               "full_page_pixels_verified": True, "text_layer_exact": True,
               "verified_dpi": [144, 180, 216], "source_hash": source_hash, "container_hash": sha(raw),
               "witness_digest": sha({"source": source_pixels, "candidate": candidate_pixels})}
    return {"route": "verified_complete_native_container", "resource_bytes": len(stored),
            "native_selected": verified_crops, "retains_body_drawing": True,
            "native_source": str(candidate), "page_context": context, "whole_pages_verified": result["pages"],
            "semantic_grouping_verified": False, "rejected_candidates": errors}
