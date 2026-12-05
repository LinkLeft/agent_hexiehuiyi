"""Native chart resources without rasterizing vector charts or recompressing JPEGs.

Body text is stored in structured blocks. Its drawing commands can be removed from
the visual layer only outside every figure crop. Every retained crop must render
identically in isolated source/candidate renderer processes before selection.
"""
import argparse
import copy
import hashlib
import subprocess
import sys
from pathlib import Path

import fitz

from .store import read, write, sha, put_object
from ..conversion.extract import PDF_LOCK


def fingerprint(source, groups, output):
    records = {}
    with PDF_LOCK, fitz.open(source) as pdf:
        for block_id, regions in groups.items():
            values = []
            for region in regions:
                page = pdf[region["page"]-1]
                page.set_rotation(0)
                rect = fitz.Rect(region["bbox"])
                if rect.is_empty or not page.rect.contains(rect):
                    raise ValueError("Figure exceeds source geometry")
                for dpi in (144, 180, 216):
                    pix = page.get_pixmap(matrix=fitz.Matrix(dpi/72, dpi/72), clip=rect, alpha=False)
                    values.append({"dpi": dpi, "width": pix.width, "height": pix.height,
                                   "sha256": hashlib.sha256(pix.samples).hexdigest()})
            records[block_id] = values
    write(output, {"source_sha256": sha(Path(source).read_bytes()), "groups": records,
                   "renderer": fitz.VersionBind, "warnings": fitz.TOOLS.mupdf_warnings()})


def isolated_fingerprint(source, groups_file, output):
    result = subprocess.run([sys.executable, "-m", "research_agent.knowledge.visual_layer", "fingerprint",
                             str(Path(source).resolve()), str(Path(groups_file).resolve()), str(Path(output).resolve())],
                            cwd=Path(__file__).resolve().parents[2], capture_output=True, timeout=300)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace")[-2000:])
    return read(output)


def build(source, layouts, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pages = [read(p) for p in sorted(Path(layouts).glob("*.json"))]
    groups = {b["block_id"]: b["regions"] for p in pages for b in p["blocks"] if b["kind"] != "text" and not b.get("structured_verified")}
    if not groups:
        return {"status": "no_figures", "selected": None}
    write(output/"regions.json", groups)
    source_pixels = isolated_fingerprint(source, output/"regions.json", output/"source-pixels.json")
    removed = []
    with PDF_LOCK, fitz.open(source) as pdf:
        for layout in pages:
            page = pdf[layout["page"]-1]
            page.set_rotation(0)
            protected = [fitz.Rect(r["bbox"]) + (-1, -1, 1, 1) for rs in groups.values() for r in rs if r["page"] == layout["page"]]
            overlays = {a for block in layout["blocks"] if block.get("source_overlay") for a in block.get("atom_ids", [])}
            for atom in layout["atoms"]:
                # Rotated watermark glyphs may paint beyond their reported bbox.
                # Keep them intact, including those outside the selected region.
                if atom["id"] in overlays:
                    continue
                rect = fitz.Rect(atom["bbox"]) & page.rect
                if rect.is_empty or any(rect.intersects(r) for r in protected):
                    continue
                page.add_redact_annot(rect, fill=False, cross_out=False)
                removed.append({"page": layout["page"], "atom_id": atom["id"]})
            if any(x["page"] == layout["page"] for x in removed):
                page.apply_redactions(images=0, graphics=0, text=0)
        pdf.save(output/"native.pdf", garbage=4, deflate=True, use_objstms=1)
        try:
            pdf.subset_fonts()
            pdf.save(output/"subset.pdf", garbage=4, deflate=True, use_objstms=1)
        except Exception as exc:
            write(output/"subset-error.json", {"error": str(exc)})
    trials = []
    for filename in ("native.pdf", "subset.pdf"):
        path = output/filename
        if not path.exists(): continue
        pixels = isolated_fingerprint(path, output/"regions.json", output/(filename+".pixels.json"))
        changes = [key for key in groups if pixels["groups"].get(key) != source_pixels["groups"][key]]
        trials.append({"path": str(path.resolve()), "bytes": path.stat().st_size, "changed_groups": changes,
                       "pixel_exact": not changes})
    # A conservative candidate keeps original body drawing as well. It can win
    # when text redaction changes custom-font rendering. The retained duplication
    # is explicitly included in the package's resource byte count.
    with PDF_LOCK, fitz.open(source) as pdf:
        try:
            pdf.subset_fonts()
            path = output/"source-subset.pdf"
            pdf.save(path, garbage=4, deflate=True, use_objstms=1)
        except Exception as exc:
            write(output/"source-subset-error.json", {"error": str(exc)})
            path = None
    if path and path.exists():
        pixels = isolated_fingerprint(path, output/"regions.json", output/"source-subset.pdf.pixels.json")
        changes = [key for key in groups if pixels["groups"].get(key) != source_pixels["groups"][key]]
        trials.append({"path": str(path.resolve()), "bytes": path.stat().st_size, "changed_groups": changes,
                       "pixel_exact": not changes, "retains_body_drawing": True})
    valid = [t for t in trials if t["pixel_exact"]]
    selected = min(valid, key=lambda v: v["bytes"]) if valid else None
    result = {"status": "pixel_verified" if selected else "rejected", "selected": selected,
              "trials": trials, "removed_body_atom_count": len(removed), "groups": len(groups),
              "dpi": [144, 180, 216], "semantic_grouping_verified": False}
    write(output/"removed-body-atoms.json", removed)
    write(output/"result.json", result)
    return result


def choose_resources(source, layouts, work, package, blocks):
    """Choose by actual unique resource bytes; changed crops retain raster fallback.

    A native container is shared across figures, not copied into every block.
    The caller writes block JSON after selection and removes unreferenced objects.
    """
    directory = Path(work)/"visual-layer"
    signature = sha({"source": sha(Path(source).read_bytes()), "layouts":
        {p.name: sha(p.read_bytes()) for p in sorted(Path(layouts).glob("*.json"))}, "version": 4})
    record = directory/"selection.json"
    if record.exists() and read(record).get("signature") == signature:
        audit = read(record)["audit"]
    else:
        audit = build(source, layouts, directory)
        write(record, {"signature": signature, "audit": audit})
    figures = {b["block_id"]: b for b in blocks if "asset" in b}
    baseline = {b["asset"]["path"]: b["asset"]["bytes"] for b in figures.values()}
    base_bytes = sum(baseline.values())
    options = []
    for trial in audit.get("trials", []):
        import zstandard as zstd
        raw = Path(trial["path"]).read_bytes()
        compressed = zstd.ZstdCompressor(level=9, write_checksum=True).compress(raw)
        encoding = "zstandard" if len(compressed)+512 < len(raw) else "identity"
        stored = compressed if encoding == "zstandard" else raw
        if encoding == "zstandard" and zstd.ZstdDecompressor().decompress(stored) != raw:
            raise ValueError("Native resource compression roundtrip failed")
        failed = set(trial["changed_groups"])
        good = set(figures)-failed
        fallback = {b["asset"]["path"]: b["asset"]["bytes"] for k,b in figures.items() if k in failed}
        # Include conservative per-block metadata allowance before changing route.
        total = len(stored) + sum(fallback.values()) + len(good)*256
        if good and total < base_bytes:
            options.append((total, trial, good, stored, encoding, raw))
    if not options:
        return {"route": "separate_regions", "resource_bytes": base_bytes, "native_selected": 0,
                "crop_fidelity": "lossless_raster_at_180_dpi", "semantic_grouping_verified": False}
    _, trial, good, stored, encoding, raw = min(options, key=lambda x: x[0])
    asset = put_object(package, stored, ".pdf.zst" if encoding == "zstandard" else ".pdf")
    if encoding == "zstandard":
        asset.update(encoding=encoding, uncompressed_bytes=len(raw), uncompressed_sha256=sha(raw))
    for key in good:
        figures[key]["asset"] = {**asset, "format": "native_pdf_regions", "regions": figures[key]["regions"],
                                "pixel_exact_dpi": audit["dpi"]}
    actual = {b["asset"]["path"]: b["asset"]["bytes"] for b in figures.values()}
    return {"route": "native_visual_layer_with_verified_crops", "resource_bytes": sum(actual.values()),
            "baseline_resource_bytes": base_bytes, "native_selected": len(good),
            "raster_fallback": sorted(set(figures)-good), "native_source": Path(trial["path"]).name,
            "retains_body_drawing": trial.get("retains_body_drawing", False),
            "container_encoding": encoding, "container_uncompressed_bytes": len(raw), "container_stored_bytes": len(stored),
            "pixel_exact_dpi": audit["dpi"], "semantic_grouping_verified": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["fingerprint", "build"])
    parser.add_argument("source"); parser.add_argument("inputs"); parser.add_argument("output")
    args = parser.parse_args()
    if args.command == "fingerprint": fingerprint(args.source, read(args.inputs), args.output)
    else: print(build(args.source, args.inputs, args.output))


if __name__ == "__main__": main()
