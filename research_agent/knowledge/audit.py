"""Reproducible mechanical checks, explicitly separate from semantic acceptance."""
import argparse
import collections
import re
from pathlib import Path

from .store import read, write, sha, read_blocks, size, asset_bytes
from .workflow import package_hash
from ..conversion.render import numbers


def normalized(text):
    return re.sub(r"\s+", "", text)


def document_audit(document):
    document = Path(document)
    job = read(document/"job.json")
    if job.get("full_context_revision"):
        from .full_context import audit_revision
        return audit_revision(document)
    if job.get("evidence_group_revision"):
        from .group_revision import audit_revision
        return audit_revision(document)
    if job.get("representation_revision") and (document/"normalization-audit.json").exists():
        from .overprint import audit_revision
        return audit_revision(document)
    package = document/"candidate"
    blocks = {b["block_id"]: b for b in read_blocks(package)}
    missing, changed, numeric_changes, coverage_issues = [], [], [], []
    source_atoms = native_characters = numeric_literals = 0
    primitive_count = 0
    ocr = []
    for path in sorted((document/"layout").glob("*.json")):
        page = read(path)
        coverage_issues.extend({"page": page["page"], **x} for x in page["coverage_issues"])
        atoms = {a["id"]: a for a in page["atoms"] if a["text"].strip()}
        source_atoms += len(atoms)
        primitive_count += len(page["primitives"])
        owners = collections.Counter()
        for layout_block in page["blocks"]:
            key = layout_block["block_id"]
            block = blocks.get(key)
            if block is None:
                missing.append(key); continue
            owners.update(a for a in block.get("atom_ids", []) if a in atoms)
            text = " ".join(atoms[a]["text"] for a in block.get("atom_ids", []) if a in atoms)
            native_characters += len(normalized(text))
            numeric_literals += sum(numbers(text).values())
            if block.get("atom_ids"):
                if normalized(text) != normalized(block.get("text", "")):
                    changed.append(key)
                if numbers(text) != numbers(block.get("text", "")):
                    numeric_changes.append(key)
            elif block.get("extraction") == "ocr_candidate":
                ocr.append(key)
        for key in atoms:
            if owners[key] != 1:
                missing.append({"atom": key, "count": owners[key]})
    corrupted = []
    referenced = {}
    manifest = read(package/"manifest.json")
    whole_pages_verified = 0
    if manifest.get("page_context"):
        from .page_audit import compare
        from .full_context import validate_witness
        context = manifest["page_context"]
        obj = context["asset"]; referenced[obj["path"]] = obj
        raw = asset_bytes(package, obj)
        page_work = document/"work/audit/full-pages"
        page_work.mkdir(parents=True, exist_ok=True)
        decoded_page = page_work/"container.pdf"
        decoded_page.write_bytes(raw)
        full = compare(job["source_path"], decoded_page, page_work)
        validate_witness(full, read(page_work/"source-pixels.json"), read(page_work/"candidate-pixels.json"),
                         job["source_hash"], sha(raw))
        expected_pages = [{k: p[k] for k in ["page", "bbox", "rotation"]}
                          for p in full["source_inventory"]["pages"]]
        if context["pages"] != expected_pages or context["source_hash"] != job["source_hash"] or context["container_hash"] != sha(raw):
            raise ValueError("Full-page context mapping differs from source")
        whole_pages_verified = full["pages"]
    for page in manifest["pages"]:
        obj = page["object"]; referenced[obj["path"]] = obj
    for block in blocks.values():
        if "asset" in block:
            obj = block["asset"]; referenced[obj["path"]] = obj
    for ref, obj in referenced.items():
        path = package/ref
        if not path.exists() or path.stat().st_size != obj["bytes"] or sha(path.read_bytes()) != obj["sha256"]:
            corrupted.append(ref)
    pixels_file = document/"work/visual-layer/source-pixels.json"
    source_pixels = read(pixels_file)["groups"] if pixels_file.exists() else {}
    pixel_confirmed, pixel_unknown = [], []
    native_containers = {}
    from .visual_layer import isolated_fingerprint
    # One clean renderer process per native container, independently of source.
    for block in blocks.values():
        asset = block.get("asset", {})
        if asset.get("format") == "native_pdf_regions":
            native_containers.setdefault(asset["path"], {})[block["block_id"]] = asset["regions"]
    for i, (path, groups) in enumerate(native_containers.items()):
        regions = document/"work/audit"/f"container-{i}-regions.json"
        write(regions, groups)
        asset = next(b["asset"] for b in blocks.values() if b.get("asset", {}).get("path") == path)
        decoded = document/"work/audit"/f"container-{i}.pdf"
        decoded.write_bytes(asset_bytes(package, asset))
        actual = isolated_fingerprint(decoded, regions, regions.with_name(f"container-{i}-pixels.json"))
        for key in groups:
            (pixel_confirmed if actual["groups"][key] == source_pixels.get(key) else pixel_unknown).append(key)
    # Raster fallback is checked against original 180 DPI pixels, not encoded bytes.
    from PIL import Image
    for block in blocks.values():
        asset = block.get("asset")
        if not asset or asset.get("format") == "native_pdf_regions": continue
        key = block["block_id"]
        source = [p for p in source_pixels.get(key, []) if p["dpi"] == 180]
        path = package/asset["path"]
        if len(source) == 1 and path.suffix.lower() in {".png", ".webp", ".jpg", ".jpeg"}:
            image = Image.open(path).convert("RGB")
            expected = source[0]
            if image.size == (expected["width"], expected["height"]) and sha(image.tobytes()) == expected["sha256"]:
                pixel_confirmed.append(key); continue
        pixel_unknown.append(key)
    result = {"document_id": job["document_id"], "original_bytes": job["original_bytes"],
              "package_bytes": size(package), "package_sha256": package_hash(package),
              "source_hash_unchanged": sha(Path(job["source_path"]).read_bytes()) == job["source_hash"],
              "native_atoms": source_atoms, "native_characters": native_characters, "numeric_literals": numeric_literals,
              "drawing_primitives": primitive_count, "unowned_or_missing": missing,
              "native_text_changed": changed, "numeric_literals_changed": numeric_changes,
              "coverage_issues": coverage_issues, "corrupted_objects": corrupted,
              "figure_count": len(manifest["figure_ids"]), "pixel_verified_figures": pixel_confirmed,
              "pixel_unverified_figures": pixel_unknown, "unverified_ocr_blocks": ocr,
              "figure_group_semantics_verified": False, "fact_relationships_verified": False,
              "ai_reading_quality_verified": False, "quality_accepted": False}
    result["whole_pages_verified"] = whole_pages_verified
    result["mechanical_checks_passed"] = bool(result["source_hash_unchanged"] and not
        (missing or changed or numeric_changes or coverage_issues or corrupted or pixel_unknown))
    write(document/"mechanical-audit.json", result)
    return result


def batch_audit(batch):
    batch = Path(batch)
    results = []
    jobs = read(batch/"batch.json")["jobs"]
    for p in jobs:
        folder = Path(read(p)["folder"])
        if (folder/"candidate/manifest.json").exists():
            results.append(document_audit(folder))
    result = {"documents": results, "expected_documents": len(jobs), "complete": len(results) == len(jobs),
              "mechanical_checks_passed": len(results) == len(jobs) and bool(results) and all(r["mechanical_checks_passed"] for r in results),
              "scope": "native text/number literals, drawing ownership, selected crop pixels and object hashes",
              "quality_accepted": False, "actual_reclaimed_bytes": 0}
    write(batch/"mechanical-audit.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch")
    args = parser.parse_args()
    result = batch_audit(args.batch)
    print({"documents": len(result["documents"]), "mechanical_checks_passed": result["mechanical_checks_passed"]})
