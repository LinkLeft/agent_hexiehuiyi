"""Page and region storage experiments with source-bound raster witnesses."""
import copy
import io
from collections import defaultdict
from pathlib import Path

import fitz
import zstandard as zstd
from PIL import Image, ImageDraw

from .group_revision import raw_blocks
from .store import asset_bytes, put_blocks, put_object, read_blocks, sha, size, write
from .workflow import package_hash


DPI = (144, 180, 216)


def pixels(page, rect, dpi=180):
    page.set_rotation(0)
    if rect is not None and (rect.is_empty or not page.rect.contains(rect)):
        raise ValueError('Invalid source crop geometry')
    return page.get_pixmap(dpi=dpi, alpha=False, clip=rect)


def pixel_record(pixmap):
    return {'width': pixmap.width, 'height': pixmap.height, 'pixels_sha256': sha(pixmap.samples)}


def source_rules(pdf, blocks, fixed_pages):
    """Record explicit geometric triggers and benchmark-driven full-page overrides."""
    regions = defaultdict(list)
    multiregion = set()
    for block in blocks:
        if not block.get('asset'):
            continue
        block_regions = block.get('regions', [])
        pages = {r['page'] for r in block_regions}
        if len(pages) > 1:
            multiregion.update(pages)
        for region in block_regions:
            regions[region['page']].append(fitz.Rect(region['bbox']))

    rows = []
    for number, page in enumerate(pdf, 1):
        page.set_rotation(0)
        area = page.rect.get_area()
        local = regions[number]
        images = [fitz.Rect(image['bbox']) & page.rect for image in page.get_image_info()]
        native_chars = len(page.get_text().strip())
        reasons = list(fixed_pages.get(number, []))
        if native_chars < 100 and any(r.get_area() >= 0.65 * area for r in images):
            reasons.append('full_scan_without_reliable_native_text')
        if number in multiregion:
            reasons.append('cross_page_evidence_group')
        if any(r.get_area() >= 0.9 * area for r in local):
            reasons.append('page_scale_visual_region')
        # If no existing crop covers an important image, do not assume that
        # the text blocks or the partial crops can reproduce the image.
        unowned = [list(r) for r in images if r.get_area() >= 0.02 * area and
                   not any((r & protected).get_area() >= .995 * r.get_area() for protected in local)]
        if unowned:
            reasons.append('significant_source_image_lacks_complete_crop')
        rows.append({'page':number, 'action':'whole_page' if reasons else 'crops_and_blocks',
                     'reasons':sorted(set(reasons)), 'native_chars_in_baseline_pdf':native_chars,
                     'protected_region_count':len(local), 'unowned_image_bounds':unowned})
    return rows, regions


def native_asset(destination, raw, file_format):
    compressed = zstd.ZstdCompressor(level=19, write_checksum=True).compress(raw)
    result = put_object(destination, compressed, '.zst')
    return {**result, 'format':file_format, 'encoding':'zstandard',
            'uncompressed_sha256':sha(raw), 'uncompressed_bytes':len(raw)}


def blank_page(pdf, page):
    stream = pdf.get_new_xref()
    pdf.update_object(stream, '<<>>')
    pdf.update_stream(stream, b'')
    page.set_contents(stream)
    pdf.xref_set_key(page.xref, 'Resources', '<<>>')
    pdf.xref_set_key(page.xref, 'Annots', 'null')


def native_subset(baseline, retained):
    """Keep page numbering/geometry stable. Blank slots have no source artwork."""
    with fitz.open(stream=baseline, filetype='pdf') as pdf:
        for number, page in enumerate(pdf, 1):
            if number not in retained:
                blank_page(pdf, page)
        return pdf.tobytes(garbage=4, deflate=True, use_objstms=1)


def prune_native_pages(baseline, retained, page_regions):
    """Remove unprotected ordinary text in chart pages while keeping vector art.

    Unlike a raster crop, this variant conservatively retains drawing/image
    operations outside the protected crops. The public reader exposes only
    figure clips on these pages. Pixel witnesses determine whether this variant
    can be used, and retained draw resources remain included in byte counts.
    """
    removed_lines = 0
    with fitz.open(stream=baseline, filetype='pdf') as pdf:
        for number, page in enumerate(pdf, 1):
            if number in retained:
                continue
            rotation = page.rotation
            page.set_rotation(0)
            protected = [r + (-1, -1, 1, 1) for r in page_regions[number]]
            if not protected:
                blank_page(pdf, page)
                page.set_rotation(rotation)
                continue
            # Use whole line boxes only when clear of every protected group;
            # leave vertical/watermarked text whose drawing box can be atypical.
            text = page.get_text('dict', flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
            deleted = 0
            for block in text['blocks']:
                for line in block.get('lines', []):
                    if tuple(line['dir']) != (1.0, 0.0):
                        continue
                    rect = fitz.Rect(line['bbox']) & page.rect
                    if rect.is_empty or any(rect.intersects(item) for item in protected):
                        continue
                    page.add_redact_annot(rect, fill=False, cross_out=False)
                    deleted += 1
            if deleted:
                page.apply_redactions(images=0, graphics=0, text=0)
                removed_lines += deleted
            page.set_rotation(rotation)
        return pdf.tobytes(garbage=4, deflate=True, use_objstms=1), removed_lines


def crop_canvas(pdf, regions):
    crops = []
    for region in regions:
        crop = pixels(pdf[region['page']-1], fitz.Rect(region['bbox']))
        crops.append(Image.frombytes('RGB', (crop.width, crop.height), crop.samples))
    if len(crops) == 1:
        return crops[0]
    canvas = Image.new('RGB', (max(im.width for im in crops), sum(im.height+28 for im in crops)), 'white')
    draw = ImageDraw.Draw(canvas)
    top = 0
    for region, crop in zip(regions, crops):
        draw.text((4, top+5), f'Source page {region["page"]} / separate source region', fill='black')
        canvas.paste(crop, (0, top+28))
        top += crop.height+28
    return canvas


def store_lossless(destination, image):
    choices = []
    for extension, kwargs in [('webp', {'lossless':True, 'method':6}), ('png', {'optimize':True})]:
        stream = io.BytesIO()
        image.save(stream, format=extension.upper(), **kwargs)
        raw = stream.getvalue()
        with Image.open(io.BytesIO(raw)) as restored:
            if restored.size != image.size or restored.convert('RGB').tobytes() != image.tobytes():
                raise ValueError(f'{extension} pixel equality did not hold')
        choices.append((len(raw), extension, raw))
    _, extension, raw = min(choices)
    return {**put_object(destination, raw, '.'+extension), 'format':'lossless_180dpi_region',
            'pixel_exact_dpi':[180], 'width':image.width, 'height':image.height,
            'pixels_sha256':sha(image.tobytes())}


def facts_view(blocks):
    """Keep every extracted string, numeric literal, geometry, and relationship."""
    return [{k:v for k,v in block.items() if k != 'asset'} for block in blocks]


def build_selective_package(source, destination, source_pdf, fixed_pages=None, native_prune=False):
    source, destination, source_pdf = map(Path, (source,destination,source_pdf))
    if destination.exists():
        raise ValueError('Use a new independent destination')
    manifest, blocks = raw_blocks(source)
    if manifest.get('omissions'):
        raise ValueError('This experiment cannot restore omitted content')
    source_hash = manifest['source_hash']
    before_hash = package_hash(source)
    source_before = source_pdf.read_bytes()
    if sha(source_before) != source_hash:
        raise ValueError('Different original PDF')
    context = manifest['page_context']
    baseline_raw = asset_bytes(source, context['asset'])
    principal = manifest['acl'][0]
    output = copy.deepcopy(manifest)
    page_geometry = {p['page']:p for p in context['pages']}
    witnesses = {'full_pages':{}, 'regions':{}, 'original_composite_180dpi':{}}

    with fitz.open(stream=baseline_raw, filetype='pdf') as baseline, fitz.open(stream=source_before, filetype='pdf') as original:
        policy, page_regions = source_rules(baseline, blocks, fixed_pages or {})
        retained = {r['page'] for r in policy if r['action'] == 'whole_page'}
        removed_lines = 0
        if len(retained) == len(baseline):
            raw = baseline_raw
        elif native_prune:
            raw, removed_lines = prune_native_pages(baseline_raw, retained, page_regions)
        else:
            raw = native_subset(baseline_raw, retained)
        retained_asset = native_asset(destination, raw, 'native_pdf_document')
        next_blocks = copy.deepcopy(blocks)
        verification_failures = []
        with fitz.open(stream=raw, filetype='pdf') as candidate:
            for number in sorted(retained):
                pages = [original[number-1], baseline[number-1], candidate[number-1]]
                proof = []
                for dpi in DPI:
                    records = [pixel_record(pixels(page, None, dpi)) for page in pages]
                    equal = records[0] == records[1] == records[2]
                    proof.append({'dpi':dpi, 'original':records[0], 'baseline':records[1],
                                  'candidate':records[2], 'equal':equal})
                    if not equal:
                        verification_failures.append({'page':number,'dpi':dpi,'issue':'full_page_pixels_changed'})
                witnesses['full_pages'][str(number)] = proof

            for before, after in zip(blocks, next_blocks):
                if 'asset' not in before:
                    continue
                regions = before['regions']
                old_asset = before['asset']
                if old_asset['sha256'] != context['asset']['sha256'] or old_asset['format'] != 'native_pdf_regions':
                    raise ValueError('This experiment requires shared native source regions')
                key = before['block_id']
                native = native_prune or all(r['page'] in retained for r in regions)
                if native:
                    after['asset'] = {**retained_asset, 'format':'native_pdf_regions',
                                      'regions':regions,'pixel_exact_dpi':list(DPI)}
                else:
                    reference = crop_canvas(baseline, regions)
                    ref_source = crop_canvas(original, regions)
                    equal = reference.size == ref_source.size and reference.tobytes() == ref_source.tobytes()
                    witnesses['original_composite_180dpi'][key] = {'equal':equal, 'regions':regions,
                        'original_sha256':sha(ref_source.tobytes()), 'baseline_sha256':sha(reference.tobytes())}
                    if not equal:
                        verification_failures.append({'block_id':key,'dpi':180,'issue':'baseline_crop_differs_from_original'})
                    after['asset'] = {**store_lossless(destination, reference), 'regions':regions}
                # A native reference inherits complete-page availability but
                # its clipping geometry gets an independent pixel witness.
                if native:
                    rows = []
                    for region in regions:
                        n, rect = region['page'], fitz.Rect(region['bbox'])
                        for dpi in DPI:
                            records = [pixel_record(pixels(d[n-1], rect, dpi)) for d in (original,baseline,candidate)]
                            equal = records[0] == records[1] == records[2]
                            rows.append({'page':n,'bbox':region['bbox'],'dpi':dpi,'original':records[0],
                                         'baseline':records[1],'candidate':records[2],'equal':equal})
                            if not equal:
                                verification_failures.append({'block_id':key,'dpi':dpi,'issue':'native_crop_pixels_changed'})
                    witnesses['regions'][key] = rows
    output['page_context'] = {**context, 'asset':retained_asset,
        'pages':[page_geometry[n] for n in sorted(retained)], 'coverage':'selected_pages',
        'whole_document_pixels_verified':False, 'full_page_pixels_verified':not any('page' in x for x in verification_failures),
        'verified_dpi':list(DPI), 'container_hash':sha(raw),
        'witness_digest':sha(witnesses), 'text_layer_exact':None}
    resource_route = ('selected_whole_pages_and_pruned_native_regions/1' if native_prune
                      else 'selected_native_pages_and_lossless_figure_crops/1')
    output.update(version=manifest['version']+1, previous_package_hash=before_hash, status='needs_review',
                  resource_route=resource_route)
    by_id = {b['block_id']:b for b in next_blocks}
    for page in output['pages']:
        page['object'] = put_blocks(destination, [by_id[key] for key in page['block_ids']])
    write(destination/'manifest.json',output)
    _, candidate_blocks = raw_blocks(destination)
    if facts_view(candidate_blocks) != facts_view(blocks) or facts_view(read_blocks(source, principal=principal)) != facts_view(read_blocks(destination, principal=principal)):
        raise ValueError('Structured content, public read result, or text changed')
    if package_hash(source) != before_hash or sha(source_pdf.read_bytes()) != source_hash:
        raise ValueError('Source changed during experiment')
    immutable_keys = ['document_id','acl','source_hash','figure_ids','omissions','cross_page_owners']
    if any(manifest.get(key) != output.get(key) for key in immutable_keys):
        raise ValueError('Evidence identity or permission changed')
    audit = {'document_id':manifest['document_id'], 'title':manifest['title'],
             'source':str(source.resolve()),'candidate':str(destination.resolve()),'source_pdf':str(source_pdf.resolve()),
             'source_package_bytes':size(source),'candidate_bytes':size(destination),'original_pdf_bytes':len(source_before),
             'source_package_hash':before_hash,'candidate_package_hash':package_hash(destination),'source_hash':source_hash,
             'page_policy':policy,'total_pages':len(policy),'whole_pages_retained':sorted(retained),
             'structured_blocks_retained':len(blocks),'identical_structured_evidence':True,
             'figure_groups':sum('asset' in b for b in blocks),'native_crop_groups':len(witnesses['regions']),
             'lossless_raster_crop_groups':len(witnesses['original_composite_180dpi']),
             'resource_route':resource_route, 'redacted_ordinary_text_lines':removed_lines,
             'visual_witness_failures':verification_failures,'semantic_acceptance':False,
             'production_acceptance':False,'generation_api_calls':0,'witness_digest':sha(witnesses),
             'source_pdf_required_at_read_time':False}
    write(destination.parent/'pixel-witness.json',witnesses)
    write(destination.parent/'experiment.json',audit)
    return audit
