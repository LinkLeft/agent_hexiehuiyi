"""Build retrieval-only text for source-bound cover tables and composite figures."""
from collections import defaultdict
import json
from statistics import median

import fitz

from ..conversion.extract import PDF_LOCK
from ..knowledge.retrieval import tokenize
from ..knowledge.store import asset_bytes
from .context_index import _bounded_text, _CAPTION, _contained, _real_bbox, _same_column, _text, pack_context_vector


GROUNDED_REGION_POLICY = 'paired_rows_and_figures/1'
COVER_PAIRS_HINT = 'grounded_cover_pairs_hint'
COMPOSITE_HINT = 'grounded_composite_figure_hint'
COMPOSITE_OCR_HINT = 'grounded_composite_figure_ocr_hint'
GROUNDED_HINTS = frozenset({COVER_PAIRS_HINT, COMPOSITE_HINT, COMPOSITE_OCR_HINT})


def _valid_parts(blocks):
    return [block for block in blocks if not block.get('status')
            and not block.get('source_overlay') and _real_bbox(block)]


def _cell_rows(parts, rect):
    """Keep physically separate, complete cell strings on the same source line."""
    lines = []
    for word in sorted(parts, key=lambda p: ((p[1]+p[3])/2, p[0], p[4])):
        if lines:
            first = lines[-1][0]
            overlap = min(first[3], word[3]) - max(first[1], word[1])
            if overlap >= .7 * min(first[3]-first[1], word[3]-word[1]):
                lines[-1].append(word)
                continue
        lines.append([word])

    rows = []
    width = rect[2] - rect[0]
    for line in lines:
        line.sort(key=lambda word: word[0])
        gap_min = max(6, median(p[3]-p[1] for p in line))
        breaks = [i for i in range(1, len(line)) if line[i][0] - line[i-1][2] >= gap_min]
        if not 1 <= len(breaks) <= 8 or any(a[2] - b[0] > 1.0 for a, b in zip(line, line[1:])):
            continue
        parts = [line[lo:hi] for lo, hi in zip([0,*breaks],[*breaks,len(line)])]
        cells = [(part[0][0], part[-1][2], ' '.join(p[4] for p in part)) for part in parts]
        label = cells[0][2]
        if (line[0][0] > rect[0]+.42*width or not 1 <= len(label) <= 90
                or '@' in label or not any(c.isalpha() for c in label)
                or any(not 1 <= len(value) <= 60 for _, _, value in cells[1:])):
            continue
        rows.append(cells)
    return rows


def _same_columns(first, second, tolerance):
    return (len(first) == len(second) and first[0][2] != second[0][2]
            and abs(first[0][0] - second[0][0]) <= tolerance
            and all(min(abs(a[0]-b[0]),abs(a[1]-b[1])) <= tolerance for a, b in zip(first[1:],second[1:])))


def _table_rows(parts, rect):
    """Accept repeated native column alignments without filling absent cells."""
    rows = _cell_rows(parts, rect)
    width = rect[2] - rect[0]
    tolerance = min(7, max(3, .034*width))
    multi = [row for row in rows if len(row) > 2]
    grids = []
    for row in multi:
        aligned = [other for other in multi if other is row or _same_columns(row, other, tolerance)]
        if (len(aligned) >= 3
                and sum(any(any(c.isdigit() for c in cell[2]) for cell in other[1:]) for other in aligned) >= 2
                and all(_same_columns(a, b, tolerance) for i, a in enumerate(aligned) for b in aligned[i+1:])):
            grids.append(aligned)
    if grids:
        best = max(grids, key=lambda group: (len(group)*len(group[0]), len(group)))
        return [tuple(cell[2] for cell in row) for row in best]

    pairs = [row for row in rows if len(row) == 2 and row[1][0] >= rect[0]+.50*width]
    aligned = []
    for row in pairs:
        if any(_same_columns(row, other, tolerance) for other in pairs):
            aligned.append(tuple(cell[2] for cell in row))
    return list(dict.fromkeys(aligned))


def _verified_cover_words(package, manifest, tables):
    """Read native words only within the exact, retained first-page asset crops."""
    context = manifest.get('page_context') or {}
    same_source = manifest.get('source_hash') and context.get('source_hash') == manifest['source_hash']
    if not (same_source and context.get('text_layer_exact') is True
            and context.get('full_page_pixels_verified') is True) or manifest.get('omissions'):
        return {}
    grouped = defaultdict(list)
    for table in tables:
        asset = table['asset']
        box = [{'page': 1, 'bbox': table['bbox']}]
        if (asset.get('format') == 'native_pdf_regions' and asset.get('regions') == table.get('regions') == box
                and asset.get('sha256') == context['asset']['sha256']):
            grouped[asset['path']].append(table)
    result = {}
    for items in grouped.values():
        raw = asset_bytes(package, items[0]['asset'])
        with PDF_LOCK, fitz.open(stream=raw, filetype='pdf') as pdf:
            if not len(pdf):
                raise ValueError('Verified cover PDF contains no page')
            page = pdf[0]
            page.set_rotation(0)
            for table in items:
                rect = fitz.Rect(table['bbox'])
                if not rect.is_empty and page.rect.contains(rect):
                    words = page.get_text('words', clip=rect)
                    result[table['block_id']] = [p[:5] for p in words if p[4].strip()]
    return result


def _cover_representations(package, manifest, blocks):
    tables = [block for block in blocks if block.get('kind') == 'table' and block['page'] == 1
              and block.get('asset') and not (block.get('structured_verified') and block.get('table'))]
    if not tables:
        return
    native = _verified_cover_words(package, manifest, tables)
    located = [block for block in blocks if block['page'] == 1 and not block.get('asset')
               and block.get('extraction') != 'ocr_candidate' and block.get('text', '').strip()]
    for table in tables:
        key = table['block_id']
        rect = table['bbox']
        fields = [part for part in located if _contained(part['bbox'], rect)]
        exact_words = native.get(key) or [(*p['bbox'], _text(p)) for p in fields]
        rows = _table_rows(exact_words, rect)
        if len(rows) < 2:
            continue
        # The paired literals are a locator. Citation still requires the
        # original asset, including its units, footnotes and row relationships.
        names = [p for p in fields if p.get('role') in {'title', 'section_header'}
                 and p['bbox'][3] <= rect[1] + .35*(rect[3]-rect[1])]
        title, title_ids = _bounded_text(names, 160)
        source_ids = [key, *title_ids]
        if not native.get(key):
            source_ids.extend(p['block_id'] for p in fields if any(_text(p) in row for row in rows))
        text = '\n'.join([f'Cover table {title}'.strip(), *(' | '.join(row) for row in rows)])
        yield {'key':key, 'kind':table['kind'], 'role':'table_group', 'text':text,
               'provenance':COVER_PAIRS_HINT, 'source_ids':list(dict.fromkeys(source_ids))}


def _composite_representations(blocks, indexed):
    figures = []
    for block in blocks:
        rect = block['bbox']
        width, height = rect[2]-rect[0], rect[3]-rect[1]
        if (block['block_id'] not in indexed and len(_text(block)) < 12 and block.get('asset')
                and (block.get('kind') in {'chart','image'}
                     or block.get('kind') == 'unknown' and block.get('role') == 'figure')
                and width >= 90 and height >= 40 and width*height >= 6500):
            figures.append(block)

    by_owner = defaultdict(list)
    by_page = defaultdict(list)
    for part in blocks:
        if not part.get('asset') and _text(part):
            by_page[part['page']].append(part)
            for owner in part.get('visual_evidence_ids', []):
                by_owner[owner].append(part)

    for figure in figures:
        key = figure['block_id']
        rect = figure['bbox']
        regions = figure.get('regions') or [{'page':figure['page'],'bbox':rect}]
        explicit = set(figure.get('member_ids', ())) | set(figure.get('related_ids', ()))
        possible = {p['block_id']:p for p in by_owner[key]
                    if p['block_id'] in explicit or set(p['visual_evidence_ids']) == {key}}
        for region in regions:
            for part in by_page[region['page']]:
                if part['block_id'] in explicit:
                    possible[part['block_id']] = part
        enclosed = sorted((p for p in possible.values() if any(r['page'] == p['page']
                           and _contained(p['bbox'], r['bbox']) for r in regions)),
                          key=lambda p: (p['page'], p['bbox'][1], p['bbox'][0], p['block_id']))
        body, body_ids = _bounded_text(enclosed, 950)
        if len(body) < 12:
            continue

        # A literal exhibit caption immediately preceding this figure can
        # locate the region. It is not attached to the evidence relationship.
        captions = [p for p in by_page[figure['page']] if not p.get('ocr_candidate_text')
                    and _CAPTION.search(_text(p)) and len(_text(p)) <= 150
                    and 0 <= rect[1]-p['bbox'][3] <= 18 and _same_column(p['bbox'], rect)]
        labels = []
        if len(captions) == 1:
            caption = captions[0]
            matches = [f for f in figures if f['page'] == figure['page']
                       and 0 <= f['bbox'][1]-caption['bbox'][3] <= 18
                       and _same_column(caption['bbox'], f['bbox'])]
            if len(matches) == 1:
                labels.append(caption)
        title, title_ids = _bounded_text(labels, 160)
        included = set(body_ids)
        ocr = any(p.get('ocr_candidate_text') for p in enclosed if p['block_id'] in included)
        yield {'key':key, 'kind':figure['kind'], 'role':'visual_group',
               'text':'\n'.join(part for part in (title, body) if part),
               'provenance':COMPOSITE_OCR_HINT if ocr else COMPOSITE_HINT,
               'source_ids':[key, *title_ids, *body_ids]}


def grounded_representations(package, manifest, blocks, indexed):
    """Return exact source pointers and separate, unverified retrieval text."""
    if manifest.get('omissions'):
        return
    blocks = _valid_parts(blocks)
    yield from _cover_representations(package, manifest, blocks)
    yield from _composite_representations(blocks, indexed)


def insert_grounded_context(db, document_id, package, manifest, blocks, models=None, shared_vectors=False):
    indexed = {key for key, in db.execute('SELECT DISTINCT block FROM entries WHERE doc=?', (document_id,))}
    rows = list(grounded_representations(package, manifest, blocks, indexed))
    vectors = models.encode([row['text'] for row in rows]) if models and rows else [None] * len(rows)
    counts = defaultdict(int)
    for row, vector in zip(rows, vectors, strict=True):
        packed = pack_context_vector(db, vector, shared_vectors)
        # The distinct representation resolves to the original, stable block ID.
        key = row['key']
        text = row['text']
        provenance = row['provenance']
        rowid = db.execute('INSERT INTO entries VALUES (?,?,?,?,?,?,?,?)',
                           (f'{document_id}:{key}:grounded', document_id, key, row['kind'],
                            text, provenance, 1, packed)).lastrowid
        db.execute('INSERT INTO terms(rowid,text) VALUES(?,?)', (rowid, tokenize(text)))
        if provenance == COMPOSITE_OCR_HINT:
            db.execute('INSERT INTO ocr_terms(rowid,text) VALUES(?,?)', (rowid, text))
        db.execute('INSERT INTO entry_context VALUES(?,?,?,?)',
                   (rowid, row['role'], text, json.dumps(row['source_ids'])))
        db.execute('INSERT INTO context_terms(rowid,text) VALUES(?,?)', (rowid, tokenize(text)))
        counts[provenance] += 1
    return dict(counts)

