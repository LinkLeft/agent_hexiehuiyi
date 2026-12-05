"""Location-based search hints that keep the original evidence block binding."""
import hashlib
import json
import re
import struct
from collections import defaultdict

from ..knowledge.retrieval import tokenize


_MONTH = r'(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)'
_DATE = re.compile(rf'\b(?:{_MONTH}\.?\s+\d{{1,2}},?\s+20\d{{2}}|\d{{1,2}}\s+{_MONTH}\.?\s+20\d{{2}}|20\d{{2}}\s*(?:[-/.]\s*\d{{1,2}}\s*[-/.]\s*\d{{1,2}}|年\s*\d{{1,2}}月\s*\d{{1,2}}日))\b', re.I)
_CLOCK = re.compile(r'\b\d{1,2}\s*:\s*\d{2}\s*(?:[ap]\.?m\.?)?\s*(?:UTC|GMT|HKT|[ECMP][DS]T|CET|CEST|JST|IST|SGT)\b', re.I)
_CAPTION = re.compile(r'^\s*(?:exhibit|fig(?:ure)?\.?|table|chart)\s*[a-z]?\d+\b|^\s*(?:表|图)\s*\d+', re.I)
_NOTE = re.compile(r'^\s*(?:source|note|notes)\s*[:：]|^\s*(?:来源|注)\s*[:：]', re.I)
_ROLES = {
    'publication_line': 'report publication date published time time zone cover as printed 报告 发布 日期 时间 时区',
    'table_group': 'table tabular data exhibit header rows columns 表格 行列 表头',
    'visual_group': 'figure exhibit chart graphic 图表 图形',
    'section_heading': '',
}


def _text(block):
    return ' '.join((block.get('text') or block.get('ocr_candidate_text') or '').split())


def _same_column(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    return overlap >= 0.62 * min(a[2] - a[0], b[2] - b[0])


def _contained(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height >= 0.85 * (a[2] - a[0]) * (a[3] - a[1])


def _bounded_text(blocks, maximum):
    texts = []
    seen = set()
    used_ids = []
    length = 0
    for block in blocks:
        text = _text(block)
        if not text or text.casefold() in seen:
            continue
        room = maximum - length
        if room <= 0:
            break
        texts.append(text[:room])
        seen.add(text.casefold())
        used_ids.append(block['block_id'])
        length += len(texts[-1]) + 1
    return ' '.join(texts), used_ids


def _real_bbox(block):
    rect = block.get('bbox')
    return rect if rect and rect[2] > rect[0] and rect[3] > rect[1] else None


def contextual_hints(blocks):
    """Yield local, literal source context with no inferred values or relationships."""
    by_page = defaultdict(list)
    by_id = {}
    for block in blocks:
        rect = _real_bbox(block)
        if block.get('source_overlay') or block.get('status') or rect is None:
            continue
        by_id[block['block_id']] = block
        by_page[block['page']].append(block)

    for block in by_id.values():
        key = block['block_id']
        own = _text(block)
        rect = block['bbox']
        page = by_page[block['page']]
        width = rect[2] - rect[0]
        height = rect[3] - rect[1]
        is_table = block.get('kind') == 'table'
        labelled_visual = block.get('kind') in {'image', 'chart'} or (block.get('kind') == 'unknown' and len(own) >= 12)
        is_visual = bool(block.get('asset')) and (is_table or (labelled_visual and width >= 90 and height >= 40 and width * height >= 6500))

        if block['page'] == 1 and rect[1] <= 155 and len(own) <= 170 and _DATE.search(own) and (
                _CLOCK.search(own) or block.get('role') == 'page_header' or len(own) < 50):
            # A locate-only hint. The date and time must still be verified in the block.
            yield key, 'publication_line', [key], own, None
            continue

        if is_visual:
            region = block.get('regions') or [{'page': block['page'], 'bbox': rect}]
            explicit = list(dict.fromkeys(block.get('member_ids', []) + block.get('related_ids', []) + block.get('context_ids', [])))
            linked = [by_id[k] for k in explicit if k != key and k in by_id and _text(by_id[k])]
            contained = []
            for area in region:
                for part in by_page[area['page']]:
                    if part['block_id'] == key or (not _text(part)) or part.get('asset'):
                        continue
                    if _contained(part['bbox'], area['bbox']):
                        contained.append(part)
            contained.sort(key=lambda p: (p.get('role') != 'section_header', p['page'], p['bbox'][1], p['bbox'][0]))

            nearby = []
            for part in page:
                text = _text(part)
                other = part['bbox']
                if key == part['block_id'] or not 5 <= len(text) <= 420 or not _same_column(other, rect):
                    continue
                gap = rect[1] - other[3]
                heading = part.get('role') == 'section_header' or _CAPTION.search(text)
                note = _NOTE.search(text) and 0 <= other[1] - rect[3] <= 18
                if (heading and 0 <= gap <= 155) or note:
                    nearby.append((abs(gap if heading else other[1] - rect[3]), part))
            local = [p for _, p in sorted(nearby, key=lambda row: (row[0], row[1]['block_id']))[:3]]

            # Nearby labels are for ranking only. Bare regions need actual
            # enclosed or explicitly linked text, not a speculative title.
            visible, visible_ids = _bounded_text(contained + linked, 740)
            if not own and not visible:
                continue
            context, local_ids = _bounded_text(local + contained + linked, 720)
            if own and not context:
                continue
            key_ids = list(dict.fromkeys([key] + local_ids + visible_ids))
            combined = ' '.join(x for x in (context, own[:1250] if own else '') if x)
            extra = {'text': visible, 'ocr': any(by_id[i].get('ocr_candidate_text') for i in visible_ids)} if not own and visible else None
            yield key, 'table_group' if is_table else 'visual_group', key_ids, combined, extra

        elif block.get('role') == 'section_header' and own:
            # Match a short section title alongside literal same-column data labels
            # that immediately follow. This retains the title as its own raw hit.
            following = [p for p in page if p['block_id'] != key and _text(p)
                         and _same_column(rect, p['bbox']) and 0 <= p['bbox'][1] - rect[3] <= 36
                         and p.get('role') not in {'section_header', 'page_header', 'page_footer'}]
            if following:
                following.sort(key=lambda p: (p['bbox'][1], p['bbox'][0]))
                context, addresses = _bounded_text(following[:4], 275)
                if context:
                    yield key, 'section_heading', [key, *addresses], f'{own} {context}', None


def create_context_schema(db):
    db.executescript('''CREATE TABLE entry_context(rowid INTEGER PRIMARY KEY,role TEXT NOT NULL,
            terms TEXT NOT NULL,source_ids TEXT NOT NULL);
        CREATE VIRTUAL TABLE context_terms USING fts5(text,content='');''')
    db.executemany('INSERT INTO config VALUES (?,?)', [
        ('contextual_retrieval', 'source_roles/1'), ('first_pass_ranking', 'semantic_blocks/1')])


def pack_context_vector(db, vector, shared_vectors):
    if vector is None:
        return None
    packed = struct.pack(f'<{len(vector)}f', *vector)
    if not shared_vectors:
        return packed
    digest = hashlib.sha256(packed).digest()
    match = db.execute('SELECT id FROM shared_vectors WHERE digest=? AND vector=?', (digest, packed)).fetchone()
    if match:
        return match[0]
    return db.execute('INSERT INTO shared_vectors(digest,vector) VALUES(?,?)', (digest, packed)).lastrowid


def insert_context(db, document_id, blocks, models=None, shared_vectors=False):
    rows = dict(db.execute('SELECT block,min(rowid) FROM entries WHERE doc=? GROUP BY block', (document_id,)))
    hints = list(contextual_hints(blocks))
    by_id = {b['block_id']: b for b in blocks}
    blank = [(key, extra) for key, _, _, _, extra in hints if key not in rows and extra]
    vectors = models.encode([item['text'] for _, item in blank]) if models and blank else [None] * len(blank)
    for (key, extra), vector in zip(blank, vectors, strict=True):
        packed = pack_context_vector(db, vector, shared_vectors)
        kind = by_id[key].get('kind', 'unknown')
        provenance = 'visual_search_hint_with_ocr' if extra['ocr'] else 'visual_search_hint'
        row = db.execute('INSERT INTO entries VALUES (?,?,?,?,?,?,?,?)',
                         (f'{document_id}:{key}:0', document_id, key, kind, extra['text'], provenance, 1, packed)).lastrowid
        rows[key] = row
        # This extra entry also participates in the original lexical/vector routes.
        db.execute('INSERT INTO terms(rowid,text) VALUES(?,?)', (row, tokenize(extra['text'])))
        if extra['ocr']:
            db.execute('INSERT INTO ocr_terms(rowid,text) VALUES(?,?)', (row, extra['text']))

    count = defaultdict(int)
    for key, role, source_ids, context, _ in hints:
        rowid = rows.get(key)
        if rowid is None:
            continue
        terms = ' '.join(x for x in (_ROLES[role], context) if x)
        db.execute('INSERT INTO entry_context VALUES(?,?,?,?)', (rowid, role, terms, json.dumps(source_ids)))
        db.execute('INSERT INTO context_terms(rowid,text) VALUES(?,?)', (rowid, tokenize(terms)))
        count[role] += 1
    return dict(count), len(blank)
