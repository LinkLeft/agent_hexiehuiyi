"""Bounded native passage context for an immutable first-pass index."""
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from ..knowledge.retrieval import package_inventory, tokenize
from ..knowledge.store import PageBlockReader, sha, write


_QUESTION = re.compile(r'\bQ\d+\s*:\s*([^?]{12,330}\?)', re.I)
_TOP_LIST = re.compile(r'\b(?:top|bottom)\s+\d+\b', re.I)
_MAG7 = re.compile(r'\b(?:mag\s*7|magnificent\s+seven)\b', re.I)
_OUTSIDE = re.compile(r'\b(?:outside of|excluding|excludes)\b', re.I)
_SLOPE = re.compile(r'\b(?:positive|negative)\s+slope\b', re.I)


def _same_column(a, b):
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    return overlap >= .73 * min(a[2] - a[0], b[2] - b[0])


def _native(block):
    if block.get('source_overlay') or block.get('status') or block.get('extraction') == 'ocr_candidate':
        return ''
    if block.get('kind') != 'text' or block.get('asset') or block.get('role') in {'page_header','page_footer'}:
        return ''
    return ' '.join(block.get('text', '').split())


def _aliases(text):
    hints = []
    if _TOP_LIST.search(text):
        hints.append('ranking rank ranked largest smallest')
    if _MAG7.search(text):
        hints.append('Mag7 Mag 7 Magnificent Seven')
    if _OUTSIDE.search(text):
        hints.append('excluding excludes outside of')
    if _SLOPE.search(text):
        hints.append('slope interpretation trend line chart scatter plot')
    return ' '.join(hints)


def native_passage_hints(blocks):
    """Use only continuation-sized gaps or the preceding same-column heading.

    The extra text is an index hint, retaining the ID and payload of each
    original block. It does not certify a table or rewrite an interview answer.
    """
    pages = {}
    for block in blocks:
        box = block.get('bbox')
        text = _native(block)
        if text and box and box[2] > box[0] and box[3] > box[1]:
            pages.setdefault(block['page'], []).append((block, text))
    for rows in pages.values():
        rows.sort(key=lambda row: (row[0]['bbox'][1], row[0]['bbox'][0], row[0]['block_id']))
        for block, text in rows:
            box = block['bbox']
            role = block.get('role')
            siblings = [(b, t) for b, t in rows if b['block_id'] != block['block_id'] and _same_column(box, b['bbox'])]
            extras = []
            headings = [(b, t) for b, t in siblings if b.get('role') == 'section_header'
                        and 0 <= box[1] - b['bbox'][3] <= 250 and len(t) <= 180]
            if headings and role != 'section_header':
                h, heading = max(headings, key=lambda pair: pair[0]['bbox'][3])
                extras.append((h['block_id'], heading))
            if role not in {'list_item','section_header','caption','footnote'}:
                previous = [(b, t) for b, t in siblings if b.get('role') not in {'list_item','section_header','caption','footnote'}
                            and 0 <= box[1] - b['bbox'][3] <= 14 and not _QUESTION.match(text)]
                following = [(b, t) for b, t in siblings if b.get('role') not in {'list_item','section_header','caption','footnote'}
                             and 0 <= b['bbox'][1] - box[3] <= 14 and not _QUESTION.match(t)]
                # For short PDF fragments use the closest two literal lines
                # on both sides. For a long block its own text remains primary.
                if len(text) <= 360:
                    previous.sort(key=lambda pair: -pair[0]['bbox'][3])
                    following.sort(key=lambda pair: pair[0]['bbox'][1])
                    for other, fragment in previous[:2] + following[:2]:
                        match = _QUESTION.search(fragment)
                        if match:
                            fragment = f'{match[1]} {fragment[-200:]}'
                        elif other['bbox'][3] <= box[1]:
                            fragment = fragment[-240:]
                        extras.append((other['block_id'], fragment[:360]))
            aliases = _aliases(text)
            if not (extras or aliases):
                continue
            words = ' '.join([text[:850], aliases, *(value for _, value in extras)]).strip()
            yield block['block_id'], words, [block['block_id'], *(key for key, _ in extras)]


def add_passage_context(source, target):
    """Rebuild only the auxiliary FTS lane in a versioned copy."""
    source = Path(source).resolve()
    target = Path(target).resolve()
    if target.exists():
        raise ValueError('Use a fresh index for passage context')
    source_digest = sha(source.read_bytes())
    source_uri = source.as_uri() + '?mode=ro'
    changed = 0
    with closing(sqlite3.connect(source_uri, uri=True)) as old:
        config = dict(old.execute('SELECT key,value FROM config'))
        if config.get('contextual_retrieval') != 'source_roles/1' or config.get('native_passages'):
            raise ValueError('Expected the base contextual index')
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with closing(sqlite3.connect(target)) as db:
                old.backup(db)
                for did, path, digest, inventory, acl in old.execute(
                        'SELECT id,package,manifest_digest,inventory_digest,acl FROM docs ORDER BY id'):
                    reader = PageBlockReader(path, json.loads(acl)[0])
                    if reader.manifest_digest != digest or package_inventory(path) != inventory:
                        raise ValueError('Evidence package changed during passage augmentation')
                    entries = dict(old.execute('SELECT block,min(rowid) FROM entries WHERE doc=? GROUP BY block', (did,)))
                    for block, terms, ids in native_passage_hints(reader.read()):
                        if block not in entries:
                            continue
                        rowid = entries[block]
                        prior = db.execute('SELECT role,terms,source_ids FROM entry_context WHERE rowid=?', (rowid,)).fetchone()
                        if prior:
                            role, text, source_ids = prior
                            merged = f'{text} {terms}'
                            ids = list(dict.fromkeys([*json.loads(source_ids), *ids]))
                        else:
                            role, merged = 'native_passage', terms
                        db.execute('INSERT OR REPLACE INTO entry_context VALUES(?,?,?,?)', (rowid,role,merged,json.dumps(ids)))
                        changed += 1
                    reader.finish()
                    if package_inventory(path) != inventory:
                        raise ValueError('Package objects changed during passage augmentation')
                db.execute('DROP TABLE context_terms')
                db.execute("CREATE VIRTUAL TABLE context_terms USING fts5(text,content='',tokenize='porter unicode61')")
                db.executemany('INSERT INTO context_terms(rowid,text) VALUES(?,?)',
                               ((rowid, tokenize(terms)) for rowid, terms in db.execute('SELECT rowid,terms FROM entry_context')))
                db.execute("INSERT INTO context_terms(context_terms) VALUES('optimize')")
                db.execute("INSERT INTO config VALUES('native_passages','bounded_same_column/1')")
                db.commit()
                db.execute('VACUUM')
                for table in ('docs','entries','shared_vectors'):
                    if old.execute(f"SELECT 1 FROM sqlite_master WHERE name='{table}'").fetchone():
                        a = old.execute(f'SELECT * FROM {table} ORDER BY rowid')
                        b = db.execute(f'SELECT * FROM {table} ORDER BY rowid')
                        while True:
                            pair = (a.fetchmany(256), b.fetchmany(256))
                            if pair[0] != pair[1]:
                                raise ValueError(f'Unexpected change to {table}')
                            if not pair[0]:
                                break
        except Exception:
            target.unlink(missing_ok=True)
            raise
    if sha(source.read_bytes()) != source_digest:
        raise ValueError('Original index changed')
    result = {'source_sha256': source_digest, 'index_sha256': sha(target.read_bytes()), 'bytes': target.stat().st_size,
              'before_bytes': source.stat().st_size, 'augmented_blocks': changed, 'source_payloads_preserved': True,
              'policy': 'bounded_same_column/1', 'production_acceptance': False}
    write(str(target) + '.passages.json', result)
    return result
