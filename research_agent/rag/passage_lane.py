"""Add a bounded native-passage search lane while keeping the source index intact."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from ..knowledge.retrieval import package_inventory, tokenize
from ..knowledge.store import PageBlockReader, sha, write
from .passage_index import native_passage_hints


PASSAGE_LANE = 'bounded_native/1'


def add_passage_lane(source, target):
    """Append a separate Porter/BM25 lane, retaining source row IDs and payloads."""
    source, target = Path(source).resolve(), Path(target).resolve()
    if target.exists():
        raise ValueError('Use a fresh target for passage ranking')
    digest = sha(source.read_bytes())
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix='passage-lane-', suffix='.sqlite3', dir=target.parent, delete=False) as file:
        working = Path(file.name)
    count = 0
    try:
        with closing(sqlite3.connect(source.as_uri()+'?mode=ro', uri=True)) as old, closing(sqlite3.connect(working)) as db:
            config = dict(old.execute('SELECT key,value FROM config'))
            if (config.get('contextual_retrieval') != 'source_roles/1'
                    or config.get('native_passages') or config.get('passage_ranking')):
                raise ValueError('Start from the original contextual index')
            old.backup(db)
            db.executescript("""
                CREATE TABLE passage_context(rowid INTEGER PRIMARY KEY,
                    terms TEXT NOT NULL,source_ids TEXT NOT NULL);
                CREATE VIRTUAL TABLE passage_terms USING fts5(text,content='',tokenize='porter unicode61');
            """)
            for did, path, manifest, inventory, acl in old.execute(
                    'SELECT id,package,manifest_digest,inventory_digest,acl FROM docs ORDER BY id'):
                reader = PageBlockReader(path, json.loads(acl)[0])
                if reader.manifest_digest != manifest or package_inventory(path) != inventory:
                    raise ValueError('Evidence package changed during passage indexing')
                entries = dict(old.execute('SELECT block,min(rowid) FROM entries WHERE doc=? GROUP BY block', (did,)))
                for block, terms, ids in native_passage_hints(reader.read()):
                    if block not in entries:
                        continue
                    rowid = entries[block]
                    db.execute('INSERT INTO passage_context VALUES(?,?,?)', (rowid, terms, json.dumps(ids)))
                    db.execute('INSERT INTO passage_terms(rowid,text) VALUES(?,?)', (rowid, tokenize(terms)))
                    count += 1
                reader.finish()
                if package_inventory(path) != inventory:
                    raise ValueError('Evidence package objects changed during passage indexing')
            db.execute("INSERT INTO passage_terms(passage_terms) VALUES('optimize')")
            db.execute("INSERT INTO passage_terms(passage_terms) VALUES('integrity-check')")
            db.execute('INSERT INTO config VALUES(?,?)', ('passage_ranking', PASSAGE_LANE))
            db.commit()
            if db.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('Passage index integrity check failed')
            # No rebuild or VACUUM changes the rowids that existing FTS tables reference.
            for table in ('docs', 'entries', 'entry_context', 'shared_vectors'):
                if old.execute('SELECT 1 FROM sqlite_master WHERE name=?', (table,)).fetchone() is None:
                    continue
                left = old.execute(f'SELECT rowid,* FROM {table} ORDER BY rowid')
                right = db.execute(f'SELECT rowid,* FROM {table} ORDER BY rowid')
                while rows := left.fetchmany(256):
                    if rows != right.fetchmany(256):
                        raise ValueError(f'Unexpected change to {table}')
                if right.fetchone() is not None:
                    raise ValueError(f'Unexpected additional rows in {table}')
        if sha(source.read_bytes()) != digest:
            raise ValueError('Source index changed during passage indexing')
        if target.exists():
            raise ValueError('Passage target became occupied')
        working.rename(target)
    finally:
        working.unlink(missing_ok=True)
    result = {'schema': 'passage-retrieval-index/1', 'source_sha256': digest,
              'index_sha256': sha(target.read_bytes()), 'before_bytes': source.stat().st_size,
              'after_bytes': target.stat().st_size, 'passage_rows': count,
              'policy': PASSAGE_LANE, 'source_payloads_preserved': True, 'adopted': False}
    write(str(target)+'.passage-lane.json', result)
    return result
