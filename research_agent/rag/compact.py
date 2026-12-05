"""Lossless immutable migration: remove FTS content copies, retain postings."""
import sqlite3
from contextlib import closing
from pathlib import Path
from ..knowledge.store import sha,write


def compact_fts(source,target):
    source=Path(source).resolve();target=Path(target).resolve()
    if target.exists():raise ValueError('New index version required')
    before=sha(source.read_bytes());target.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as src,closing(sqlite3.connect(target)) as db:
        config=dict(src.execute('SELECT key,value FROM config'))
        if config.get('fts_storage')=='contentless_rowid/1':raise ValueError('Index already uses contentless FTS')
        src.backup(db)
        for table,tokenizer in [('terms',''),('ocr_terms',",tokenize='trigram'")]:
            # Copy the actual old token stream, not a newly tokenized variant.
            rows=src.execute(f'SELECT e.rowid,t.text FROM {table} t JOIN entries e ON e.id=t.id')
            db.execute(f'DROP TABLE {table}')
            db.execute(f"CREATE VIRTUAL TABLE {table} USING fts5(text,content=''{tokenizer})")
            db.executemany(f'INSERT INTO {table}(rowid,text) VALUES(?,?)',rows)
            db.execute(f"INSERT INTO {table}({table}) VALUES('optimize')")
            db.execute(f"INSERT INTO {table}({table}) VALUES('integrity-check')")
        db.execute("INSERT OR REPLACE INTO config VALUES('fts_storage','contentless_rowid/1')")
        db.commit();db.execute('VACUUM')
        # Embeddings, source text and all document/scope metadata must be exact.
        counts={}
        for table in ['docs','entries']:
            left=src.execute(f'SELECT rowid,* FROM {table} ORDER BY id');right=db.execute(f'SELECT rowid,* FROM {table} ORDER BY id')
            count=0
            while True:
                a=left.fetchmany(256);b=right.fetchmany(256)
                if a!=b:raise ValueError(f'Lossless migration changed {table}')
                if not a:break
                count+=len(a)
            counts[table]=count
        if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Invalid migrated index')
    if sha(source.read_bytes())!=before:raise ValueError('Source index changed during migration')
    result={'source':str(source),'target':str(target),'source_sha256':before,'target_sha256':sha(target.read_bytes()),
        'before_bytes':source.stat().st_size,'after_bytes':target.stat().st_size,'identical_tables':counts,
        'lossless_scope':'All entries including float32 vectors and native text, all document metadata; original FTS token streams.',
        'query_equivalence':'requires separate query regression','production_acceptance':False}
    write(str(target)+'.migration.json',result);return result
