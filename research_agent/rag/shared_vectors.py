"""Lossless sharing of byte-identical float32 vectors in immutable indexes."""
from pathlib import Path
from contextlib import closing
import hashlib
import sqlite3
from ..knowledge.store import sha,write
from .vector_codec import FLOAT32


def share_vectors(source,target):
    source=Path(source).resolve();target=Path(target).resolve()
    if target.exists():raise ValueError('New index version required')
    before=sha(source.read_bytes());target.parent.mkdir(parents=True,exist_ok=True)
    unique={};count=0;original_bytes=0
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as src:
        config=dict(src.execute('SELECT key,value FROM config'))
        if config.get('vector_storage','inline/1')!='inline/1' or config.get('vector_codec',FLOAT32)!=FLOAT32:
            raise ValueError('Sharing requires original inline float32 vectors')
        with closing(sqlite3.connect(target)) as db:
            src.backup(db)
            db.execute('CREATE TABLE shared_vectors(id INTEGER PRIMARY KEY,digest BLOB NOT NULL,vector BLOB NOT NULL)')
            for key,blob in src.execute('SELECT id,vector FROM entries ORDER BY rowid'):
                if blob is None:continue
                if not isinstance(blob,bytes) or not blob or len(blob)%4:raise ValueError('Invalid source float32 vector')
                if blob not in unique:
                    vector_id=len(unique)+1;unique[blob]=vector_id
                    db.execute('INSERT INTO shared_vectors VALUES(?,?,?)',(vector_id,hashlib.sha256(blob).digest(),blob))
                db.execute('UPDATE entries SET vector=? WHERE id=?',(unique[blob],key))
                count+=1;original_bytes+=len(blob)
            db.execute("INSERT OR REPLACE INTO config VALUES('vector_storage','shared_float32/1')")
            db.commit();db.execute('VACUUM')
            # Verify source text, provenance, references, row IDs and vectors
            # after compaction, not just total counts or aggregate metrics.
            query='SELECT e.rowid,e.id,e.doc,e.block,e.kind,e.text,e.provenance,e.requires_vision,v.vector FROM entries e LEFT JOIN shared_vectors v ON v.id=e.vector ORDER BY e.id'
            original=src.execute('SELECT rowid,* FROM entries ORDER BY id')
            restored=db.execute(query)
            while True:
                a=original.fetchmany(256);b=restored.fetchmany(256)
                if a!=b:raise ValueError('Shared-vector round trip changed entries or row associations')
                if not a:break
            if list(src.execute('SELECT * FROM docs ORDER BY id'))!=list(db.execute('SELECT * FROM docs ORDER BY id')):
                raise ValueError('Document scope metadata changed')
            for table in ['terms','ocr_terms']:db.execute(f"INSERT INTO {table}({table}) VALUES('integrity-check')")
            if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Invalid shared index')
    if sha(source.read_bytes())!=before:raise ValueError('Source index changed')
    result={'schema':'shared-vector-index/1','source':str(source),'target':str(target),'source_sha256':before,
        'target_sha256':sha(target.read_bytes()),'before_bytes':source.stat().st_size,'after_bytes':target.stat().st_size,
        'vector_references':count,'unique_vectors':len(unique),'original_vector_payload_bytes':original_bytes,
        'shared_vector_payload_bytes':sum(len(v) for v in unique),'all_source_rows_restored_exactly':True,
        'vector_precision':'original float32 bytes','production_acceptance':False,'query_validation':'pending'}
    write(str(target)+'.shared.json',result);return result
