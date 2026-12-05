"""Experimental complete-figure retrieval units; source blocks remain intact."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from ..knowledge.store import PageBlockReader,sha,write
from ..knowledge.retrieval import package_inventory,tokenize
from .index import entries
from .vector_codec import FLOAT32


def member_routes(manifest,blocks):
    """Only direct, unique, text-complete membership; no geometric guessing."""
    by_id={b['block_id']:b for b in blocks}
    texts={e['block_id']:e['text'] for e in entries(manifest,blocks)}
    owners={}
    for owner in blocks:
        if not owner.get('asset') or owner['block_id'] not in texts:continue
        for key in set(owner.get('member_ids',[])+owner.get('related_ids',[])+owner.get('context_ids',[])):
            if key==owner['block_id'] or key not in texts or by_id[key].get('asset'):continue
            # A member with other explicit/visual owners is ambiguous even if
            # only one parent's hint happens to repeat the literal string.
            declared=set(by_id[key].get('visual_evidence_ids',[]))-{key}
            if declared and declared!={owner['block_id']}:continue
            if texts[key] in texts[owner['block_id']]:owners.setdefault(key,set()).add(owner['block_id'])
    return {key:next(iter(values)) for key,values in owners.items() if len(values)==1}


def build_owner_index(source,target):
    source=Path(source).resolve();target=Path(target).resolve()
    if target.exists():raise ValueError('New experimental index version required')
    source_hash=sha(source.read_bytes());target.parent.mkdir(parents=True,exist_ok=True)
    removed=0;kept=0;vectors_removed=0;routes=[];doc_checks=[]
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as src,closing(sqlite3.connect(target)) as db:
        src.row_factory=sqlite3.Row;config=dict((r['key'],r['value']) for r in src.execute('SELECT * FROM config'))
        if config.get('vector_codec',FLOAT32)!=FLOAT32 or config.get('vector_storage','inline/1')!='inline/1':raise ValueError('Grouping requires original inline float32 vectors')
        for table in ['docs','entries','config']:
            db.execute(src.execute('SELECT sql FROM sqlite_master WHERE type=? AND name=?',('table',table)).fetchone()[0])
        db.executescript("""CREATE INDEX entries_doc ON entries(doc);
            CREATE VIRTUAL TABLE terms USING fts5(text,content='');
            CREATE VIRTUAL TABLE ocr_terms USING fts5(text,content='',tokenize='trigram');
            CREATE TABLE member_routes(doc TEXT,member TEXT,owner TEXT,PRIMARY KEY(doc,member));""")
        db.executemany('INSERT INTO config VALUES(?,?)',config.items())
        db.execute("INSERT OR REPLACE INTO config VALUES('retrieval_unit_policy','complete_visual_owner/1')")
        db.execute("INSERT OR REPLACE INTO config VALUES('unit_quality_gate','not_evaluated')")
        db.execute("INSERT OR REPLACE INTO config VALUES('fts_storage','contentless_rowid/1')")
        for doc in src.execute('SELECT * FROM docs ORDER BY id'):
            reader=PageBlockReader(doc['package'],json.loads(doc['acl'])[0])
            if reader.manifest_digest!=doc['manifest_digest'] or package_inventory(doc['package'])!=doc['inventory_digest']:
                raise ValueError('Stale source index')
            proposed=member_routes(reader.manifest,reader.read())
            indexed={r[0] for r in src.execute('SELECT DISTINCT block FROM entries WHERE doc=?',(doc['id'],))}
            mapping={k:v for k,v in proposed.items() if k in indexed and v in indexed}
            db.execute('INSERT INTO docs VALUES(?,?,?,?,?,?,?)',tuple(doc))
            for member,owner in sorted(mapping.items()):
                db.execute('INSERT INTO member_routes VALUES(?,?,?)',(doc['id'],member,owner))
                routes.append({'document_id':doc['id'],'member':member,'owner':owner})
            for entry in src.execute('SELECT * FROM entries WHERE doc=? ORDER BY rowid',(doc['id'],)):
                if entry['block'] in mapping:
                    removed+=1;vectors_removed+=len(entry['vector'] or b'');continue
                cursor=db.execute('INSERT INTO entries VALUES(?,?,?,?,?,?,?,?)',tuple(entry));rowid=cursor.lastrowid
                db.execute('INSERT INTO terms(rowid,text) VALUES(?,?)',(rowid,tokenize(entry['text'])))
                if 'ocr' in entry['provenance']:db.execute('INSERT INTO ocr_terms(rowid,text) VALUES(?,?)',(rowid,entry['text']))
                kept+=1
            reader.finish()
            if package_inventory(doc['package'])!=doc['inventory_digest']:raise ValueError('Source package changed during grouping')
            doc_checks.append({'document_id':doc['id'],'manifest_sha256':reader.manifest_digest,'inventory_digest':doc['inventory_digest']})
        for table in ['terms','ocr_terms']:db.execute(f"INSERT INTO {table}({table}) VALUES('optimize')")
        db.commit()
        # All retained rows are exact, including original float32 vectors.
        for entry in db.execute('SELECT * FROM entries'):
            if tuple(src.execute('SELECT * FROM entries WHERE id=?',(entry[0],)).fetchone())!=entry:
                raise ValueError('Retained evidence row changed')
        if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Invalid grouped index')
    if sha(source.read_bytes())!=source_hash:raise ValueError('Source index changed')
    result={'schema':'visual-unit-index-experiment/1','source':str(source),'target':str(target),
        'source_sha256':source_hash,'target_sha256':sha(target.read_bytes()),'before_bytes':source.stat().st_size,
        'after_bytes':target.stat().st_size,'retained_entries':kept,'removed_standalone_entries':removed,
        'removed_vector_bytes':vectors_removed,'member_routes':routes,'source_documents':doc_checks,
        'source_blocks_removed':0,'retained_rows_byte_identical':True,'production_acceptance':False,
        'quality_gate':'not_evaluated','notice':'Retrieval granularity changed; source blocks and images did not. Exact source-block recall and actual reader evidence coverage must be reported separately.'}
    write(str(target)+'.units.json',result);return result
