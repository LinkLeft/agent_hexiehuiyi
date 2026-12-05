"""Typed evidence entries with unverified OCR retrieval hints kept separate."""
import json,sqlite3,struct
from contextlib import closing
from pathlib import Path
from ..knowledge.store import read,write,read_blocks,get_document_manifest,sha
from ..knowledge.retrieval import tokenize,package_inventory
from ..knowledge.workflow import package_hash
from ..knowledge.evidence_binding import validate_binding
from .contracts import validate_metadata
from .context_index import create_context_schema,insert_context
from .grounded_regions import GROUNDED_REGION_POLICY, insert_grounded_context
from .vector_codec import FLOAT32

def entries(manifest,blocks):
    by_id={b['block_id']:b for b in blocks}
    for b in blocks:
        if b.get('source_overlay'):continue
        kind=b.get('kind','unknown');visual=bool(b.get('asset') or b.get('requires_vision'))
        text=b.get('text','');provenance='native_text'
        if b.get('extraction')=='ocr_candidate':
            text=b.get('ocr_candidate_text','');kind='ocr_hint';visual=True;provenance='unverified_ocr'
        if b.get('asset'):
            ids=list(dict.fromkeys([b['block_id'],*b.get('member_ids',[]),*b.get('related_ids',[]),*b.get('context_ids',[])]))
            parts=[];unverified=False
            for key in ids:
                member=by_id.get(key,{})
                if member.get('source_overlay'):continue
                value=member.get('text') or member.get('ocr_candidate_text','')
                if value.strip():parts.append(value)
                unverified|=bool(member.get('ocr_candidate_text'))
            text='\n'.join(dict.fromkeys(parts));provenance='visual_search_hint_with_ocr' if unverified else 'visual_search_hint'
        if kind=='table' and b.get('structured_verified') and b.get('table'):
            table=b['table'];count=table.get('header_rows',1)
            header='\n'.join(' | '.join('' if v is None else str(v) for v in row) for row in table['rows'][:count])
            text='\n'.join(header+'\n'+' | '.join('' if v is None else str(v) for v in row) for row in table['rows'][count:])
            provenance='verified_table';visual=False
        if not text.strip():continue
        yield {'block_id':b['block_id'],'kind':kind,'text':text,'provenance':provenance,
               'requires_vision':visual,'page':b.get('page'),'visual_ids':b.get('visual_evidence_ids',[])}

def build(database,packages,metadata=None,models=None,experimental=False,*,contextual=False,grounded_regions=False):
    if grounded_regions and not contextual:
        raise ValueError('Source-bound regions require a contextual index')
    database=Path(database);metadata=metadata or {}
    if database.exists():raise ValueError('New index version required')
    database.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(database);counts={};recorded=[];context_rows={};added=0
    pending_grounded=[]
    try:
        db.executescript('''CREATE TABLE docs(id TEXT PRIMARY KEY,package TEXT,manifest_digest TEXT,inventory_digest TEXT,metadata TEXT,acl TEXT,status TEXT);
        CREATE TABLE entries(id TEXT PRIMARY KEY,doc TEXT,block TEXT,kind TEXT,text TEXT,provenance TEXT,requires_vision INTEGER,vector BLOB);
        CREATE INDEX entries_doc ON entries(doc);
        CREATE VIRTUAL TABLE terms USING fts5(text,content='');
        CREATE VIRTUAL TABLE ocr_terms USING fts5(text,content='',tokenize='trigram');
        CREATE TABLE config(key TEXT PRIMARY KEY,value TEXT);''')
        db.executemany('INSERT INTO config VALUES(?,?)',[('schema','investment-rag-index/1'),('mode','hybrid' if models else 'lexical_only'),
            ('model_signature',models.signature if models else 'none'),('metadata_hash',sha(metadata)),('rerank_enabled','false'),('ocr_substring','trigram/1'),('fts_storage','contentless_rowid/1')])
        if contextual:create_context_schema(db)
        for package in packages:
            package=Path(package).resolve();m=get_document_manifest(package);did=m['document_id'];digest=package_hash(package)
            accepted=package.parent/'accepted.json';valid=accepted.exists() and read(accepted).get('package_hash')==digest
            if not valid and not experimental:raise ValueError('Candidate packages require explicit experimental mode')
            meta=validate_metadata(metadata.get(did,{}))
            if meta.get('publication_verified'):
                for proof in meta['publication_evidence']:validate_binding(package,proof,principal=m['acl'][0])
            meta={**meta,'title':m.get('title',''),'ingested_at':m.get('source_post_time'),
                  'date_status':'source_verified' if meta.get('publication_verified') else 'unknown_or_unverified'}
            inventory=package_inventory(package)
            db.execute('INSERT INTO docs VALUES(?,?,?,?,?,?,?)',(did,str(package),sha(m),inventory,json.dumps(meta,ensure_ascii=False),json.dumps(m['acl']),'accepted' if valid else 'candidate'))
            doc_count=0
            blocks=read_blocks(package,principal=m['acl'][0])
            for entry in entries(m,blocks):
                parts=list(models.chunks(entry['text'])) if models else [entry['text'][i:i+600] for i in range(0,len(entry['text']),600)]
                vectors=models.encode(parts) if models else [None]*len(parts)
                for number,(part,vector) in enumerate(zip(parts,vectors)):
                    key=did+':'+entry['block_id']+':'+str(number)
                    blob=struct.pack(f'{len(vector)}f',*vector) if vector is not None else None
                    cursor=db.execute('INSERT INTO entries VALUES(?,?,?,?,?,?,?,?)',(key,did,entry['block_id'],entry['kind'],part,entry['provenance'],int(entry['requires_vision']),blob))
                    rowid=cursor.lastrowid
                    db.execute('INSERT INTO terms(rowid,text) VALUES(?,?)',(rowid,tokenize(part)))
                    if 'ocr' in entry['provenance']:db.execute('INSERT INTO ocr_terms(rowid,text) VALUES(?,?)',(rowid,part))
                    counts[entry['kind']]=counts.get(entry['kind'],0)+1;doc_count+=1
            if contextual:
                roles, new_rows=insert_context(db,did,blocks,models)
                for key,value in roles.items():context_rows[key]=context_rows.get(key,0)+value
                added+=new_rows;doc_count+=new_rows
            if sha(get_document_manifest(package))!=sha(m) or package_inventory(package)!=inventory:raise ValueError('Source changed during indexing')
            record={'document_id':did,'package':str(package),'package_hash':digest,'entries':doc_count,'metadata':meta}
            recorded.append(record)
            if grounded_regions:
                pending_grounded.append((record, package, sha(m), inventory, m['acl'][0]))
        if grounded_regions:
            grounded = _append_grounded_regions(db, pending_grounded, models)
        db.commit()
    except Exception:
        db.close();database.unlink(missing_ok=True);raise
    db.close()
    result={'schema':'investment-rag-index/1','database':str(database.resolve()),'bytes':database.stat().st_size,
            'counts':counts,'documents':recorded,'mode':'hybrid' if models else 'lexical_only','model_signature':models.signature if models else None,
            'index_sha256':sha(database.read_bytes()),'production_acceptance':False}
    if contextual:result.update(contextual_retrieval='source_roles/1',context_rows=context_rows,added_visual_rows=added)
    if grounded_regions:
        result.update(grounded_region_index=GROUNDED_REGION_POLICY, grounded_region_rows=grounded,
                      added_grounded_rows=sum(grounded.values()))
    write(str(database)+'.manifest.json',result)
    return result


def _append_grounded_regions(db, pending, models, shared_vectors=False):
    db.execute('INSERT INTO config VALUES(?,?)', ('grounded_region_index', GROUNDED_REGION_POLICY))
    counts = {}
    for record, package, manifest_digest, inventory, principal in pending:
        manifest = get_document_manifest(package)
        if sha(manifest) != manifest_digest or package_inventory(package) != inventory:
            raise ValueError('Document changed before indexing its source-bound regions')
        blocks = read_blocks(package, principal=principal)
        new_rows = insert_grounded_context(db, record['document_id'], package, manifest, blocks, models, shared_vectors)
        for key, value in new_rows.items():
            counts[key] = counts.get(key, 0) + value
        record['entries'] += sum(new_rows.values())
        if sha(get_document_manifest(package)) != manifest_digest or package_inventory(package) != inventory:
            raise ValueError('Document changed while indexing its source-bound regions')
    return counts


def augment_context(source,target,models=None,*,grounded_regions=False):
    """Add lexical context and optional source-bound rows, preserving original entries."""
    source=Path(source).resolve();target=Path(target).resolve()
    if target.exists():raise ValueError('New index version required')
    if not source.is_file():raise ValueError('Source index must exist')
    target.parent.mkdir(parents=True,exist_ok=True)
    before=sha(source.read_bytes());counts={};added=0
    pending_grounded=[]
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)) as src:
        config=dict(src.execute('SELECT key,value FROM config'))
        if (config.get('schema')!='investment-rag-index/1' or config.get('fts_storage')!='contentless_rowid/1'
                or config.get('contextual_retrieval') or config.get('retrieval_unit_policy')
                or config.get('vector_codec',FLOAT32)!=FLOAT32
                or config.get('vector_storage','inline/1') not in {'inline/1','shared_float32/1'}):
            raise ValueError('Expected a baseline typed index with original vectors and contentless FTS')
        if (getattr(models,'signature','none'))!=config['model_signature']:
            raise ValueError('Matching embedding model required for contextual visual entries')
        try:
            with closing(sqlite3.connect(target)) as db:
                src.backup(db);create_context_schema(db)
                docs=list(db.execute('SELECT id,package,manifest_digest,inventory_digest,acl FROM docs ORDER BY id'))
                original=db.execute('SELECT count(*) FROM entries').fetchone()[0]
                for did,path,manifest_digest,inventory,acl in docs:
                    package=Path(path)
                    manifest=get_document_manifest(package)
                    if sha(manifest)!=manifest_digest or package_inventory(package)!=inventory:
                        raise ValueError('Stale document in original index: '+did)
                    blocks=read_blocks(package,principal=json.loads(acl)[0])
                    roles, new_rows=insert_context(db,did,blocks,models,config.get('vector_storage')=='shared_float32/1')
                    for role,count in roles.items():counts[role]=counts.get(role,0)+count
                    added+=new_rows
                    if sha(get_document_manifest(package))!=manifest_digest or package_inventory(package)!=inventory:
                        raise ValueError('Source changed during contextual indexing: '+did)
                    if grounded_regions:
                        pending_grounded.append(({'document_id':did, 'entries':0}, package, manifest_digest,
                                                 inventory, json.loads(acl)[0]))
                if grounded_regions:
                    grounded = _append_grounded_regions(db, pending_grounded, models,
                                                        config.get('vector_storage') == 'shared_float32/1')
                for table in ['terms','ocr_terms','context_terms']:db.execute(f"INSERT INTO {table}({table}) VALUES ('integrity-check')")
                if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise ValueError('Invalid contextual index')
                db.commit()
                tables=['docs','entries']
                if config.get('vector_storage')=='shared_float32/1':tables.append('shared_vectors')
                for table in tables:
                    query=f'SELECT rowid,* FROM {table} ORDER BY rowid'
                    augmented=db.execute(query)
                    if any(old!=augmented.fetchone() for old in src.execute(query)):
                        raise ValueError('Original records changed during index augmentation: '+table)
                if sha(source.read_bytes())!=before:
                    raise ValueError('Original index changed during contextual augmentation')
        except Exception:
            target.unlink(missing_ok=True);raise
    result={'schema':'contextual-rag-index/1','database':str(target),'source_sha256':before,
            'index_sha256':sha(target.read_bytes()),'before_bytes':source.stat().st_size,'bytes':target.stat().st_size,
            'original_entries_preserved':original,'added_visual_rows':added,'context_rows':counts,
            'policy':'source_roles/1','production_acceptance':False}
    if grounded_regions:
        result.update(grounded_region_index=GROUNDED_REGION_POLICY, grounded_region_rows=grounded,
                      added_grounded_rows=sum(grounded.values()))
    write(str(target)+'.context.json',result)
    return result
