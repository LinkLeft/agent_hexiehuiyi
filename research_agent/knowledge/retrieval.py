"""Local ACL-filtered hybrid retrieval; model adapters do not generate answers."""
import json
import heapq
import math
import re
import sqlite3
import struct
import time
from contextlib import closing
from pathlib import Path

from .store import read, write, sha, read_blocks, get_document_manifest, authorize, evidence_closure, PageBlockReader
from .workflow import package_hash

EMBEDDER = "intfloat/multilingual-e5-small"
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def package_inventory(package):
    """Cheap immutable-package change detector, not a content integrity proof.

    Manifest and accessed objects get cryptographic checks separately. Unread
    objects with maliciously restored size/mtime require a full offline audit.
    """
    root=Path(package);items=[]
    for path in sorted(root.rglob('*')):
        if path.is_file():
            stat=path.stat();items.append((path.relative_to(root).as_posix(),stat.st_size,stat.st_mtime_ns))
    return sha(items)


def tokenize(text):
    import jieba
    return " ".join(x.lower() for x in jieba.cut(text) if re.search(r"\w", x))


class LocalModels:
    def __init__(self, cache=None):
        import os
        import importlib.util
        if importlib.util.find_spec("hf_transfer") is None:
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        from sentence_transformers import SentenceTransformer, CrossEncoder
        import torch
        torch.set_num_threads(4)
        def location(repo):
            local = Path(cache)/repo.split("/")[-1] if cache else None
            return str(local.resolve()) if local and (local/"download-provenance.json").exists() else repo
        self.embedder = SentenceTransformer(location(EMBEDDER), cache_folder=cache, device="cpu", trust_remote_code=False)
        self.reranker = CrossEncoder(location(RERANKER), cache_dir=cache, device="cpu", trust_remote_code=False)
        self.tokenizer = self.embedder.tokenizer
        self.signature = sha({"embedder": EMBEDDER, "reranker": RERANKER,
                              "embedding_revision": self.embedder[0].auto_model.config._commit_hash,
                              "local_provenance": [read(Path(cache)/repo.split("/")[-1]/"download-provenance.json")
                                  for repo in (EMBEDDER, RERANKER) if cache and (Path(cache)/repo.split("/")[-1]/"download-provenance.json").exists()]})

    def chunks(self, text, limit=400):
        # Offset mappings preserve exact original substrings, including punctuation.
        tokens = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        for start in range(0, len(tokens), limit):
            part = tokens[start:start+limit]
            yield text[part[0][0]:part[-1][1]]

    def encode(self, texts, query=False):
        prefix = "query: " if query else "passage: "
        return self.embedder.encode([prefix+t for t in texts], normalize_embeddings=True, show_progress_bar=False).tolist()

    def rerank(self, query, texts):
        tokenizer = self.reranker.tokenizer
        query_tokens = tokenizer(query, add_special_tokens=False)["input_ids"]
        if len(query_tokens) > 128:
            raise ValueError("Query exceeds 128 reranker tokens; split the question explicitly")
        capacity = min(512, self.reranker.max_length or 512)-len(query_tokens)-8
        windows, owners = [], []
        for i, text in enumerate(texts):
            offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            for start in range(0, len(offsets), capacity):
                part = offsets[start:start+capacity]
                windows.append((query, text[part[0][0]:part[-1][1]]))
                owners.append(i)
        scores = [-math.inf]*len(texts)
        if windows:
            for owner, score in zip(owners, self.reranker.predict(windows)):
                scores[owner] = max(scores[owner], float(score))
        return scores


def create_index(database, packages, models=None, allow_candidates=False):
    database = Path(database)
    if database.exists():
        raise ValueError("Build a new index version; do not mutate a live index")
    database.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(database)
    try:
        db.executescript('''CREATE TABLE docs(id TEXT PRIMARY KEY, package TEXT, digest TEXT, acl TEXT, date TEXT, status TEXT, manifest_digest TEXT, inventory_digest TEXT);
        CREATE TABLE chunks(id TEXT PRIMARY KEY, doc TEXT, block TEXT, text TEXT, vector BLOB);
        CREATE INDEX chunks_doc ON chunks(doc);
        CREATE VIRTUAL TABLE terms USING fts5(id UNINDEXED, text);
        CREATE TABLE config(key TEXT PRIMARY KEY, value TEXT);''')
        db.execute("INSERT INTO config VALUES('mode', ?)", ("hybrid" if models else "lexical_only",))
        db.execute("INSERT INTO config VALUES('model_signature', ?)", (models.signature if models else "none",))
        db.execute("INSERT INTO config VALUES('rerank_enabled', 'false')")
        db.execute("INSERT INTO config VALUES('storage_validation', 'manifest_and_accessed_objects/1')")
        for package in packages:
            package = Path(package).resolve()
            m = get_document_manifest(package)
            accepted = package.parent/"accepted.json"
            digest=package_hash(package)
            valid = accepted.exists() and read(accepted)["package_hash"] == digest
            if not valid and not allow_candidates:
                raise ValueError("Unaccepted packages require explicit experimental mode")
            inventory=package_inventory(package)
            db.execute("INSERT INTO docs VALUES(?,?,?,?,?,?,?,?)", (m["document_id"], str(package), digest,
                       json.dumps(m["acl"]), m["lifecycle"]["effective_date"], "accepted" if valid else "candidate",sha(m),inventory))
            for b in read_blocks(package, principal=m["acl"][0]):
                text = b.get("text", "")
                if b.get("table") and b.get("structured_verified"):
                    table = b["table"]
                    count = table.get("header_rows", 1)
                    header = "\n".join(" | ".join(str(c or "") for c in row) for row in table["rows"][:count])
                    text = "\n".join(header+"\n"+" | ".join(str(c or "") for c in row) for row in table["rows"][count:])
                if not text.strip():
                    continue
                parts = list(models.chunks(text)) if models else [text[i:i+600] for i in range(0, len(text), 600)]
                vectors = models.encode(parts) if models else [None]*len(parts)
                for number, (part, vector) in enumerate(zip(parts, vectors)):
                    key = f'{m["document_id"]}:{b["block_id"]}:{number}'
                    blob = struct.pack(f"{len(vector)}f", *vector) if vector is not None else None
                    db.execute("INSERT INTO chunks VALUES(?,?,?,?,?)", (key, m["document_id"], b["block_id"], part, blob))
                    db.execute("INSERT INTO terms VALUES(?,?)", (key, tokenize(part)))
            if sha(get_document_manifest(package))!=sha(m) or package_inventory(package)!=inventory:
                raise ValueError('Document changed while building index')
        db.commit()
    except Exception:
        db.close()
        database.unlink(missing_ok=True)
        raise
    db.close()
    return {"database": str(database), "bytes": database.stat().st_size, "mode": "hybrid" if models else "lexical_only", "rerank_enabled": False}


def search_evidence(database, query, principal="local-owner", models=None, date_from=None, date_to=None,
                    use_reranker=False, allow_unvalidated_reranker=False, latest=False):
    started = time.perf_counter()
    if not query.strip():
        raise ValueError("Empty question")
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        docs = {}
        for row in db.execute("SELECT * FROM docs"):
            if principal not in json.loads(row["acl"]):
                continue
            if date_from and row["date"] < date_from or date_to and row["date"] > date_to:
                continue
            docs[row["id"]] = dict(row)
        if not docs:
            return {"evidence": [], "reason": "no_authorized_evidence", "elapsed_ms": 0}
        placeholders = ",".join("?" for _ in docs)
        terms = tokenize(query).split()
        if not terms:
            return {"evidence": [], "reason": "no_search_terms", "elapsed_ms": 0}
        match = " OR ".join('"'+t.replace('"', '""')+'"' for t in terms)
        # ACL is inside the SQL query, before top-k truncation.
        lexical = [r[0] for r in db.execute(f"SELECT terms.id FROM terms JOIN chunks c ON terms.id=c.id WHERE terms MATCH ? AND c.doc IN ({placeholders}) ORDER BY bm25(terms) LIMIT 30", [match, *docs])]
        rankings = [lexical]
        mode = db.execute("SELECT value FROM config WHERE key='mode'").fetchone()[0]
        vector_rows_scanned=0
        if mode == "hybrid":
            if models is None:
                raise ValueError("Hybrid index requires its embedding model")
            if db.execute("SELECT value FROM config WHERE key='model_signature'").fetchone()[0] != models.signature:
                raise ValueError("Model revision changed; rebuild index")
            vector = models.encode([query], query=True)[0]
            def similarities():
                nonlocal vector_rows_scanned
                for c in db.execute(f"SELECT id,vector FROM chunks WHERE doc IN ({placeholders})",list(docs)):
                    vector_rows_scanned+=1
                    values = struct.unpack(f'{len(c["vector"])//4}f', c["vector"])
                    if len(values) != len(vector):
                        raise ValueError("Embedding dimensions changed; rebuild index")
                    yield sum(a*b for a, b in zip(vector, values)),c['id']
            rankings.append([key for _, key in heapq.nlargest(30,similarities())])
        scores = {}
        for ranking in rankings:
            for i, key in enumerate(ranking):
                scores[key] = scores.get(key, 0)+1/(60+i+1)
        merged = sorted(scores, key=lambda k: (-scores[k], k))[:40]
        chunks={}
        if merged:
            marks=','.join('?' for _ in merged)
            chunks={r['id']:dict(r) for r in db.execute(f'SELECT id,doc,block,text FROM chunks WHERE id IN ({marks})',merged)}
        rerank_gate = db.execute("SELECT value FROM config WHERE key='rerank_enabled'").fetchone()[0] == "true"
        if use_reranker:
            if models is None or not (rerank_gate or allow_unvalidated_reranker):
                raise ValueError("Reranking requires models and a passed evaluation gate (or explicit experiment)")
            values = models.rerank(query, [chunks[k]["text"] for k in merged])
            merged = [k for _, k in sorted(zip(values, merged), reverse=True)]
        if latest:
            # Date is only a tie-breaker; history searches retain their ordinary scores.
            merged.sort(key=lambda k: (-round(scores[k], 3), -int(docs[chunks[k]["doc"]]["date"].replace("-", ""))))
        result, seen, readers, recall = [], set(), {}, []
        for key in merged:
            chunk = chunks[key]
            identity = (chunk["doc"], chunk["block"])
            if identity in seen:
                continue
            seen.add(identity)
            doc = docs[chunk["doc"]]
            if chunk['doc'] not in readers:
                reader=PageBlockReader(doc['package'],principal)
                if doc.get('manifest_digest'):
                    if reader.manifest_digest!=doc['manifest_digest'] or package_inventory(doc['package'])!=doc['inventory_digest']:
                        raise ValueError('Stale index; document version changed')
                elif package_hash(doc['package'])!=doc['digest']:
                    # Existing indexes remain usable; rebuild to enable cheap
                    # manifest validation. Never silently weaken old bindings.
                    raise ValueError('Stale index; document version changed')
                readers[chunk['doc']]=reader
            recall.append({'document_id':chunk['doc'],'block_id':chunk['block']})
            if len(recall)==20:break
        for hit in recall[:8]:
            doc=docs[hit['document_id']];reader=readers[hit['document_id']];manifest=reader.manifest
            block=reader.read([hit['block_id']])[0]
            if block.get('status') in {'not_found','discarded_by_policy'}:
                raise ValueError('Stale index; indexed block no longer available')
            related = list(block.get("related_ids", [])) + list(block.get("visual_evidence_ids", []))
            context = evidence_closure([block], reader.read)
            resolved={b['block_id']:b for b in context['related']}
            for parent in block.get('visual_evidence_ids',[]):
                group=resolved.get(parent,{})
                related.extend(group.get('member_ids',[]));related.extend(group.get('related_ids',[]))
            related = [key for key in related if key != block["block_id"]]
            related.extend(b["block_id"] for b in context["related"])
            missing=set(related)-resolved.keys()
            if missing:resolved.update((b['block_id'],b) for b in reader.read(sorted(missing)))
            # Keep score semantics: first ranked chunk for each distinct block.
            rank_key=next(k for k in merged if (chunks[k]['doc'],chunks[k]['block'])==(hit['document_id'],hit['block_id']))
            result.append({"document_id": hit['document_id'], "block_id": hit['block_id'], "score": scores[rank_key],
                           "date": doc["date"], "package_status": doc["status"], "block": block,
                           "related": [resolved[key] for key in sorted(set(related)) if resolved[key].get('status') not in {'not_found','discarded_by_policy'}],
                           "primary_visual_resources": context["primary_visual_resources"],
                           "unresolved_evidence_ids": context["unresolved_ids"],
                           "full_page_fallback_available": bool(manifest.get("page_context",{}).get("full_page_pixels_verified")),
                           "package": doc["package"], "retention": manifest.get("retention", "full"),
                           "retention_notice": "部分内容已按保留策略舍弃，不保证历史细节完整" if manifest.get("omissions") else None})
        for did,reader in readers.items():
            reader.finish()
            if docs[did].get('inventory_digest') and package_inventory(docs[did]['package'])!=docs[did]['inventory_digest']:
                raise ValueError('Document changed during search')
        read_stats={'documents_checked':len(readers),'index_text_rows_loaded':len(chunks),'vector_rows_scanned':vector_rows_scanned,
                    'per_document':{did:dict(reader.stats) for did,reader in readers.items()}}
        for field in ('page_objects_read','compressed_bytes_read','decoded_bytes','page_cache_hits'):
            read_stats[field]=sum(reader.stats[field] for reader in readers.values())
    return {"evidence": result, "recall_candidates": recall,'read_stats':read_stats,
            "mode": mode, "reranked": use_reranker, "elapsed_ms": (time.perf_counter()-started)*1000,
            "answer_status": "awaiting_reader", "reason": None if result else "insufficient_evidence"}
