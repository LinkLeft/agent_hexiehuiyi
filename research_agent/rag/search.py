"""Filtered typed retrieval, stable fusion, subquestion quotas and lazy evidence."""
import json,sqlite3,heapq,time,hashlib
from pathlib import Path
from contextlib import closing
from ..knowledge.store import PageBlockReader,evidence_closure,sha
from ..knowledge.retrieval import tokenize,package_inventory
from ..knowledge.evidence_binding import catalog
from .contracts import validate_filters,validate_plan
from .completion import block_ids,visual_ids,complete_links,linked_context_pages,requested_documents
from .vector_codec import dot,FLOAT32
from .ranking import FIRST_PASS_POLICY,CHANNEL_LIMIT,distinct_matching_entries,fuse_channels,order_blocks,diversify_delivery,preserve_direct_head
from .passage_lane import PASSAGE_LANE
from .delivery import EVIDENCE_TYPES,select_typed_delivery
from .grounded_regions import GROUNDED_HINTS, GROUNDED_REGION_POLICY

SEARCH_ONLY_PROVENANCE = GROUNDED_HINTS | {'unverified_ocr', 'visual_search_hint_with_ocr', 'visual_search_hint'}

def allowed(doc,filters):
    meta=doc['meta'];date=meta.get('published_at') if meta.get('publication_verified') else None
    if filters.get('document_ids') and doc['id'] not in filters['document_ids']:return False
    aliases=meta.get('aliases',{})
    alias_map={k.casefold():v.casefold() for k,v in aliases.items()}
    def entity(s):return alias_map.get(s.casefold(),s.casefold())
    if filters.get('entities') and not ({entity(v) for v in filters['entities']}&{entity(v) for v in meta.get('entities',[])}):return False
    if filters.get('sources') and meta.get('source','').casefold() not in {s.casefold() for s in filters['sources']}:return False
    if any(filters.get(k) for k in ('published_from','published_to','as_of')):
        if not date:return False
        if filters.get('as_of') and meta.get('publication_timezone')=='date_only_as_printed' and date==filters['as_of']:
            return False  # Unknown timezone cannot establish same-day availability.
        if filters.get('published_from') and date<filters['published_from']:return False
        if filters.get('published_to') and date>filters['published_to']:return False
        if filters.get('as_of') and date>filters['as_of']:return False
    # Period tags are only a pruning hint: unknown periods need source reading,
    # never inferred from a report's publication date.
    if filters.get('data_periods') and meta.get('data_periods') and not set(filters['data_periods'])&set(meta['data_periods']):return False
    return True

def describe_index(database,principal='local-owner',filters=None):
    """Only authorized catalog metadata is exposed to the dialogue planner."""
    scope=validate_filters(filters or {})
    output=[]
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        for row in db.execute('SELECT * FROM docs'):
            if principal not in json.loads(row['acl']):continue
            meta=json.loads(row['metadata'])
            if not allowed({'id':row['id'],'meta':meta},scope):continue
            reader=PageBlockReader(row['package'],principal)
            if reader.manifest_digest!=row['manifest_digest']:raise ValueError('Stale catalog')
            output.append({'document_id':row['id'],**{k:meta.get(k) for k in ('title','entities','source','published_at','publication_verified','publication_timezone','aliases','data_periods')}})
    return output

def search(database,query,principal='local-owner',filters=None,user_filters=None,models=None,mode='hybrid',rerank=False,experimental_rerank=False,limit=8,experimental_vectors=False,experimental_units=False,*,evidence_completion=False,prior_evidence=(),first_pass_ranking=None,typed_delivery=False,evidence_type=None,delivery_documents=()):
    start=time.perf_counter();filters=validate_filters(filters or {});user_filters=validate_filters(user_filters or {})
    if not query.strip() or mode not in {'lexical','vector','hybrid'}:raise ValueError('Query and valid retrieval mode required')
    if type(limit) is not int or not 1<=limit<=8:raise ValueError('Evidence limit must be 1..8')
    if type(typed_delivery) is not bool:raise ValueError('Typed delivery selection must be boolean')
    if evidence_type is not None and (not isinstance(evidence_type,str) or evidence_type not in EVIDENCE_TYPES):
        raise ValueError('Unknown evidence type')
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row;config=dict(db.execute('SELECT key,value FROM config'))
        if config.get('schema')!='investment-rag-index/1':raise ValueError('Typed evidence index required')
        if config.get('grounded_region_index') not in (None, GROUNDED_REGION_POLICY):
            raise ValueError('Unsupported grounded region index policy')
        configured_ranking=config.get('first_pass_ranking')
        if configured_ranking not in (None,FIRST_PASS_POLICY):raise ValueError('Unsupported first-pass ranking policy')
        if first_pass_ranking is not None and type(first_pass_ranking) is not bool:
            raise ValueError('Explicit first-pass ranking selection must be boolean')
        block_ranking=configured_ranking==FIRST_PASS_POLICY if first_pass_ranking is None else first_pass_ranking
        contextual=block_ranking and config.get('contextual_retrieval')=='source_roles/1'
        configured_passages=config.get('passage_ranking')
        if configured_passages not in (None,PASSAGE_LANE):raise ValueError('Unsupported passage ranking policy')
        passage_ranking=contextual and configured_passages==PASSAGE_LANE
        if config.get('retrieval_unit_policy') and config.get('unit_quality_gate')!='passed' and not experimental_units:
            raise ValueError('Grouped retrieval units require passed quality gate or explicit experiment')
        if config.get('retrieval_unit_policy') and (filters.get('kinds') or user_filters.get('kinds')):
            raise ValueError('Experimental grouped index does not yet support kind-only filters')
        if mode!='lexical' and (models is None or config['model_signature']!=models.signature):raise ValueError('Matching embedding model required')
        if mode!='lexical' and config.get('vector_codec',FLOAT32)!=FLOAT32 and config.get('vector_quality_gate')!='passed' and not experimental_vectors:
            raise ValueError('Approximate vectors require passed quality gate or explicit experiment')
        if rerank and (models is None or (config['rerank_enabled']!='true' and not experimental_rerank)):
            raise ValueError('Reranker requires passed gate or explicit experiment')
        docs={};authorization_count=0
        for row in db.execute('SELECT * FROM docs'):
            d=dict(row)
            if principal not in json.loads(d['acl']):continue
            authorization_count+=1;d['meta']=json.loads(d['metadata'])
            if allowed(d,filters) and allowed(d,user_filters):docs[d['id']]=d
        empty={'evidence':[],'recall_candidates':[],'expanded_evidence_ids':[],'elapsed_ms':0,
               'mode':mode,'reranked':rerank,'answer_status':'awaiting_reader'}
        if typed_delivery:
            _,_,empty['typed_delivery']=select_typed_delivery(query,[],limit,evidence_type,delivery_documents)
        if not docs:return {**empty,'reason':'no_authorized_evidence' if not authorization_count else 'no_matching_metadata'}
        params=list(docs);where='e.doc IN ('+','.join('?' for _ in docs)+')'
        for scope in (user_filters,filters):
            if scope.get('kinds'):
                where+=' AND e.kind IN ('+','.join('?' for _ in scope['kinds'])+')';params+=scope['kinds']
        rankings=[];channels=[];vector_rows=0;refined_rows=0;refinement_ms=0;unique_vectors_scored=0
        terms=list(dict.fromkeys(tokenize(query).split())) if block_ranking else None
        def match_query(items):
            return ' OR '.join('"'+t.replace('"','""')+'"' for t in items)

        def add_lexical(name,table,join,expression):
            if block_ranking:
                rows=db.execute(f'SELECT e.id,e.doc,e.block FROM {table} JOIN entries e ON {join} WHERE {table} MATCH ? AND '+where+
                                f' ORDER BY bm25({table}),e.id LIMIT 2000',[expression,*params]) if expression else ()
                channels.append((name,list(distinct_matching_entries(rows))))
            else:
                sql=f'SELECT e.id FROM {table} JOIN entries e ON {join} WHERE {table} MATCH ? AND '+where+f' ORDER BY bm25({table}),e.id LIMIT 30'
                rankings.append([r[0] for r in db.execute(sql,[expression,*params])] if expression else [])

        if mode in {'lexical','hybrid'}:
            terms=terms if block_ranking else tokenize(query).split();match=match_query(terms)
            rowid_fts=config.get('fts_storage')=='contentless_rowid/1'
            term_join='e.rowid=terms.rowid' if rowid_fts else 'e.id=terms.id'
            add_lexical('text','terms',term_join,match)
            # Some scanned PDFs join English words. Trigram matching locates
            # substrings without inventing a corrected transcription.
            ocr_terms=[t for t in terms if len(t)>=3]
            if config.get('ocr_substring')=='trigram/1' and ocr_terms:
                ocr_match=match_query(ocr_terms)
                ocr_join='e.rowid=ocr_terms.rowid' if rowid_fts else 'e.id=ocr_terms.id'
                add_lexical('ocr','ocr_terms',ocr_join,ocr_match)
            if contextual:
                add_lexical('context','context_terms','e.rowid=context_terms.rowid',match)
            if passage_ranking:
                add_lexical('passage','passage_terms','e.rowid=passage_terms.rowid',match)
        if mode in {'vector','hybrid'}:
            vector=models.encode([query],query=True)[0]
            def stream():
                nonlocal vector_rows,unique_vectors_scored
                storage=config.get('vector_storage','inline/1');cache={}
                if storage not in {'inline/1','shared_float32/1'}:raise ValueError('Unknown vector storage')
                sql=('SELECT e.id,e.doc,e.block,e.vector AS vector_key,v.vector,v.digest FROM entries e LEFT JOIN shared_vectors v ON v.id=e.vector WHERE '+where
                     if storage=='shared_float32/1' else 'SELECT e.id,e.doc,e.block,e.vector FROM entries e WHERE '+where)
                for row in db.execute(sql,params):
                    vector_rows+=1
                    if row['vector'] is None:raise ValueError('Index lacks vectors')
                    if storage=='shared_float32/1':
                        key=row['vector_key']
                        if key not in cache:
                            if hashlib.sha256(row['vector']).digest()!=row['digest']:raise ValueError('Corrupted shared vector')
                            cache[key]=dot(row['vector'],vector,config.get('vector_codec',FLOAT32));unique_vectors_scored+=1
                        score=cache[key]
                    else:
                        score=dot(row['vector'],vector,config.get('vector_codec',FLOAT32));unique_vectors_scored+=1
                    yield score,row['id'],row['doc'],row['block']
            refinement=config.get('vector_refinement','none')
            if refinement not in {'none','reencode_top60/1'}:raise ValueError('Unknown vector refinement policy')
            if block_ranking:
                best_by_block={}
                for row in stream():
                    group=row[2:]
                    if group not in best_by_block or row[:2]>best_by_block[group][:2]:
                        best_by_block[group]=row
                nearest=heapq.nlargest(CHANNEL_LIMIT,best_by_block.values())
            else:
                nearest=heapq.nlargest(60 if refinement!='none' else 30,stream())
            if refinement!='none' and nearest:
                # Recompute only the approximate shortlist, without storing a
                # second full-precision vector copy. This is still approximate:
                # a source outside the shortlist cannot be recovered here.
                started=time.perf_counter();keys=[row[1] for row in nearest]
                passages=dict(db.execute('SELECT id,text FROM entries WHERE id IN ('+','.join('?' for _ in keys)+')',keys))
                recomputed=models.encode([passages[key] for key in keys])
                if len(recomputed)!=len(keys) or any(len(v)!=len(vector) for v in recomputed):raise ValueError('Invalid refinement embeddings')
                nearest=heapq.nlargest(CHANNEL_LIMIT if block_ranking else 30,
                                      ((sum(a*b for a,b in zip(v,vector)),*row[1:]) for row,v in zip(nearest,recomputed)))
                refined_rows=len(keys);refinement_ms=(time.perf_counter()-started)*1000
            if block_ranking:
                channels.append(('semantic',[(key,(doc,block)) for _,key,doc,block in nearest]))
            else:
                rankings.append([row[1] for row in nearest])
        direct_scores={};direct_representations={}
        if block_ranking:
            channel_scores,representations=fuse_channels(channels)
            if passage_ranking and not rerank and any(name=='passage' and rows for name,rows in channels):
                direct_scores,direct_representations=fuse_channels([(name,rows) for name,rows in channels if name!='passage'])
            pool=sorted({entry for data in (representations,direct_representations) for keys in data.values() for entry in keys})
        else:
            scores={}
            for ranking in rankings:
                for i,key in enumerate(ranking):scores[key]=scores.get(key,0)+1/(61+i)
            pool=sorted(scores,key=lambda key:(-scores[key],key))[:40]
        entries={};contexts={};passages={}
        if pool:
            bindings=','.join('?' for _ in pool)
            entries={r['id']:dict(r) for r in db.execute('SELECT id,doc,block,kind,text,provenance,requires_vision FROM entries WHERE id IN ('+bindings+')',pool)}
            if contextual:
                fields='e.id,c.role,c.terms,c.source_ids' if typed_delivery else 'e.id,c.role,c.terms'
                contexts={r['id']:dict(r) for r in db.execute('SELECT '+fields+' FROM entries e JOIN entry_context c ON e.rowid=c.rowid WHERE e.id IN ('+bindings+')',pool)}
                if typed_delivery:
                    for context in contexts.values():context['source_ids']=json.loads(context['source_ids'])
            if passage_ranking and evidence_completion and not rerank:
                passages={r['id']:json.loads(r['source_ids']) for r in db.execute('SELECT e.id,p.source_ids FROM entries e JOIN passage_context p ON e.rowid=p.rowid WHERE e.id IN ('+bindings+')',pool)}
        direct_order=[]
        if block_ranking:
            merged,rank_scores,scores=order_blocks(query,channel_scores,representations,entries,contexts)
            if direct_scores:
                direct,direct_ranks,direct_fusion=order_blocks(query,direct_scores,direct_representations,entries,contexts)
                # A new lane can suggest a tail candidate, but its inherited
                # heading does not eject high-ranking direct source blocks.
                merged=list(dict.fromkeys([*merged,*[key for key in direct[:8]
                    if (entries[key]['doc'],entries[key]['block']) not in representations]]))
                for key in merged:
                    if key in direct_ranks:
                        rank_scores.setdefault(key,direct_ranks[key])
                        scores.setdefault(key,direct_fusion[key])
                merged,direct_order=preserve_direct_head(merged,direct,entries)
        else:
            merged=pool;rank_scores=dict(scores)
        if rerank:
            values=models.rerank(query,[entries[k]['text'] for k in merged]) if merged else []
            rank_scores=dict(zip(merged,map(float,values)));merged.sort(key=lambda k:(-rank_scores[k],k))
        if filters.get('latest') or user_filters.get('latest'):
            # Date only breaks equal relevance; unknown publication sorts last.
            merged.sort(key=lambda k:(-round(rank_scores[k],6),-(int(docs[entries[k]['doc']]['meta'].get('published_at','').replace('-','') or 0) if docs[entries[k]['doc']]['meta'].get('publication_verified') else 0),k))
        readers={};recall=[];seen=set()
        for key in merged:
            e=entries[key];identity=e['doc']+':'+e['block']
            if identity in seen:continue
            seen.add(identity);doc=docs[e['doc']]
            if e['doc'] not in readers:
                reader=PageBlockReader(doc['package'],principal)
                if reader.manifest_digest!=doc['manifest_digest'] or package_inventory(doc['package'])!=doc['inventory_digest']:
                    raise ValueError('Stale typed index; rebuild required')
                readers[e['doc']]=reader
            recall.append({'evidence_id':identity,'entry_id':key,'document_id':e['doc'],'block_id':e['block'],
                           'kind':e['kind'],'score':rank_scores[key],'fusion_score':scores[key]})
            if len(recall)==20:break
        evidence=[];expanded=set();covered=block_ids(prior_evidence) if evidence_completion else set()
        covered_visuals=visual_ids(prior_evidence) if evidence_completion else set()
        skipped=[]
        delivery=recall if evidence_completion else recall[:limit]
        if passage_ranking and evidence_completion and not rerank:
            selected={hit['entry_id'] for hit in recall}
            # Do not trade a directly ranked delivery slot for a promising
            # inherited phrase. A passage helps fill gaps after deduplication.
            preferred=[key for key in direct_order if key in selected][:limit]
            delivery=diversify_delivery(query,recall,entries,contexts,passages,preferred)

        def read_closure(hit):
            reader=readers[hit['document_id']]
            blocks=reader.read([hit['block_id']])
            if blocks[0].get('status') in {'not_found','discarded_by_policy'}:raise ValueError('Indexed evidence absent')
            return (complete_links if evidence_completion else evidence_closure)(blocks,reader.read)

        typed_trace=None
        typed_closures={}
        if typed_delivery:
            ranked=[{'hit':hit,'closure':read_closure(hit),'entry':entries[hit['entry_id']],
                     'context':contexts.get(hit['entry_id'],{})} for hit in recall]
            selected,skipped,typed_trace=select_typed_delivery(
                query,ranked,limit,evidence_type,delivery_documents,prior_evidence)
            typed_closures={row['hit']['entry_id']:row['closure'] for row in selected}
            delivery=[row['hit'] for row in selected]
        for hit in delivery:
            if len(evidence)>=limit:break
            e=entries[hit['entry_id']];reader=readers[hit['document_id']]
            closure=typed_closures[hit['entry_id']] if typed_delivery else read_closure(hit)
            loaded=closure['requested']+closure['related']
            candidate_ids={hit['document_id']+':'+b['block_id'] for b in loaded if not b.get('status')}
            candidate_visuals={hit['document_id']+':'+key for key in closure['primary_visual_resources']}
            if not typed_delivery and evidence_completion and candidate_ids<=covered and candidate_visuals<=covered_visuals:
                skipped.append(hit['evidence_id']);continue
            expanded.update(candidate_ids);covered.update(candidate_ids)
            covered_visuals.update(candidate_visuals)
            evidence.append({**hit,**closure,'metadata':docs[hit['document_id']]['meta'],
                'package':docs[hit['document_id']]['package'],'package_status':docs[hit['document_id']]['status'],
                'retrieval_hint':{'text':e['text'],'provenance':e['provenance'],'not_a_verified_fact':e['provenance'] in SEARCH_ONLY_PROVENANCE},
                'requires_vision':bool(e['requires_vision'] or closure['requires_vision']),
                'references':catalog(reader.manifest,loaded),
                **({'available_context_pages':linked_context_pages(reader.manifest,loaded)} if evidence_completion else {})})
        for did,reader in readers.items():
            reader.finish()
            if package_inventory(docs[did]['package'])!=docs[did]['inventory_digest']:raise ValueError('Package changed during search')
        stats={'page_objects_read':sum(r.stats['page_objects_read'] for r in readers.values()),
               'compressed_bytes_read':sum(r.stats['compressed_bytes_read'] for r in readers.values()),
               'index_text_rows_loaded':len(entries)+refined_rows,'vector_rows_scanned':vector_rows,
               'vector_score_computations':unique_vectors_scored,
               'vectors_recomputed':refined_rows,'vector_refinement_ms':refinement_ms}
    return {'evidence':evidence,'recall_candidates':recall,'expanded_evidence_ids':sorted(expanded),
        'mode':mode,'reranked':rerank,'read_stats':stats,'elapsed_ms':(time.perf_counter()-start)*1000,
        **({'duplicate_candidate_ids':skipped} if evidence_completion or typed_delivery else {}),
        **({'typed_delivery':typed_trace} if typed_delivery else {}),
        **({'first_pass_ranking':FIRST_PASS_POLICY,'ranking_channels':{name:len(rows) for name,rows in channels}} if block_ranking else {}),
        **({'passage_ranking':PASSAGE_LANE,'passage_delivery_policy':'direct_delivery_guard/1'} if passage_ranking else {}),
        'reason':None if evidence else 'insufficient_evidence','answer_status':'awaiting_reader'}

def context_evidence(database,plan,principal,user_filters,anchors):
    """Bounded visual fallback, separately accounted from ranked retrieval."""
    requests=plan.get('context_reads',[])
    if not requests:return []
    scopes={q['id']:q.get('filters',{}) for q in plan['subquestions']}
    anchored={e['document_id'] for e in anchors}
    prior={(e['document_id'],b['page']) for e in anchors for b in e.get('requested',[])
           if b.get('role')=='explicit_page_context'}
    if len(prior|{(r['document_id'],r['page']) for r in requests})>6:
        raise ValueError('Context budget exceeds six distinct pages per run')
    result=[]
    with closing(sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)) as db:
        db.row_factory=sqlite3.Row
        for request in requests:
            did=request['document_id'];scope=scopes[request['subquestion_id']]
            if did not in anchored and did not in user_filters.get('document_ids',[]):
                raise ValueError('Context document must be retrieved or explicitly scoped by user')
            row=db.execute('SELECT * FROM docs WHERE id=?',(did,)).fetchone()
            if row is None or principal not in json.loads(row['acl']):raise PermissionError('Context not authorized')
            doc=dict(row);doc['meta']=json.loads(doc['metadata'])
            if not allowed(doc,user_filters) or not allowed(doc,scope):raise PermissionError('Context outside query filters')
            # A whole page contains mixed types; it cannot honor a type-only scope.
            if user_filters.get('kinds') or scope.get('kinds'):raise ValueError('Full-page context incompatible with kind filters')
            reader=PageBlockReader(doc['package'],principal)
            if reader.manifest_digest!=doc['manifest_digest'] or package_inventory(doc['package'])!=doc['inventory_digest']:
                raise ValueError('Stale typed index; rebuild required')
            key=f"@page:{request['page']:06d}";blocks=reader.read([key]);closure=evidence_closure(blocks,reader.read)
            result.append({'evidence_id':did+':'+key,'document_id':did,'block_id':key,'kind':'image',
                **closure,'metadata':doc['meta'],'package':doc['package'],'package_status':doc['status'],
                'retrieval_route':'explicit_page_context','context_reason':request['reason'],
                'subquestions':[request['subquestion_id']],
                'references':catalog(reader.manifest,blocks),
                'retrieval_hint':{'text':'','provenance':'page_context','not_a_verified_fact':True}})
            reader.finish()
            if package_inventory(doc['package'])!=doc['inventory_digest']:raise ValueError('Package changed during context read')
    return result


def execute_plan(database,plan,principal='local-owner',user_filters=None,models=None,mode='hybrid',rerank=False,experimental_rerank=False,prior_evidence=None,experimental_vectors=False,experimental_units=False,*,evidence_completion=False,first_pass_ranking=None,typed_delivery=False):
    started=time.perf_counter()
    validate_plan(plan,user_filters);user_filters=user_filters or {};results=[];union={}
    inherited=list(prior_evidence or [])
    for q in plan['subquestions']:
        filters=q.get('filters',{});quota=q.get('quota',2)
        sides=requested_documents(plan,q,user_filters) if evidence_completion or typed_delivery else []
        def retrieve(scope, limit, prior):
            return search(database,q['query'],principal,scope,user_filters,models,mode,rerank,experimental_rerank,limit,
                          experimental_vectors=experimental_vectors,experimental_units=experimental_units,
                          evidence_completion=evidence_completion,prior_evidence=prior,first_pass_ranking=first_pass_ranking,
                          typed_delivery=typed_delivery,evidence_type=q.get('evidence_type') if typed_delivery else None,
                          delivery_documents=sides if typed_delivery else ())

        prior=[*inherited,*union.values()]
        result=retrieve(filters,quota,prior)
        if len(sides)>1 and not typed_delivery:
            # Keep global relevance for all slots after reserving one per
            # explicitly requested side. Equal division can displace a
            # needed set of charts from a report that needs deeper coverage.
            chosen=list(result['evidence']);sides_searched=[];elapsed=result['elapsed_ms']
            result.setdefault('duplicate_candidate_ids',[])
            for did in sides:
                aliases=set(result['duplicate_candidate_ids'])
                prior_sides={e['document_id'] for e in prior if block_ids([e]) & aliases}
                if did in prior_sides or any(e['document_id']==did for e in chosen):continue
                replace=None
                if len(chosen)>=quota:
                    counts={key:sum(e['document_id']==key for e in chosen) for key in sides}
                    replace=next((i for i in range(len(chosen)-1,-1,-1)
                                  if (key:=chosen[i]['document_id']) in prior_sides or counts.get(key,0)!=1),None)
                    if replace is None:break  # All current sides have just one slot.
                scoped=retrieve({**filters,'document_ids':[did]},1,prior)
                elapsed+=scoped['elapsed_ms']
                sides_searched.append({'document_id':did,'quota':1,'reason':scoped['reason'],
                                       'selected':len(scoped['evidence'])})
                result['duplicate_candidate_ids'].extend(scoped.get('duplicate_candidate_ids',[]))
                if scoped['evidence']:
                    if replace is not None:chosen.pop(replace)
                    chosen.extend(scoped['evidence'])
            result.update(evidence=chosen,expanded_evidence_ids=sorted(block_ids(chosen)),elapsed_ms=elapsed,
                          reason=None if chosen else result['reason'],document_backfill=sides_searched)
        results.append({'subquestion_id':q['id'],'required':q['required'],'result':result})
        for item in result['evidence']:
            key=item['evidence_id'];union.setdefault(key,{**item,'subquestions':[]})['subquestions'].append(q['id'])
        if evidence_completion or typed_delivery:
            # This is delivery tracking, never a semantic adequacy judgment.
            # Attribute a previously supplied group only if the new search
            # actually hit a source block that group covers.
            aliases=set(result.get('duplicate_candidate_ids',[]))
            previously_matched=[e for e in prior if block_ids([e]) & aliases]
            for item in previously_matched:
                if item['evidence_id'] in union and q['id'] not in union[item['evidence_id']]['subquestions']:
                    union[item['evidence_id']]['subquestions'].append(q['id'])
            delivered={e['document_id'] for e in [*result['evidence'],*previously_matched]}
            results[-1]['delivery']={'requested_documents':sides,'matched_documents':sorted(delivered),
                                     'missing_documents':sorted(set(sides)-delivered),
                                     'previously_delivered_evidence_ids':[e['evidence_id'] for e in previously_matched]}
    context=context_evidence(database,plan,principal,user_filters or {},[*union.values(),*(prior_evidence or [])])
    union.update((e['evidence_id'],e) for e in context)
    return {'subquestions':results,'evidence':list(union.values()),'plan_sha256':sha(plan),
            'context_evidence_ids':[e['evidence_id'] for e in context],
            'context_notice':'Explicit page reads are not ranked Recall@20 hits; visual reading still required.',
            'search_elapsed_ms':sum(r['result']['elapsed_ms'] for r in results),
            'elapsed_ms':(time.perf_counter()-started)*1000,'semantic_sufficiency':'requires_GPT_review'}
