"""Frozen requirement-level retrieval evaluation, separate from answer accuracy."""
from pathlib import Path
import math,statistics,time,itertools
from ..knowledge.store import read,write,sha
from .contracts import validate_filters,validate_plan
from .search import search,execute_plan
from .completion import block_ids

def freeze(data,destination):
    if Path(destination).exists():raise ValueError('Evaluation versions are immutable')
    questions=data.get('questions',[])
    if not questions or len({q['id'] for q in questions})!=len(questions):raise ValueError('Distinct questions required')
    if data.get('exposure') not in {'exposed_regression','unseen_holdout'}:raise ValueError('Explicit exposure class required')
    for q in questions:
        if not q.get('query') or not q.get('annotation_source'):raise ValueError('Query and source annotation provenance required')
        validate_filters(q.get('filters',{}))
        if q.get('plan'):validate_plan(q['plan'],q.get('filters',{}))
        if q.get('expected') not in {'evidence','reader_abstention','no_authorized_evidence','no_matching_metadata','insufficient_evidence'}:raise ValueError('Expected behavior required')
        required=q.get('requirements',[])
        if q['expected']=='evidence' and not required:raise ValueError('Evidence requirements cannot be empty')
        if len({r['id'] for r in required})!=len(required) or any(not r.get('alternatives') for r in required):raise ValueError('Nonempty distinct requirements required')
        if data['exposure']=='unseen_holdout' and (q.get('candidate_answer_seen') is not False or not q.get('independent_source_review')):
            raise ValueError('Holdout requires unseen declaration and independent source review')
    result={**data,'schema':'typed-rag-evaluation/1','frozen':True,'questions_sha256':sha(questions)}
    write(destination,result);return result

def metrics(requirements,ranked,expanded):
    groups=[set(r['alternatives']) for r in requirements]
    if not groups:return {'recall20':None,'complete20':None,'ndcg8':None,'expanded_recall':None,'expanded_complete':None}
    hit=[bool(g&set(ranked[:20])) for g in groups];extended=[bool(g&set(expanded)) for g in groups]
    credited=set();dcg=0
    for rank,key in enumerate(ranked[:8]):
        new={i for i,g in enumerate(groups) if key in g}-credited
        # A block may satisfy multiple independently required facts. Compute
        # one discounted contribution per fact, never duplicate alternatives.
        dcg+=len(new)/math.log2(rank+2);credited|=new
    # Since one block can satisfy multiple facts, ideal gain per fact is 1.
    # This is requirement-weighted normalized discounted coverage, not nDCG.
    coverage=dcg/len(groups)
    # Conventional binary nDCG over unique acceptable evidence IDs.
    relevant=set().union(*groups)
    ideal=sum(1/math.log2(i+2) for i in range(min(8,len(relevant))))
    binary=sum(1/math.log2(i+2) for i,key in enumerate(ranked[:8]) if key in relevant)
    return {'recall20':sum(hit)/len(groups),'complete20':all(hit),'ndcg8':binary/ideal,
            'discounted_requirement_coverage8':coverage,'expanded_recall':sum(extended)/len(groups),'expanded_complete':all(extended)}

def evaluate(database,suite,output,models=None,mode='lexical',rerank=False,repeats=3,*,evidence_completion=False,first_pass_ranking=None,typed_delivery=False):
    data=read(suite);out=Path(output)
    if out.exists():raise ValueError('New evaluation output required')
    if repeats<1 or not data.get('frozen') or data['questions_sha256']!=sha(data['questions']):raise ValueError('Intact frozen suite required')
    index_hash=sha(Path(database).read_bytes());samples=[];latencies=[]
    def run(q):
        started=time.perf_counter()
        if q.get('plan'):
            result=execute_plan(database,q['plan'],q.get('principal','local-owner'),q.get('filters'),models,mode,rerank,rerank,experimental_vectors=True,experimental_units=True,evidence_completion=evidence_completion,first_pass_ranking=first_pass_ranking,typed_delivery=typed_delivery)
            rankings=[s['result']['recall_candidates'] for s in result['subquestions']];ranked=[];seen=set()
            for candidates in itertools.zip_longest(*rankings):
                for item in candidates:
                    if item and item['evidence_id'] not in seen:ranked.append(item);seen.add(item['evidence_id'])
            result['recall_candidates']=ranked[:20]
            # Full-page reads are separately declared actions. Do not alter
            # raw ranking or give them credit as ranked block evidence.
            result['expanded_evidence_ids']=sorted(block_ids([e for e in result['evidence'] if e.get('retrieval_route')!='explicit_page_context']))
            reasons={s['result'].get('reason') for s in result['subquestions']}
            result['reason']=next(iter(reasons)) if len(reasons)==1 else None
        else:
            result=search(database,q['query'],principal=q.get('principal','local-owner'),filters=q.get('filters'),models=models,mode=mode,rerank=rerank,experimental_rerank=rerank,experimental_vectors=True,experimental_units=True,evidence_completion=evidence_completion,first_pass_ranking=first_pass_ranking,typed_delivery=typed_delivery)
        return result,(time.perf_counter()-started)*1000
    run(data['questions'][0]) # Warm models / tokenization / page cache.
    for q in data['questions']:
        times=[]
        for _ in range(repeats):result,elapsed=run(q);times.append(elapsed);latencies.append(elapsed)
        ranked=[r['evidence_id'] for r in result['recall_candidates']]
        sample={'id':q['id'],'category':q['category'],'critical':q.get('critical',True),'ranked':ranked,
            'expanded':result['expanded_evidence_ids'],'latencies_ms':times,'reason':result.get('reason'),
            **metrics(q['requirements'],ranked,result['expanded_evidence_ids'])}
        if q['expected'] not in {'evidence','reader_abstention'}:
            sample['behavior_passed']=not ranked and not result['evidence'] and result.get('reason')==q['expected']
        samples.append(sample)
        write(str(out)+'.progress.json',{'completed':len(samples),'total':len(data['questions']),'samples':samples})
        print(mode,'rerank' if rerank else 'plain',len(samples),len(data['questions']),q['id'],round(times[-1],1),flush=True)
    if sha(Path(database).read_bytes())!=index_hash:raise ValueError('Index changed during evaluation')
    def average(key):
        values=[s[key] for s in samples if s.get(key) is not None]
        return statistics.mean(values) if values else None
    result={'schema':'typed-rag-retrieval-report/1','suite_sha256':sha(data),'index_sha256':index_hash,
        'exposure':data['exposure'],'mode':mode,'rerank':rerank,'repeats':repeats,'sample_count':len(samples),
        'recall20':average('recall20'),'expanded_recall':average('expanded_recall'),'ndcg8':average('ndcg8'),
        'critical_complete20':all(s['complete20'] for s in samples if s['critical'] and s['complete20'] is not None),
        'critical_expanded_complete':all(s['expanded_complete'] for s in samples if s['critical'] and s['expanded_complete'] is not None),
        'behavior_checks_passed':all(s.get('behavior_passed',True) for s in samples),
        'p95_ms':sorted(latencies)[math.ceil(.95*len(latencies))-1],'samples':samples,
        'answer_quality':'not_measured_by_retrieval_metrics','generation_api_calls':0,'human_acceptance':False}
    result['planned_query_ranking']='Round-robin distinct block IDs across subquestions, capped at 20; expanded evidence is the separately counted final quota-based reader bundle.'
    result['evidence_completion']=evidence_completion
    if first_pass_ranking is not None:result['first_pass_ranking']=first_pass_ranking
    if typed_delivery:result['typed_delivery']=True
    write(out,result);return result
