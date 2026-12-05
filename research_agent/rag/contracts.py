"""Small, strict contracts for retrieval plans and source metadata."""
from datetime import date,datetime
from .route_types import EVIDENCE_TYPES

KINDS={'text','table','chart','image','formula','unknown','ocr_hint'}
FILTERS={'document_ids','entities','sources','kinds','published_from','published_to','as_of','latest','data_periods'}

def day(value):
    if not isinstance(value,str) or date.fromisoformat(value).isoformat()!=value:
        raise ValueError('Date must be an exact ISO calendar date')
    return value

def validate_filters(filters):
    if not isinstance(filters,dict) or set(filters)-FILTERS:raise ValueError('Unknown retrieval filter')
    for key in ('published_from','published_to','as_of'):
        if filters.get(key) is not None:day(filters[key])
    for key in ('document_ids','entities','sources','kinds','data_periods'):
        if key in filters and (not isinstance(filters[key],list) or any(not isinstance(v,str) or not v.strip() for v in filters[key])):
            raise ValueError('Filter values must be nonempty strings in a list')
    if set(filters.get('kinds',[]))-KINDS:raise ValueError('Unknown evidence kind')
    if 'latest' in filters and type(filters['latest']) is not bool:raise ValueError('latest must be boolean')
    if filters.get('published_from') and filters.get('published_to') and filters['published_from']>filters['published_to']:
        raise ValueError('Reversed publication date range')
    return filters

def validate_plan(plan,allowed_filters=None):
    if set(plan)-{'task_type','subquestions','explanation','context_reads'}:raise ValueError('Unknown plan fields')
    if plan.get('task_type') not in {'fact','explanation','comparison','change','abstention'}:raise ValueError('Invalid task type')
    rows=plan.get('subquestions')
    if not isinstance(rows,list) or not 1<=len(rows)<=4:raise ValueError('Use one to four explicit subquestions')
    ids=set()
    for q in rows:
        if set(q)-{'id','query','filters','required','quota','evidence_type'}:raise ValueError('Unknown subquestion fields')
        if 'evidence_type' in q and (not isinstance(q['evidence_type'],str) or q['evidence_type'] not in EVIDENCE_TYPES):
            raise ValueError('evidence_type must be visual or text when supplied')
        if not isinstance(q.get('id'),str) or not q['id'] or q['id'] in ids:raise ValueError('Unique subquestion IDs required')
        ids.add(q['id'])
        if not isinstance(q.get('query'),str) or not q['query'].strip() or len(q['query'])>1200:raise ValueError('Bounded query required')
        validate_filters(q.get('filters',{}))
        if type(q.get('quota',2)) is not int or not 1<=q.get('quota',2)<=8:raise ValueError('Quota must be 1..8')
        if not isinstance(q.get('required'),list) or not q['required'] or any(not isinstance(k,str) or not k for k in q['required']):
            raise ValueError('Explicit evidence requirements required')
    if sum(q.get('quota',2) for q in rows)>8:raise ValueError('Total evidence quota exceeds eight')
    contexts=plan.get('context_reads',[])
    if not isinstance(contexts,list) or len(contexts)>3:raise ValueError('At most three explicit context pages per plan')
    seen=set()
    for request in contexts:
        if not isinstance(request,dict) or set(request)!={'document_id','page','subquestion_id','reason'}:
            raise ValueError('Context read requires document_id, page, subquestion_id and reason')
        if not isinstance(request['document_id'],str) or not request['document_id']:
            raise ValueError('Context document ID required')
        if type(request['page']) is not int or not 1<=request['page']<=999999:
            raise ValueError('Invalid context page number')
        if request['subquestion_id'] not in ids:raise ValueError('Context must belong to a planned subquestion')
        if not isinstance(request['reason'],str) or not request['reason'].strip() or len(request['reason'])>1200:
            raise ValueError('Bounded context reason required')
        identity=(request['document_id'],request['page'])
        if identity in seen:raise ValueError('Duplicate context page')
        seen.add(identity)
    # User constraints are always combined outside this model-supplied plan;
    # model filters can narrow them but cannot override principal or scope.
    if allowed_filters is not None:validate_filters(allowed_filters)
    return plan

def validate_metadata(record):
    allowed={'entities','source','published_at','published_timestamp','publication_timezone','publication_verified','publication_evidence','data_periods','aliases','reviewer','notes'}
    if not isinstance(record,dict) or set(record)-allowed:raise ValueError('Unknown metadata fields')
    if record.get('published_at'):day(record['published_at'])
    if 'publication_verified' in record and type(record['publication_verified']) is not bool:raise ValueError('Publication verification must be boolean')
    if record.get('published_timestamp'):
        timestamp=datetime.fromisoformat(record['published_timestamp'])
        if timestamp.utcoffset() is None or timestamp.date().isoformat()!=record.get('published_at'):
            raise ValueError('Timestamp must have timezone and agree with normalized publication date')
    if 'aliases' in record and (not isinstance(record['aliases'],dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in record['aliases'].items())):
        raise ValueError('Aliases must map strings to canonical names')
    if record.get('publication_verified'):
        if not record.get('published_at') or not record.get('publication_evidence') or not record.get('reviewer'):
            raise ValueError('Verified publication needs date, reviewer and bound source evidence')
    for field in ('entities','data_periods'):
        if field in record and (not isinstance(record[field],list) or any(not isinstance(s,str) or not s for s in record[field])):
            raise ValueError('Metadata list required')
    return record
