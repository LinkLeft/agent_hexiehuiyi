"""Import explicit source/gold review without accepting document packages."""
import argparse
import copy
from pathlib import Path

from .store import read,write,sha,read_blocks
from .workflow import package_hash
from .evaluation import gold_question_hash


def import_review(suite,proposals,response,batch,destination):
    data=read(suite);mapping=read(proposals);result=read(response)
    if data.get('frozen'):raise ValueError('A frozen suite is immutable')
    if data.get('questions_hash')!=sha(data['questions']):raise ValueError('Question draft identity changed')
    if any(value.get('suite_questions_hash')!=data['questions_hash'] for value in (mapping,result)):
        raise ValueError('Review or mapping refers to a different draft')
    kind=result.get('reviewer_kind')
    if kind not in {'human','independent_model'}:raise ValueError('Specify human or independent_model reviewer kind')
    reviews=result.get('reviews',[])
    ids=[r['id'] for r in reviews]
    if not reviews or len(ids)!=len(set(ids)):raise ValueError('Review entries must be nonempty and unique')
    known={q['id']:q for q in data['questions']}
    proposed={q['question_id']:q for q in mapping['questions']}
    if set(ids)-known.keys():raise ValueError('Unknown review question')
    docs={}
    for jp in read(Path(batch)/'batch.json')['jobs']:
        job=read(jp);package=Path(jp).parent/'candidate'
        docs[job['document_id']]={'hash':package_hash(package),'source_hash':job['source_hash'],
                                 'blocks':{b['block_id']:b for b in read_blocks(package)}}
    output=copy.deepcopy(data);out={q['id']:q for q in output['questions']}
    human_count=model_count=0
    for review in reviews:
        q=known[review['id']];proposal=proposed[q['id']]
        if review.get('question_hash')!=gold_question_hash(q) or proposal['question_hash']!=gold_question_hash(q):
            raise ValueError('Source answer or mapping changed after review task')
        if not review.get('reviewer'):raise ValueError('Review must identify its actual author')
        if not isinstance(review.get('approved'),bool):raise ValueError('Explicit review decision required')
        target=out[q['id']]
        if not review['approved']:
            target['review_findings']={'reviewer':review['reviewer'],'kind':kind,'issues':review.get('issues',[])}
            target['status']='source_review_changes_requested'
            target['independent_review']={'reviewer':review['reviewer'],'approved':False,'question_hash':gold_question_hash(target)}
            continue
        if review.get('issues') or review.get('source_correct') is not True or review.get('period_units_conditions_correct') is not True:
            raise ValueError('Approved review must affirm source and financial context with no unresolved issues')
        evidence=review.get('evidence_mapping',[])
        if not isinstance(evidence,list) or any(not isinstance(e,str) for e in evidence) or len(evidence)!=len(set(evidence)):
            raise ValueError('Evidence mapping must be a unique list of document:block IDs')
        if q['category']!='abstention' and not evidence:raise ValueError('Approved answerable question requires explicit evidence mapping')
        allowed={}
        bindings={}
        for ref in proposal['references']:
            did=ref['document_id'];doc=docs[did]
            if doc['hash']!=ref['package_hash'] or doc['source_hash']!=ref['source_hash']:
                raise ValueError('Package/source changed since mapping proposal')
            allowed.setdefault(did,set()).add(ref['page']);bindings[did]=doc['hash']
        for item in evidence:
            did,sep,bid=item.partition(':')
            if not sep or did not in allowed or bid not in docs[did]['blocks']:raise ValueError('Unknown or out-of-document gold evidence')
            block=docs[did]['blocks'][bid]
            if block['page'] not in allowed[did] and not any(r['page'] in allowed[did] for r in block.get('regions',[])):
                raise ValueError('Gold evidence is outside reviewed source pages')
        if q.get('query_context',{}).get('require_permission_denial') and evidence:
            raise ValueError('Unauthorized question must not expose gold content as reader evidence')
        target['evidence']=evidence
        target['annotator']=review['reviewer']
        target['verified_against_original']=True
        target['source_review']={**target.get('source_review',{}),'independent_human_verified':kind=='human',
                                 'latest_reviewer_kind':kind,'latest_reviewer':review['reviewer']}
        target['independent_review']={'reviewer':review['reviewer'],'reviewer_kind':kind,'approved':True,
                                      'question_hash':gold_question_hash(target),'mapping_package_hashes':bindings,
                                      'response_hash':sha(result)}
        # Model review is useful evidence but never impersonates the human source
        # confirmation required by this project. freeze() requires verified.
        target['status']='verified' if kind=='human' else 'model_reviewed_pending_human'
        if kind=='human':human_count+=1
        else:model_count+=1
    output.update(questions_hash=sha(output['questions']),frozen=False,
                  previous_draft_hash=data['questions_hash'],review_import={'response_hash':sha(result),
                  'reviewer_kind':kind,'human_approved':human_count,'model_reviewed':model_count},
                  status='reviewed draft; freeze and document acceptance are separate actions')
    destination=Path(destination)
    if destination.exists():raise ValueError('Do not overwrite prior draft or review work')
    write(destination,output)
    return {'path':str(destination),'human_approved':human_count,'model_reviewed':model_count,
            'frozen':False,'documents_accepted':0}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('suite','proposals','response','batch','destination'):p.add_argument(key)
    a=p.parse_args();print(import_review(a.suite,a.proposals,a.response,a.batch,a.destination))
