"""Propose traceable source-to-block links, never automatically certify gold.

Only source page, caption identifiers and authored source anchors are used.
Expected answer values are deliberately not searched in candidate content.
"""
import argparse
import re
import unicodedata
from pathlib import Path

from .store import read,write,sha,read_blocks
from .workflow import package_hash
from .evaluation import gold_question_hash


def compact(text):
    return re.sub(r'\s+', '', unicodedata.normalize('NFKC', text)).lower()


def exhibit_numbers(scope):
    match=re.search(r'Exhibits?\s+([0-9]+(?:\s*(?:and|[-–,])\s*[0-9]+)*)',scope,re.I)
    if not match:return []
    body=match[1]
    span=re.fullmatch(r'(\d+)\s*[-–]\s*(\d+)',body)
    if span:
        low,high=map(int,span.groups())
        if not 0<low<=high<=low+30:raise ValueError('Invalid exhibit range')
        return list(range(low,high+1))
    return list(dict.fromkeys(map(int,re.findall(r'\d+',body))))


def propose_ref(reference,blocks):
    page=reference['page'];by_id={b['block_id']:b for b in blocks}
    local=[b for b in blocks if b['page']==page]
    captions=exhibit_numbers(reference.get('scope',''))
    anchor=reference.get('text_anchor')
    evidence=set();matches=[];issues=[]
    if anchor:
        wanted=compact(anchor)
        found=[b for b in local if wanted in compact(b.get('text',''))]
        if not found:
            # An anchor split across adjacent text blocks must not be treated as
            # absent merely because each individual fragment is incomplete.
            text='';offsets=[]
            for b in local:
                segment=compact(b.get('text',''));offsets.append((len(text),len(text)+len(segment),b));text+=segment
            start=text.find(wanted)
            if start>=0:found=[b for left,right,b in offsets if left<start+len(wanted) and right>start]
        evidence.update(b['block_id'] for b in found)
        matches.append({'type':'text_anchor','anchor':anchor,'block_ids':[b['block_id'] for b in found]})
        issues.append('An anchor locates a passage but does not certify that every required fact is covered.')
    elif captions:
        for number in captions:
            pattern=re.compile(rf'\bExhibit\s+{number}\s*:',re.I)
            found=[]
            for b in blocks:
                if not pattern.search(b.get('text','')):continue
                parents={b['block_id'],*b.get('visual_evidence_ids',[])}
                relevant=b['page']==page or any(any(r['page']==page for r in by_id[key].get('regions',[])) for key in parents if key in by_id)
                if relevant:found.append(b)
            owners={key for b in found for key in b.get('visual_evidence_ids',[]) if key in by_id and by_id[key].get('asset')}
            evidence.update(b['block_id'] for b in found);evidence.update(owners)
            matches.append({'type':'exhibit','number':number,'caption_ids':[b['block_id'] for b in found],
                            'visual_candidates':sorted(owners)})
            if len(owners)!=1:issues.append(f'Exhibit {number} has {len(owners)} visual candidates; source-region review required.')
    else:
        issues.append('Source is specified only at page level; reviewer must select the required passage or figure.')
    return {'page':page,'scope':reference.get('scope'),'candidate_ids':sorted(evidence),'matches':matches,
            'page_block_ids':[b['block_id'] for b in local],'issues':issues,
            'status':'proposed_needs_review' if evidence else 'page_only_needs_review',
            'gold_evidence_verified':False}


def build(suite,batch,destination):
    data=read(suite)
    if data.get('questions_hash')!=sha(data['questions']):raise ValueError('Question draft changed without updating its identity')
    docs={}
    for jp in read(Path(batch)/'batch.json')['jobs']:
        job=read(jp);package=Path(jp).parent/'candidate'
        docs[job['document_id']]={'job':job,'package':package,'hash':package_hash(package),'blocks':read_blocks(package)}
    proposals=[]
    for q in data['questions']:
        refs=[]
        for reference in q['source_refs']:
            doc=docs[reference['document_id']]
            if reference['source_hash']!=doc['job']['source_hash']:raise ValueError('Question source and package source differ')
            proposal=propose_ref(reference,doc['blocks'])
            proposal.update(document_id=reference['document_id'],source_hash=reference['source_hash'],package_hash=doc['hash'])
            refs.append(proposal)
        proposals.append({'question_id':q['id'],'question_hash':gold_question_hash(q),'split':q['split'],
                          'references':refs,'selected_gold_evidence':[], 'reviewer':'','approved':False})
    result={'schema':'benchmark-mapping-proposals/1','suite_questions_hash':data['questions_hash'],
            'questions':proposals,'questions_with_any_anchor_candidates':sum(any(r['candidate_ids'] for r in q['references']) for q in proposals),
            'questions_with_all_references_anchored':sum(all(r['candidate_ids'] for r in q['references']) for q in proposals),
            'verified_gold_mappings':0,'modifies_document_packages':False,'expected_answers_used_for_matching':False}
    destination=Path(destination)
    if destination.exists():raise ValueError('Do not overwrite mapping review work')
    write(destination,result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('suite');p.add_argument('batch');p.add_argument('destination');a=p.parse_args()
    r=build(a.suite,a.batch,a.destination);print({k:v for k,v in r.items() if k!='questions'})
