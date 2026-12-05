"""Check reader self-review quotes against supplied text; leave visual gaps open."""
import re
from .store import read
from .reader_policy import validate_reader_checks

def normalize(text):
    return re.sub(r'\s+','',text).casefold().translate(str.maketrans({'−':'-','–':'-','’':"'",'‘':"'",'“':'"','”':'"'}))

def quote_present(quote,text):
    parts=[normalize(p) for p in re.split(r'\.{3}|…+',quote) if normalize(p)]
    haystack=normalize(text);position=0
    for part in parts:
        index=haystack.find(part,position)
        if index<0:return False
        position=index+len(part)
    return bool(parts)

def audit(run,task):
    tasks={q['id']:q for q in task['questions']};rows=[]
    for answer in run['answers']:
        validate_reader_checks(answer)
        item=tasks[answer['id']];corpus={}
        def add(key,text):corpus[key]=corpus.get(key,'')+'\n'+text
        for ref in item.get('primary_evidence',[]):
            contents=read(ref['evidence_json'])
            for block in contents['requested']+contents['related']:
                if 'page' not in block:continue
                base=f'{ref["document_id"]}:{block["page"]}'
                add(base,block.get('text',''));add(base+':'+block['block_id'],block.get('text',''))
        if run['side']=='source' or answer['fallback_used']:
            from pathlib import Path
            for ref in item['read_evidence']:
                base=f'{ref["document_id"]}:{ref["page"]}'
                if 'native_text' in ref:add(base,Path(ref['native_text']).read_text(encoding='utf-8'))
                else:
                    for block in read(ref['structured_blocks'])['blocks']:
                        add(base,block.get('text',''));add(base+':'+block['block_id'],block.get('text',''))
        for q in answer['evidence_checks']['qualifiers']:
            ref=q['source_ref'];text=corpus.get(ref)
            if text is None:
                # Accommodate explicit page_context suffix without broadening
                # scope to other pages/documents.
                parts=ref.split(':');base=':'.join(parts[:2]);text=corpus.get(base,'')
            literal=quote_present(q['source_quote'],text)
            phrase=normalize(q['answer_phrase']) in normalize(answer['answer'])
            rows.append({'id':answer['id'],'source_ref':ref,'source_quote':q['source_quote'],
                'literal_source_quote_found':literal,'answer_phrase_found':phrase,
                'status':'literal_checks_passed' if literal and phrase else 'needs_semantic_or_visual_review',
                'notice':'Literal matches do not prove semantic fidelity; missing matches can reflect visual-only evidence or nonliteral excerpts.'})
    return {'side':run['side'],'checks':rows,'checked_qualifiers':len(rows),
        'literal_checks_passed':sum(r['status']=='literal_checks_passed' for r in rows),
        'needs_review':[r for r in rows if r['status']!='literal_checks_passed'],
        'semantic_acceptance':False}
