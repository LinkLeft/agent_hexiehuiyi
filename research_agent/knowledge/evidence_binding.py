"""Tool-issued, source-bound references. Text matching is not semantic acceptance."""
import re
from .store import sha,get_document_manifest,read_blocks,read_figure

def catalog(manifest, blocks):
    result=[]
    for block in blocks:
        if 'page' not in block:continue
        record={'schema':'evidence-reference/1','document_id':manifest['document_id'],
            'manifest_sha256':sha(manifest),'source_hash':manifest.get('source_hash'),
            'block_id':block['block_id'],'page':block['page'],'bbox':block.get('bbox'),
            'text_sha256':sha(block.get('text','').encode('utf-8')),
            'requires_vision':bool(block.get('requires_vision') or block.get('asset')),
            'visual_asset_sha256':block.get('asset',{}).get('sha256'),
            'visual_regions':block.get('regions',[])}
        record['reference_id']='ev_'+sha(record)
        result.append(record)
    return result

def canonical(text):
    # Retain punctuation/digits; normalize only spacing and typography.
    translate=str.maketrans({'’':"'",'‘':"'",'“':'"','”':'"','–':'-','−':'-'})
    chars=[];offsets=[]
    for i,c in enumerate(text):
        if c.isspace():continue
        chars.append(c.translate(translate).lower());offsets.append(i)
    return ''.join(chars),offsets

def quote_spans(quote,text):
    haystack,offsets=canonical(text);cursor=0;spans=[]
    pieces=[p for p in re.split(r'\.{3}|…+',quote) if p.strip()]
    if not pieces:return None
    for piece in pieces:
        needle,_=canonical(piece)
        if not needle:return None
        found=haystack.find(needle,cursor)
        if found<0:return None
        spans.append({'start':offsets[found],'end':offsets[found+len(needle)-1]+1,
                      'source_text':text[offsets[found]:offsets[found+len(needle)-1]+1]})
        cursor=found+len(needle)
    return spans

def resolve_quote(package,quote,block_ids=None,principal='local-owner'):
    """Only search the caller-authorized evidence scope; never guess a block ID."""
    if not isinstance(quote,str) or not quote.strip():raise ValueError('Nonempty source quote required')
    blocks=read_blocks(package,block_ids,principal)
    refs={r['block_id']:r for r in catalog(get_document_manifest(package),blocks)}
    matches=[]
    for block in blocks:
        if block.get('extraction')=='ocr_candidate' or block['block_id'] not in refs:continue
        spans=quote_spans(quote,block.get('text',''))
        if spans:
            binding={'reference':refs[block['block_id']],'quote':quote,'spans':spans,'method':'literal_native_text'}
            binding['binding_id']='quote_'+sha(binding);matches.append(binding)
    return {'status':'bound' if len(matches)==1 else ('ambiguous' if matches else 'needs_visual_or_source_review'),
        'matches':matches,'semantic_acceptance':False,
        'notice':'No nearest-block fallback. A unique literal match certifies location, not interpretation.'}

def validate_binding(package,binding,principal='local-owner'):
    ref=binding['reference']
    blocks=read_blocks(package,[ref['block_id']],principal)
    actual=catalog(get_document_manifest(package),blocks)
    if len(actual)!=1 or actual[0]!=ref:raise ValueError('Stale or altered evidence reference')
    payload={k:v for k,v in binding.items() if k!='binding_id'}
    if binding.get('method')=='visual_review_attestation':
        from pathlib import Path
        image=read_figure(package,ref['block_id'],principal=principal,exact_region=True)
        if sha(Path(image['path']).read_bytes())!=binding.get('image_sha256'):
            raise ValueError('Reviewed image changed')
        if not binding.get('review_record_sha256') or not binding.get('reviewer'):
            raise ValueError('Visual review provenance missing')
        if binding.get('binding_id')!='visual_'+sha(payload):raise ValueError('Altered visual binding')
        return True  # Identity/integrity only, not proof the model read correctly.
    expected=quote_spans(binding['quote'],blocks[0].get('text',''))
    if not expected or binding.get('spans')!=expected:raise ValueError('Quote does not match referenced source span')
    if binding.get('method')!='literal_native_text' or binding.get('binding_id')!='quote_'+sha(payload):
        raise ValueError('Altered quote binding')
    return True

def bind_visual_observation(package,block_id,quote,reviewer,review_record_sha256,principal='local-owner'):
    """Bind a declared visual review to an exact crop; never certify its truth."""
    from pathlib import Path
    if not all(isinstance(v,str) and v.strip() for v in (quote,reviewer,review_record_sha256)):
        raise ValueError('Quote, reviewer and review record hash required')
    blocks=read_blocks(package,[block_id],principal)
    if len(blocks)!=1 or not blocks[0].get('asset'):raise ValueError('Visual observation requires an actual figure resource')
    figure=read_figure(package,block_id,principal=principal,exact_region=True)
    binding={'reference':catalog(get_document_manifest(package),blocks)[0],'quote':quote,
        'method':'visual_review_attestation','image_sha256':sha(Path(figure['path']).read_bytes()),
        'reviewer':reviewer,'review_record_sha256':review_record_sha256,'semantic_acceptance':False}
    binding['binding_id']='visual_'+sha(binding)
    return binding

def validate_answer_bindings(package,answer,principal='local-owner'):
    """Refuse a plausible-looking free-form block ID as a checked citation."""
    for qualifier in answer.get('evidence_checks',{}).get('qualifiers',[]):
        binding=qualifier.get('source_binding')
        if not binding:raise ValueError('Qualifier needs a tool-issued source binding')
        validate_binding(package,binding,principal)
        if qualifier.get('source_ref')!=binding['reference']['reference_id']:
            raise ValueError('Citation differs from tool-issued reference')
        if qualifier.get('source_quote')!=binding['quote']:
            raise ValueError('Quoted text differs from checked binding')
    return True

if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument('package');p.add_argument('quote');p.add_argument('--blocks',nargs='+');p.add_argument('--principal',default='local-owner')
    a=p.parse_args();print(json.dumps(resolve_quote(a.package,a.quote,a.blocks,a.principal),ensure_ascii=False,indent=2))
