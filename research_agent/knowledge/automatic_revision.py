"""Rebuild group metadata against an unchanged verified complete container."""
import copy
from pathlib import Path
import zstandard as zstd
from .store import read, write, sha, size, encoded, put_object, asset_bytes, cross_page_owners, safe_path
from .group_revision import raw_blocks
from .directional_grouping import group_page
from .workflow import package_hash

def revise(source, destination, parsed_pages):
    source=Path(source);destination=Path(destination)
    if destination.exists():raise ValueError('New version must use an empty destination')
    before_hash=package_hash(source);manifest,old=raw_blocks(source)
    context=manifest.get('page_context',{})
    if not context.get('full_page_pixels_verified') or not context.get('text_layer_exact'):
        raise ValueError('Regrouping requires a verified complete visual/text container')
    asset_bytes(source,context['asset'])  # Verify encoded and decoded content.
    updates={};new=[]
    original_ids={b['block_id'] for b in old}
    if {p['page'] for p in parsed_pages}!={p['page'] for p in manifest['pages']}:
        raise ValueError('All pages must be explicitly supplied')
    for page in parsed_pages:
        if page.get('source_hash')!=manifest['source_hash']:
            raise ValueError('Parsed page belongs to another source')
        for b in group_page(page)['blocks']:
            if b['block_id'] in original_ids:updates[b['block_id']]=b
            else:new.append(b)
    fields=('bbox','layout_bbox','regions','member_ids','related_ids','context_ids','partial_member_regions','grouping_reasons','review_status','group_version')
    blocks=copy.deepcopy(old);changed=[]
    for b in blocks:
        u=updates.get(b['block_id'])
        if u is None:continue
        for field in fields:
            if field in u:b[field]=copy.deepcopy(u[field])
        if b.get('asset'):
            if b['asset'].get('format')!='native_pdf_regions':raise ValueError('Cannot change a cached bitmap crop')
            b['asset']['regions']=copy.deepcopy(b['regions']);changed.append(b['block_id'])
    for b in new:
        b['asset']=copy.deepcopy(context['asset']);b['asset'].update(format='native_pdf_regions',regions=b['regions'])
        blocks.append(b);changed.append(b['block_id'])
    # Text, atom ownership, and unverified OCR are never rewritten by regrouping.
    by_id={b['block_id']:b for b in blocks}
    for b in old:
        for field in ('text','atom_ids','extraction','overprint'):
            if by_id[b['block_id']].get(field)!=b.get(field):raise AssertionError('Content changed')
    refs={context['asset']['path']:context['asset']}
    for b in blocks:
        if b.get('asset'):refs[b['asset']['path']]=b['asset']
    for path,ref in refs.items():
        raw=safe_path(source,path).read_bytes()
        if sha(raw)!=ref['sha256']:raise ValueError('Resource integrity failure')
        target=safe_path(destination,path);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
    for page in manifest['pages']:
        items=[b for b in blocks if b['page']==page['page']]
        raw=encoded(items);choices=[zstd.ZstdCompressor(level=level,write_checksum=True).compress(raw) for level in (9,19)]
        page['object']=put_object(destination,min(choices,key=len),'.json.zst');page['block_ids']=[b['block_id'] for b in items]
    manifest.update(version=manifest.get('version',1)+1,status='needs_review',previous_package_hash=before_hash,
        figure_ids=[b['block_id'] for b in blocks if b.get('asset')],cross_page_owners=cross_page_owners(blocks),
        grouping_revision={'method':'directional_unique_ownership/2','semantic_acceptance':False,'new_visual_sections':len(new)})
    write(destination/'manifest.json',manifest)
    if package_hash(source)!=before_hash:raise AssertionError('Source package changed')
    return {'document_id':manifest['document_id'],'source_package':str(source),'candidate_package':str(destination),
        'source_package_hash':before_hash,'candidate_package_hash':package_hash(destination),
        'source_bytes':size(source),'candidate_bytes':size(destination),'original_pdf_bytes':manifest['original_bytes'],
        'original_blocks_retained':len(old),'new_visual_sections':len(new),'changed_groups':changed,
        'all_original_text_and_atom_ids_equal':True,'all_visual_resource_bytes_identical':True,
        'full_page_context_identical':manifest['page_context']==context,'semantic_acceptance':False}
