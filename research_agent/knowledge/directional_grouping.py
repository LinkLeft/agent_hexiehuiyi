"""Directional, unique caption ownership; candidates still require visual review.

Uses parser geometry only, never evaluation annotations or document identities.
"""
import copy
import re
import fitz

TITLE = re.compile(r'^\s*(?:exhibit|figure|fig\.?|chart|图表|图)\s*\d+', re.I)
NOTE = re.compile(r'^\s*(?:source\s*[:：]|notes?\s*[:：]|assumes?\b)|\bimplied assumes\b', re.I)
STOP = {'with','from','that','this','have','their','were','will','into','than','more','research','source','exhibit','table','data','note'}

def tokens(text):
    return set(re.findall(r'\b[a-z]{4,}\b',text.lower()))-STOP

def rect(block):
    return fitz.Rect(block['bbox'])

def overlap(a,b):
    return max(0,min(a.x1,b.x1)-max(a.x0,b.x0))/max(1,min(a.width,b.width))

def union(items):
    box=fitz.Rect(items[0])
    for item in items[1:]:box|=fitz.Rect(item)
    return box

def group_page(page, suggestions=()):
    page=copy.deepcopy(page)
    blocks=page['blocks'];atoms={a['id']:a for a in page.get('atoms',[])}
    bounds=fitz.Rect(0,0,page['width'],page['height'])
    for b in blocks:
        # Parser proposals can cover several columns. Native atom bounds locate
        # the actual text; preserve proposals and all original atoms/content.
        if b['kind']=='text' and b.get('atom_ids') and b.get('extraction')!='ocr_candidate':
            boxes=[atoms[k]['bbox'] for k in b['atom_ids'] if k in atoms]
            if len(boxes)==len(b['atom_ids']):
                b['layout_bbox']=b['bbox'];b['bbox']=list(union(boxes)&bounds)
    texts=[b for b in blocks if b['kind']=='text' and not b.get('source_overlay')]
    figures=[b for b in blocks if b['kind']!='text']
    original={b['block_id']:rect(b) for b in figures}
    # Coarse uncovered graphics and publisher logos remain available, but do
    # not compete with real plot/table proposals for captions and footnotes.
    owners=[b for b in figures if b['kind'] in {'chart','image','table'} and rect(b).width>=60 and rect(b).height>=30]
    assigned={b['block_id']:[] for b in figures};claimed={};member_boxes={}
    ordered=sorted(texts,key=lambda b:(rect(b).y0,rect(b).x0,b['block_id']))
    for t in ordered:
        box=rect(t);text=t.get('text','').strip();title=bool(TITLE.search(text));note=bool(NOTE.search(text))
        if not(title or note):continue
        candidates=[]
        for f in owners:
            r=original[f['block_id']]
            if overlap(r,box)<.65:continue
            if title:
                gap=r.y0-box.y1
                if -12<=gap<=65:candidates.append((max(0,gap),abs(r.x0-box.x0),f))
            else:
                gap=box.y0-r.y1
                # Notes can lie inside an oversized plot proposal's bottom.
                if -45<=gap<=55 and box.y0>=r.y0+r.height*.55:
                    candidates.append((max(0,gap),abs(r.x0-box.x0),f))
        if candidates:
            f=min(candidates,key=lambda x:(x[0],x[1],x[2]['block_id']))[2]
            assigned[f['block_id']].append(t);claimed[t['block_id']]=f['block_id']
    # A parser may join the next exhibit title to an explanatory paragraph.
    # Locate native caption atoms, and retain the complete paragraph as context
    # without stretching the image across unrelated text/columns.
    for t in texts:
        if t['block_id'] in claimed:continue
        native=[atoms[k] for k in t.get('atom_ids',[]) if k in atoms]
        starts=[a for a in native if TITLE.search(a.get('text',''))]
        for a in starts:
            ar=fitz.Rect(a['bbox']);candidates=[]
            for f in owners:
                r=original[f['block_id']]
                if overlap(ar,r)>=.65 and -12<=r.y0-ar.y1<=65:
                    candidates.append((abs(r.y0-ar.y1),abs(r.x0-ar.x0),f))
            if not candidates:continue
            f=min(candidates,key=lambda x:(x[0],x[1],x[2]['block_id']))[2];r=original[f['block_id']]
            lines=[fitz.Rect(x['bbox']) for x in native if fitz.Rect(x['bbox']).y0>=ar.y0-.5
                   and fitz.Rect(x['bbox']).y1<=max(ar.y1,r.y0+5) and overlap(fitz.Rect(x['bbox']),r)>=.65]
            assigned[f['block_id']].append(t);claimed[t['block_id']]=f['block_id']
            member_boxes[t['block_id']]=union(lines or [ar]);break
    # Continue a footnote chain past the first "Source:" line, while stopping
    # at a title, heading, large gap, other owner, or unrelated long paragraph.
    for f in owners:
        key=f['block_id'];r=original[key]
        notes=[t for t in assigned[key] if NOTE.search(t.get('text',''))]
        if not notes:continue
        bottom=max(rect(t).y1 for t in notes)
        for t in ordered:
            box=rect(t);text=t.get('text','').strip()
            if box.y0<bottom-1 or overlap(r,box)<.65:continue
            if box.y0-bottom>13:break
            if t['block_id'] in claimed or TITLE.search(text) or 'header' in t.get('role',''):break
            native=[atoms[k] for k in t.get('atom_ids',[]) if k in atoms]
            small=box.height<=28 and len(text)<550
            if native:
                small=small and max(a.get('size',a.get('font_size',8)) for a in native)<=9
            if not small:break
            assigned[key].append(t);claimed[t['block_id']]=key;bottom=box.y1
    for f in figures:
        key=f['block_id'];members=assigned[key];r=original[key]
        if members:r=union([r,*[member_boxes.get(t['block_id'],rect(t)) for t in members]])
        r=(r+(-2,-2,2,2))&bounds
        partial=[{'block_id':t['block_id'],'page':page['page'],'bbox':list(member_boxes[t['block_id']]),'role':'caption_fragment'}
                 for t in members if t['block_id'] in member_boxes]
        ids=sorted(t['block_id'] for t in members if t['block_id'] not in member_boxes)
        contexts=[p['block_id'] for p in partial]
        titles=[t for t in members if TITLE.search(t.get('text',''))]
        if titles:
            top=min(rect(t).y0 for t in titles)
            for t in texts:
                box=rect(t)
                if t['block_id'] in claimed or NOTE.search(t.get('text','')) or 'header' in t.get('role',''):continue
                if 0<=top-box.y1<=24 and overlap(box,original[key])>=.65 and len(t.get('text',''))>=80:
                    contexts.append(t['block_id'])
        # A benchmark explanation may precede several side-by-side plots. Link
        # repeated labels/metrics as context, never crop all intervening prose.
        vocabulary=tokens(f.get('text','')+' '+' '.join(t.get('text','') for t in members))
        for t in texts:
            box=rect(t);text=t.get('text','')
            if t['block_id'] in claimed or len(text)<100 or len(text)>1500 or 'header' in t.get('role',''):continue
            if 0<=original[key].y0-box.y1<=400 and overlap(box,original[key])>=.2 and len(vocabulary&tokens(text))>=3:
                contexts.append(t['block_id'])
        # A model plot box may extend into a neighbouring caption column.
        # Propose a narrower boundary only when no owned native text is cut;
        # retain full-page fallback and require visual review of vector edges.
        collision_trim=False
        native_boxes=[fitz.Rect(atoms[k]['bbox']) for k in f.get('atom_ids',[]) if k in atoms]
        owned=[*native_boxes,*[member_boxes.get(t['block_id'],rect(t)) for t in members]]
        for t in texts:
            box=rect(t)
            if not TITLE.search(t.get('text','')) or claimed.get(t['block_id']) in {None,key}:continue
            if not r.intersects(box):continue
            if box.x0>r.x0+r.width*.8 and all(b.x1<=box.x0-2 for b in owned):
                r.x1=min(r.x1,box.x0-2);collision_trim=True
            elif box.x1<r.x0+r.width*.2 and all(b.x0>=box.x1+2 for b in owned):
                r.x0=max(r.x0,box.x1+2);collision_trim=True
        f.update(bbox=list(r),regions=[{'page':page['page'],'bbox':list(r)}],
            member_ids=[key,*ids],related_ids=ids,context_ids=sorted(set(contexts)),
            partial_member_regions=partial,
            grouping_reasons=['directional_unique_ownership','native_text_bounds']+(['neighbour_caption_collision_candidate'] if collision_trim else []),
            review_status='needs_review',group_version=2)
    # A scanned research page gets section-sized visual access, never trusted
    # OCR facts. Original full-page resources remain available as a fallback.
    ocr=[b for b in texts if b.get('extraction')=='ocr_candidate']
    if ocr and sum(len(a.get('text','')) for a in atoms.values())<80:
        headers=[b for b in ocr if 'header' in b.get('role','')]
        for header in headers:
            h=rect(header)
            if h.width<100 or h.y0<bounds.height*.12:continue
            following=[rect(t).y0 for t in headers if rect(t).y0>h.y1 and overlap(h,rect(t))>.7]
            stop=min(following,default=bounds.height)
            choices=sorted([t for t in ocr if rect(t).y0>=h.y0-1 and rect(t).y1<=stop and overlap(h,rect(t))>.7],key=lambda t:rect(t).y0)
            members=[];bottom=h.y1
            for t in choices:
                if rect(t).y0-bottom>32 or t.get('role') in {'page_footer','page_header'}:break
                members.append(t);bottom=max(bottom,rect(t).y1)
            if len(members)<2:continue
            box=(union([rect(t) for t in members])+(-2,-2,2,2))&bounds
            key=header['block_id']+'-section'
            blocks.append({'block_id':key,'page':page['page'],'bbox':list(box),'kind':'image',
                'role':'scanned_section','text':'','extraction':'ocr_section_visual',
                'atom_ids':[],'primitive_ids':[],'member_ids':[key,*[t['block_id'] for t in members]],
                'related_ids':[t['block_id'] for t in members],'context_ids':[],
                'regions':[{'page':page['page'],'bbox':list(box)}],
                'grouping_reasons':['scanned_section_boundaries'],'review_status':'needs_review','group_version':2})
    return page
