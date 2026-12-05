"""Reversible normalization of coincident, identical PDF text drawing runs."""
import argparse
import copy
import json
import shutil
from pathlib import Path

import zstandard as zstd

from .store import read, write, sha, put_blocks, size
from .workflow import package_hash


def same_paint(a, b):
    if a['text'] != b['text'] or not a['text'].strip(): return False
    if a.get('font') != b.get('font') or a.get('flags') != b.get('flags'): return False
    if abs(a.get('size',0)-b.get('size',0)) > .001: return False
    x,y,u,v = a['bbox']; X,Y,U,V = b['bbox']
    tolerance = min(1.1, a.get('size',0)*.07)
    intersection = max(0,min(u,U)-max(x,X))*max(0,min(v,V)-max(y,Y))
    union = (u-x)*(v-y)+(U-X)*(V-Y)-intersection
    return abs(y-Y) <= .05 and abs(v-V) <= .05 and max(abs(x-X),abs(u-U)) <= tolerance and union > 0 and intersection/union >= .85


def restore_text(block):
    text = block.get('text','')
    expansions = block.get('text_expansions',[])
    if not expansions: return text
    pieces=[]; cursor=0
    for event in expansions:
        pos=event['at']; start,end=event['copy']
        if not 0 <= cursor <= pos <= len(text) or not 0 <= start < end <= pos:
            raise ValueError('Invalid overprint restoration mapping')
        pieces.extend((text[cursor:pos],text[start:end]));cursor=pos
    pieces.append(text[cursor:]); original=''.join(pieces)
    if sha(original.encode()) != block['original_text_sha256']:
        raise ValueError('Overprint text restoration failed')
    return original


def normalize_block(block, atoms):
    result=copy.deepcopy(block)
    if result.get('text_expansions'): return result
    runs=[atoms[a] for a in block.get('atom_ids',[]) if a in atoms]
    original=''.join(a['text']+' ' for a in runs)
    # Do not guess alignment for OCR, edited text, overlays, or unknown schemas.
    if not runs or original != block.get('text',''): return result
    kept=[]; fragments=[]; events=[]; length=0
    for atom in runs:
        match=next((item for item in kept if same_paint(atom,item[0])),None)
        if match:
            events.append({'at':length,'copy':[match[1],match[2]],'atom':atom['id'],'same_as':match[0]['id']})
        else:
            fragment=atom['text']+' '
            kept.append((atom,length,length+len(fragment)))
            fragments.append(fragment);length+=len(fragment)
    if events:
        result.update(text=''.join(fragments),text_expansions=events,original_text_sha256=sha(original.encode()),
                      text_normalization='coincident-identical-paint/1')
        if restore_text(result) != original: raise ValueError('Normalization is not reversible')
    return result


def build(source, destination):
    source, destination=Path(source).resolve(),Path(destination).resolve()
    if destination.exists(): raise ValueError('Choose a new representation version')
    batch=read(source/'batch.json');jobs=[];records=[]
    for jobpath in batch['jobs']:
        job=read(jobpath);old=Path(job['folder']);new=destination/'documents'/job['document_id']
        old_package=old/'candidate';package=new/'candidate'
        old_hash=package_hash(old_package)
        manifest=read(old_package/'manifest.json');new_pages=[];changes=[];assets={}
        for page in manifest['pages']:
            raw=(old_package/page['object']['path']).read_bytes()
            if sha(raw) != page['object']['sha256']: raise ValueError('Corrupted source blocks')
            blocks=json.loads(zstd.ZstdDecompressor().decompress(raw))
            layout=read(old/'layout'/f"{page['page']:04d}.json")
            atoms={a['id']:a for a in layout['atoms']}
            updated=[]
            for b in blocks:
                value=normalize_block(b,atoms)
                if restore_text(value) != b.get('text',''): raise ValueError('Source text changed')
                if value.get('text_expansions'):
                    changes.append({'block_id':b['block_id'],'page':page['page'],'duplicates':len(value['text_expansions']),
                                    'original_text_sha256':value['original_text_sha256'],'reading_text_sha256':sha(value['text'].encode())})
                if value.get('asset'):
                    if value['asset'] != b['asset'] or value.get('regions') != b.get('regions'): raise ValueError('Visual representation changed')
                    assets[value['asset']['path']]=value['asset']
                updated.append(value)
            new_pages.append({**page,'object':put_blocks(package,updated)})
        for ref,asset in assets.items():
            raw=(old_package/ref).read_bytes()
            if sha(raw) != asset['sha256']: raise ValueError('Corrupted visual resource')
            target=package/ref;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        manifest.update(pages=new_pages,version=manifest['version']+1,previous_package_hash=old_hash,
                        text_normalization='coincident-identical-paint/1',status='needs_review')
        write(package/'manifest.json',manifest)
        job.update(folder=str(new),representation_revision=True,backup_reference=str(source/'backups'/(job['source_hash']+'.pdf')))
        write(new/'job.json',job);jobs.append(str(new/'job.json'))
        task=read(old/'review-task.json');task.pop('task_id',None);task['package_hash']=package_hash(package)
        task['required_checks']=list(dict.fromkeys(task['required_checks']+['overprint_normalization_correct']))
        task['task_id']=sha(task);write(new/'review-task.json',task)
        write(new/'automatic-checks.json',{'issues':[],'text_roundtrip':True,'visual_resources_and_regions_unchanged':True,'quality_accepted':False})
        write(new/'status.json',{'status':'needs_review','document_id':job['document_id'],'pages':len(new_pages)})
        record={'document_id':job['document_id'],'source_package_hash':old_hash,'package_hash':package_hash(package),
                'source_package_bytes':size(old_package),'package_bytes':size(package),'changed_blocks':changes,
                'duplicate_runs':sum(c['duplicates'] for c in changes),'exact_text_restoration':True,
                'visual_resources_and_regions_unchanged':True,'inherited_visual_audit':str(old/'mechanical-audit.json')}
        previous=read(old/'mechanical-audit.json')
        if previous['package_sha256'] != old_hash or not previous['mechanical_checks_passed']: raise ValueError('Unbound previous audit')
        write(new/'normalization-audit.json',record);records.append(record)
    write(destination/'batch.json',{**batch,'jobs':jobs,'previous_batch':str(source)})
    summary={'documents':records,'duplicate_runs':sum(r['duplicate_runs'] for r in records),
             'package_bytes':sum(r['package_bytes'] for r in records),'original_bytes':sum(read(p)['original_bytes'] for p in jobs),
             'quality_accepted':False,'actual_reclaimed_bytes':0}
    summary['candidate_saving_ratio']=1-summary['package_bytes']/summary['original_bytes']
    write(destination/'normalization-report.json',summary)
    return summary


def audit_revision(document):
    document=Path(document);proof=read(document/'normalization-audit.json')
    old=Path(proof['inherited_visual_audit']).parent
    previous=read(old/'mechanical-audit.json')
    if package_hash(old/'candidate') != proof['source_package_hash'] or previous['package_sha256'] != proof['source_package_hash']:
        raise ValueError('Inherited evidence changed')
    if not previous['mechanical_checks_passed']: raise ValueError('Inherited evidence was not verified')
    if package_hash(document/'candidate') != proof['package_hash']: raise ValueError('Normalized package changed')
    before=read(old/'candidate/manifest.json');after=read(document/'candidate/manifest.json')
    if len(before['pages']) != len(after['pages']):raise ValueError('Page count changed')
    events=0
    for p,q in zip(before['pages'],after['pages']):
        if p['page'] != q['page'] or p['block_ids'] != q['block_ids']:raise ValueError('Block membership changed')
        originals=json.loads(zstd.ZstdDecompressor().decompress((old/'candidate'/p['object']['path']).read_bytes()))
        candidates=json.loads(zstd.ZstdDecompressor().decompress((document/'candidate'/q['object']['path']).read_bytes()))
        atoms={a['id']:a for a in read(old/'layout'/f"{p['page']:04d}.json")['atoms']}
        if len(originals)!=len(candidates):raise ValueError('Block count changed')
        for a,b in zip(originals,candidates):
            if normalize_block(a,atoms)!=b or restore_text(b)!=a.get('text',''):raise ValueError('Unapproved text transformation')
            events+=len(b.get('text_expansions',[]))
            if b.get('asset'):
                asset=b['asset']
                if sha((document/'candidate'/asset['path']).read_bytes())!=asset['sha256']:raise ValueError('Resource changed')
    job=read(document/'job.json')
    if sha(Path(job['source_path']).read_bytes())!=job['source_hash']:raise ValueError('Original PDF changed')
    result={**previous,'package_sha256':proof['package_hash'],'package_bytes':size(document/'candidate'),
            'normalization_events':events,'exact_source_text_restoration':True,
            'visual_verification_method':'identical assets and regions; inherited v5 pixel evidence',
            'inherited_visual_audit':proof['inherited_visual_audit'],'quality_accepted':False}
    write(document/'mechanical-audit.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('destination')
    args=parser.parse_args();r=build(args.source,args.destination)
    print({k:v for k,v in r.items() if k!='documents'})
