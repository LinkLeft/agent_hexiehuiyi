"""Whole-page checks for native resource containers, beyond selected crops."""
import argparse
from pathlib import Path

import fitz

from .store import read,write,sha,asset_bytes
from .group_revision import raw_blocks
from .workflow import package_hash
from .visual_layer import isolated_fingerprint
from ..conversion.extract import PDF_LOCK


def page_inventory(path):
    with PDF_LOCK, fitz.open(path) as pdf:
        pages=[]
        for n,page in enumerate(pdf,1):
            original_rotation=page.rotation
            crop=list(page.cropbox);media=list(page.mediabox)
            page.set_rotation(0)
            pages.append({'page':n,'rotation':original_rotation,'cropbox':crop,'mediabox':media,
                          'bbox':list(page.rect),'text_hash':sha(page.get_text().encode('utf-8')),
                          'links':len(page.get_links()),'annotations':len(list(page.annots() or [])),
                          'widgets':len(list(page.widgets() or []))})
        return {'pages':pages,'embedded_files':pdf.embfile_names(),'page_count':len(pdf)}


def compare(source,candidate,work):
    source,candidate,work=Path(source),Path(candidate),Path(work)
    work.mkdir(parents=True,exist_ok=True)
    before,after=page_inventory(source),page_inventory(candidate)
    if before['page_count']!=after['page_count']:
        raise ValueError('Native container changed page count')
    geometry=['page','rotation','cropbox','mediabox','bbox']
    changed_geometry=[a['page'] for a,b in zip(before['pages'],after['pages'])
                      if any(a[k]!=b[k] for k in geometry)]
    if changed_geometry:
        return {'pages':before['page_count'],'geometry_changed':changed_geometry,
                'pixel_exact_pages':0,'unchecked_pages':list(range(1,before['page_count']+1)),
                'full_page_pixels_passed':False}
    groups={f"page-{p['page']:04d}":[{'page':p['page'],'bbox':p['bbox']}] for p in before['pages']}
    write(work/'regions.json',groups)
    source_pixels=isolated_fingerprint(source,work/'regions.json',work/'source-pixels.json')
    candidate_pixels=isolated_fingerprint(candidate,work/'regions.json',work/'candidate-pixels.json')
    mismatches=[n for n in groups if source_pixels['groups'][n]!=candidate_pixels['groups'][n]]
    fields=['text_hash','links','annotations','widgets']
    differences={field:[a['page'] for a,b in zip(before['pages'],after['pages']) if a[field]!=b[field]] for field in fields}
    result={'source_hash':sha(source.read_bytes()),'container_hash':sha(candidate.read_bytes()),
            'pages':before['page_count'],'dpi':[144,180,216], 'geometry_changed':[],
            'changed_pages':mismatches,'full_page_pixels_passed':not mismatches,
            'pixel_exact_pages':before['page_count']-len(mismatches),'unchecked_pages':[],
            'other_page_differences':differences,
            'embedded_file_names_equal':before['embedded_files']==after['embedded_files'],
            'source_inventory':before,'candidate_inventory':after,
            'scope':'full visible page pixels at three resolutions in MuPDF; not arbitrary renderer equivalence or semantic QA'}
    write(work/'result.json',result)
    return result


def audit_document(document):
    document=Path(document);job=read(document/'job.json')
    package=document/'candidate'
    manifest,blocks=raw_blocks(package)
    if sha(Path(job['source_path']).read_bytes())!=job['source_hash']:
        raise ValueError('Original PDF changed')
    assets={b['asset']['path']:b['asset'] for b in blocks if b.get('asset',{}).get('format')=='native_pdf_regions'}
    if len(assets)!=1:
        raise ValueError('Whole-page audit requires a single native container')
    asset=next(iter(assets.values()))
    work=document/'work/full-page-audit';work.mkdir(parents=True,exist_ok=True)
    candidate=work/'decoded-container.pdf';candidate.write_bytes(asset_bytes(package,asset))
    result=compare(job['source_path'],candidate,work)
    result.update(document_id=job['document_id'],package_hash=package_hash(package),
                  source_hash=job['source_hash'],container_asset=asset,
                  quality_accepted=False,original_deleted=False)
    write(document/'full-page-audit.json',result)
    return result


def batch_audit(batch):
    batch=Path(batch);results=[]
    for path in read(batch/'batch.json')['jobs']:
        r=audit_document(Path(path).parent);results.append(r)
        print(r['document_id'],r['pages'],'changed',len(r.get('changed_pages',[])),flush=True)
    result={'documents':[{k:v for k,v in r.items() if k not in {'source_inventory','candidate_inventory','container_asset'}} for r in results],
            'checked_pages':sum(r['pages'] for r in results),
            'pixel_exact_pages':sum(r['pixel_exact_pages'] for r in results),
            'all_full_page_pixels_passed':all(r['full_page_pixels_passed'] for r in results),
            'quality_accepted':False}
    write(batch/'full-page-audit.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch');a=p.parse_args()
    r=batch_audit(a.batch);print({k:v for k,v in r.items() if k!='documents'})
