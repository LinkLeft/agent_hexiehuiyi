"""Package complete, mechanically verified pages as an on-demand safety fallback.

This does not certify extracted table relations or replace semantic acceptance.
It reuses the shared PDF resource instead of storing full-page raster images.
"""
import argparse
import copy
import shutil
from pathlib import Path

import zstandard as zstd

from .store import read,write,sha,put_object,put_blocks,asset_bytes,size
from .group_revision import raw_blocks
from .workflow import package_hash,report
from .visual_layer import isolated_fingerprint

BASE_FIELDS={'path','sha256','bytes','encoding','uncompressed_bytes','uncompressed_sha256'}


def validate_witness(record,source_pixels,candidate_pixels,source_hash,container_hash):
    if record['source_hash']!=source_hash or record['container_hash']!=container_hash:
        raise ValueError('Full-page witness identifies different files')
    if source_pixels['source_sha256']!=source_hash or candidate_pixels['source_sha256']!=container_hash:
        raise ValueError('Pixel witness identifies different files')
    if record['source_inventory']!=record['candidate_inventory']:
        raise ValueError('Page geometry/text/annotation inventory changed')
    expected={f"page-{p['page']:04d}" for p in record['source_inventory']['pages']}
    if set(source_pixels['groups'])!=expected or set(candidate_pixels['groups'])!=expected:
        raise ValueError('Whole-page witness does not cover every page')
    if source_pixels['groups']!=candidate_pixels['groups']:
        raise ValueError('Full-page pixels changed')
    for samples in source_pixels['groups'].values():
        if [s['dpi'] for s in samples]!=[144,180,216] or any(s['width']<=0 or s['height']<=0 for s in samples):
            raise ValueError('Incomplete resolution witness')


def verify_changed_crops(source,raw,blocks,work):
    work=Path(work);work.mkdir(parents=True,exist_ok=True)
    groups={b['block_id']:b['regions'] for b in blocks if b.get('asset')}
    write(work/'regions.json',groups)
    (work/'container.pdf').write_bytes(raw)
    a=isolated_fingerprint(source,work/'regions.json',work/'source-pixels.json')
    b=isolated_fingerprint(work/'container.pdf',work/'regions.json',work/'candidate-pixels.json')
    if a['groups']!=b['groups']:
        raise ValueError('Replacing the container changed an existing crop')
    return len(groups)


def audit_revision(document):
    document=Path(document);proof=read(document/'full-context-revision.json')
    old=Path(proof['source_document']);job=read(document/'job.json')
    package=document/'candidate';manifest,blocks=raw_blocks(package)
    prior=read(old/'mechanical-audit.json')
    if package_hash(old/'candidate')!=proof['previous_package_hash'] or prior['package_sha256']!=proof['previous_package_hash'] or not prior['mechanical_checks_passed']:
        raise ValueError('Previous package audit changed')
    if sha(prior)!=proof['previous_audit_hash'] or package_hash(package)!=proof['package_hash']:
        raise ValueError('Revision hash changed')
    if sha(Path(job['source_path']).read_bytes())!=job['source_hash']:
        raise ValueError('Original source changed')
    context=manifest['page_context'];raw=asset_bytes(package,context['asset'])
    if context!=proof['page_context']:
        raise ValueError('Page context metadata changed')
    work=document/'full-page-witness'
    record=read(work/'result.json')
    validate_witness(record,read(work/'source-pixels.json'),read(work/'candidate-pixels.json'),job['source_hash'],sha(raw))
    previous,originals=raw_blocks(old/'candidate')
    if len(originals)!=len(blocks) or [b['block_id'] for b in originals]!=[b['block_id'] for b in blocks]:
        raise ValueError('Block inventory changed')
    for before,after in zip(originals,blocks):
        expected=copy.deepcopy(before)
        if proof['container_replaced'] and expected.get('asset'):
            expected['asset']={**{k:v for k,v in context['asset'].items() if k in BASE_FIELDS},
                               'format':'native_pdf_regions','regions':expected['regions'],'pixel_exact_dpi':[144,180,216]}
        if expected!=after:
            raise ValueError('Unexpected text, membership or region change')
    if proof['container_replaced']:
        count=verify_changed_crops(job['source_path'],raw,blocks,document/'work/context-crop-audit')
    else:
        count=0
        # Every region still points at its identical inherited asset.
        for b in blocks:
            if b.get('asset') and b['asset']['sha256']!=context['asset']['sha256']:
                raise ValueError('Unexpected extra resource')
    result={**prior,'package_sha256':proof['package_hash'],'package_bytes':size(package),
            'whole_pages_verified':record['pages'],'whole_page_text_layer_exact':True,
            'whole_page_dpi':[144,180,216],'changed_container_crops_reverified':count,
            'visual_verification_method':'bound complete-page witness plus inherited unchanged crops or freshly compared replacement crops',
            'quality_accepted':False,'source_pdf_required_at_read_time':False}
    write(document/'mechanical-audit.json',result)
    return result


def build(source,destination,overrides):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    if destination.exists():raise ValueError('Use a new output version')
    batch=read(source/'batch.json');jobs=[];records=[]
    known={read(p)['document_id'] for p in batch['jobs']}
    if set(overrides)-known:raise ValueError('Unknown override document')
    for old_job in batch['jobs']:
        old=Path(old_job).parent;job=read(old_job);did=job['document_id']
        package=destination/'documents'/did/'candidate';new=package.parent
        manifest,blocks=raw_blocks(old/'candidate')
        if sha(Path(job['source_path']).read_bytes())!=job['source_hash']:raise ValueError('Source changed')
        previous_hash=package_hash(old/'candidate')
        override=overrides.get(did)
        if override:
            raw=Path(override['container']).read_bytes();witness=Path(override['witness'])
            record=read(witness/'result.json')
        else:
            asset=next(b['asset'] for b in blocks if b.get('asset',{}).get('format')=='native_pdf_regions')
            raw=asset_bytes(old/'candidate',asset);witness=old/'work/full-page-audit'
            record=read(witness/'result.json')
        validate_witness(record,read(witness/'source-pixels.json'),read(witness/'candidate-pixels.json'),job['source_hash'],sha(raw))
        if override:
            compressed=zstd.ZstdCompressor(level=9,write_checksum=True).compress(raw)
            assert zstd.ZstdDecompressor().decompress(compressed)==raw
            stored=compressed if len(compressed)<len(raw) else raw
            base=put_object(package,stored,'.pdf.zst' if stored is compressed else '.pdf')
            if stored is compressed:base.update(encoding='zstandard',uncompressed_bytes=len(raw),uncompressed_sha256=sha(raw))
            for b in blocks:
                if b.get('asset'):b['asset']={**base,'format':'native_pdf_regions','regions':b['regions'],'pixel_exact_dpi':[144,180,216]}
        else:
            base={k:v for k,v in asset.items() if k in BASE_FIELDS}
            for b in blocks:
                if b.get('asset'):
                    ref=b['asset']['path'];dest=package/ref
                    if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old/'candidate'/ref,dest)
        context={'asset':{**base,'format':'native_pdf_document'},
                 'pages':[{k:p[k] for k in ['page','bbox','rotation']} for p in record['source_inventory']['pages']],
                 'full_page_pixels_verified':True,'text_layer_exact':True,'verified_dpi':[144,180,216],
                 'source_hash':job['source_hash'],'container_hash':sha(raw),
                 'witness_digest':sha({'source':read(witness/'source-pixels.json'),'candidate':read(witness/'candidate-pixels.json')})}
        by_id={b['block_id']:b for b in blocks}
        for p in manifest['pages']:p['object']=put_blocks(package,[by_id[key] for key in p['block_ids']])
        manifest.update(version=manifest['version']+1,previous_package_hash=previous_hash,page_context=context,status='needs_review')
        write(package/'manifest.json',manifest)
        (new/'full-page-witness').mkdir(parents=True,exist_ok=True)
        for name in ['result.json','source-pixels.json','candidate-pixels.json']:
            shutil.copyfile(witness/name,new/'full-page-witness'/name)
        job.update(folder=str(new),representation_revision=True,full_context_revision=True)
        write(new/'job.json',job);jobs.append(str(new/'job.json'))
        if (old/'lifecycle.json').exists():shutil.copyfile(old/'lifecycle.json',new/'lifecycle.json')
        task=read(old/'review-task.json');task.pop('task_id',None);task['package_hash']=package_hash(package)
        task['required_checks']=list(dict.fromkeys(task['required_checks']+['full_page_fallback_readable']))
        task['task_id']=sha(task);write(new/'review-task.json',task)
        write(new/'status.json',{'document_id':did,'pages':len(manifest['pages']),'status':'needs_review'})
        write(new/'automatic-checks.json',{'issues':[],'full_page_pixels_verified':True,'quality_accepted':False})
        proof={'source_document':str(old),'previous_package_hash':previous_hash,'package_hash':package_hash(package),
               'previous_audit_hash':sha(read(old/'mechanical-audit.json')),'container_replaced':bool(override),
               'page_context':context,'quality_accepted':False}
        write(new/'full-context-revision.json',proof)
        audit_revision(new)
        records.append({'document_id':did,'pages':len(manifest['pages']),'container_replaced':bool(override),'package_bytes':size(package)})
        print(did,'pages',len(manifest['pages']),'replacement',bool(override),flush=True)
    write(destination/'batch.json',{**batch,'jobs':jobs,'previous_batch':str(source)})
    write(destination/'full-context-build.json',{'documents':records,'quality_accepted':False,'actual_reclaimed_bytes':0})
    return report(destination)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');p.add_argument('overrides')
    a=p.parse_args();r=build(a.source,a.destination,read(a.overrides))
    print({k:v for k,v in r.items() if k not in {'documents','external_referenced_backups'}})
