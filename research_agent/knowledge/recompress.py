"""Repack immutable evidence bytes; never infer or discard document content."""
import copy
from pathlib import Path
import zstandard as zstd
from .store import read,write,sha,size,encoded,put_object,asset_bytes,read_blocks
from .workflow import package_hash
from .group_revision import raw_blocks

PHYSICAL = {'path','sha256','bytes','encoding','uncompressed_bytes','uncompressed_sha256'}

def logical(block):
    result=copy.deepcopy(block)
    if 'asset' in result:
        result['asset']={k:v for k,v in result['asset'].items() if k not in PHYSICAL}
    return result

def recompress_package(source, destination, level=19):
    source,destination=Path(source).resolve(),Path(destination).resolve()
    if source==destination or destination.exists():
        raise ValueError('Recompression requires a new, separate destination')
    if not 1<=level<=22:raise ValueError('Invalid Zstandard level')
    source_api=read_blocks(source)  # Authorization, integrity and public reader baseline.
    manifest,blocks=raw_blocks(source)  # Never persist the reader's decorated OCR view.
    digest=package_hash(source);replacements={};proof=[]
    def replace_asset(asset):
        old=asset['path']
        if old not in replacements:
            raw=asset_bytes(source,asset)
            stored=(source/old).read_bytes()
            # Image readers currently return the image file directly. Do not
            # introduce a .png.zst/.webp.zst path those readers cannot display.
            native=asset.get('format') in {'native_pdf_regions','native_pdf_document'} or Path(old).suffix=='.pdf'
            candidate=zstd.ZstdCompressor(level=level,write_checksum=True).compress(raw) if native else stored
            if native and zstd.ZstdDecompressor().decompress(candidate)!=raw:
                raise ValueError('Resource roundtrip mismatch')
            if native and len(candidate)<len(stored):
                suffix=Path(old).suffix
                suffix=suffix if suffix=='.zst' else suffix+'.zst'
                new=put_object(destination,candidate,suffix)
                new.update(encoding='zstandard',uncompressed_bytes=len(raw),uncompressed_sha256=sha(raw))
            else:
                new=put_object(destination,stored,Path(old).suffix)
                new.update({k:asset[k] for k in ('encoding','uncompressed_bytes','uncompressed_sha256') if k in asset})
            if asset_bytes(destination,new)!=raw:raise ValueError('Written resource mismatch')
            replacements[old]=new
            proof.append({'old_path':old,'new_path':new['path'],'before_bytes':len(stored),
                          'after_bytes':new['bytes'],'decoded_sha256':sha(raw),'decoded_bytes_equal':True})
        else:
            if sha(asset_bytes(source,asset))!=sha(asset_bytes(destination,replacements[old])):
                raise ValueError('Conflicting aliases for resource')
        return {**{k:v for k,v in asset.items() if k not in PHYSICAL},**replacements[old]}
    updated=[]
    for b in blocks:
        b=copy.deepcopy(b)
        if 'asset' in b:b['asset']=replace_asset(b['asset'])
        updated.append(b)
    output=copy.deepcopy(manifest)
    if output.get('page_context'):
        output['page_context']['asset']=replace_asset(output['page_context']['asset'])
    if output.get('summary'):
        from .summary import copy_summary_object
        output['summary']=copy_summary_object(source,destination,output['summary'])
    indexed={b['block_id']:b for b in updated}
    for page in output['pages']:
        rows=[indexed[key] for key in page['block_ids']]
        raw=encoded(rows)
        candidates=[zstd.ZstdCompressor(level=l,write_checksum=True).compress(raw) for l in sorted({9,level})]
        packed=min(candidates,key=len)
        if zstd.ZstdDecompressor().decompress(packed)!=raw:raise ValueError('Block roundtrip mismatch')
        page['object']=put_object(destination,packed,'.json.zst')
    output.update(status='needs_review',version=manifest.get('version',1)+1,
        previous_package_hash=digest,storage_repack={'codec':'zstandard','maximum_level':level,
        'decoded_resources_identical':True,'semantic_acceptance':False})
    write(destination/'manifest.json',output)
    _,reread=raw_blocks(destination)
    if [logical(b) for b in reread]!=[logical(b) for b in blocks]:
        raise ValueError('Logical content changed')
    if [logical(b) for b in read_blocks(destination)]!=[logical(b) for b in source_api]:
        raise ValueError('Public reader behavior changed')
    if package_hash(source)!=digest:raise ValueError('Source package changed during repack')
    return {'source_package_hash':digest,'package_hash':package_hash(destination),
        'source_bytes':size(source),'candidate_bytes':size(destination),
        'smaller':size(destination)<size(source),'block_count':len(blocks),
        'logical_blocks_equal':True,'public_reader_equal':True,'resource_proofs':proof,'production_acceptance':False,
        'actual_reclaimed_bytes':0}

if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('destination');p.add_argument('--level',type=int,default=19)
    a=p.parse_args();result=recompress_package(a.source,a.destination,a.level)
    write(Path(a.destination).parent/'recompression-proof.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))
