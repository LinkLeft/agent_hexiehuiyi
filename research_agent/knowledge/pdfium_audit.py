"""Independent-renderer full-page comparison; source/candidate run in separate processes."""
import argparse
import subprocess
import sys
from pathlib import Path

from .store import read,write,sha,asset_bytes
from .workflow import package_hash


def fingerprint(source,output):
    import pypdfium2 as pdfium
    source=Path(source);pages=[]
    pdf=pdfium.PdfDocument(str(source))
    try:
        for n in range(len(pdf)):
            page=pdf[n]
            try:
                bitmap=page.render(scale=2.5)
                try:
                    image=bitmap.to_pil().convert('RGB')
                    pages.append({'page':n+1,'dpi':180,'width':image.width,'height':image.height,
                                  'sha256':sha(image.tobytes())})
                finally:bitmap.close()
            finally:page.close()
    finally:pdf.close()
    write(output,{'source_hash':sha(source.read_bytes()),'pdfium_version':str(pdfium.PDFIUM_INFO),
                  'pypdfium_version':str(pdfium.PYPDFIUM_INFO),'pages':pages})


def worker(source,output):
    r=subprocess.run([sys.executable,'-m','research_agent.knowledge.pdfium_audit','fingerprint',str(source),str(output)],
                     cwd=Path(__file__).resolve().parents[2],capture_output=True,timeout=300)
    if r.returncode:raise RuntimeError(r.stderr.decode('utf-8',errors='replace')[-3000:])
    return read(output)


def audit(batch):
    batch=Path(batch).resolve();results=[]
    for jobpath in read(batch/'batch.json')['jobs']:
        document=Path(jobpath).parent;job=read(jobpath);package=document/'candidate'
        context=read(package/'manifest.json')['page_context']
        work=document/'work/pdfium-audit';work.mkdir(parents=True,exist_ok=True)
        raw=asset_bytes(package,context['asset']);(work/'container.pdf').write_bytes(raw)
        before=worker(Path(job['source_path']).resolve(),work/'source.json')
        after=worker(work/'container.pdf',work/'candidate.json')
        if before['source_hash']!=job['source_hash'] or after['source_hash']!=sha(raw):
            raise ValueError('Renderer audit source changed')
        if len(before['pages'])!=len(context['pages']) or len(after['pages'])!=len(context['pages']):
            raise ValueError('Independent renderer page count changed')
        changed=[a['page'] for a,b in zip(before['pages'],after['pages']) if a!=b]
        result={'document_id':job['document_id'],'package_hash':package_hash(package),'source_hash':job['source_hash'],
                'container_hash':sha(raw),'pages':len(before['pages']),'changed_pages':changed,
                'pixel_exact':not changed,'dpi':180,'engine':before['pdfium_version'],
                'wrapper':before['pypdfium_version'],'source_and_candidate_isolated':True,'quality_accepted':False}
        write(document/'pdfium-audit.json',result);results.append(result)
        print(job['document_id'],'PDFium changed pages',changed,flush=True)
    result={'documents':results,'pages':sum(r['pages'] for r in results),
            'pixel_exact_pages':sum(r['pages']-len(r['changed_pages']) for r in results),
            'all_pixel_exact':all(r['pixel_exact'] for r in results),'quality_accepted':False}
    write(batch/'pdfium-audit.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['fingerprint','audit']);p.add_argument('source');p.add_argument('output',nargs='?')
    a=p.parse_args()
    if a.command=='fingerprint':fingerprint(a.source,a.output)
    else:
        r=audit(a.source);print({k:v for k,v in r.items() if k!='documents'})
