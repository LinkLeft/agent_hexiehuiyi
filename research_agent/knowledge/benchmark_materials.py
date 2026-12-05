"""Prepare answer-free, source/candidate reading materials with hash receipts."""
import argparse
import subprocess
import sys
from pathlib import Path

import fitz

from .store import read,write,sha,read_blocks,read_page_context,authorize
from .workflow import package_hash


def render_source(source,pages,output):
    source,output=Path(source),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    records=[]
    with fitz.open(source) as pdf:
        for n in pages:
            page=pdf[n-1];page.set_rotation(0)
            pix=page.get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False)
            image=output/f'page-{n}.png';pix.save(image)
            text=output/f'page-{n}.txt';text.write_text(page.get_text(),encoding='utf-8')
            records.append({'page':n,'image':str(image.resolve()),'text':str(text.resolve()),
                            'image_sha256':sha(image.read_bytes()),'text_sha256':sha(text.read_bytes()),
                            'pixel_sha256':sha(pix.samples),'width':pix.width,'height':pix.height,'dpi':180})
    result={'source_sha256':sha(source.read_bytes()),'pages':records,'renderer':fitz.VersionBind,
            'renderer_warnings':fitz.TOOLS.mupdf_warnings()}
    write(output/'render-receipt.json',result)
    return result


def prepare(suite,batch,destination,split='dev', *, diagnostic=False):
    data=read(suite)
    if data.get('questions_hash')!=sha(data['questions']):raise ValueError('Question identity mismatch')
    if split not in {'dev','test','all'} or (split=='all' and not diagnostic):
        raise ValueError('All-question runs require explicit diagnostic mode')
    if not diagnostic and not data.get('frozen') and split!='dev':raise ValueError('Test materials require a frozen independently reviewed suite')
    if split=='test' and not diagnostic:
        from .reading_acceptance import validate_formal_suite
        validate_formal_suite(data)
    destination=Path(destination).resolve()
    if destination.exists():raise ValueError('Use a new material directory')
    selected=[q for q in data['questions'] if split=='all' or q['split']==split]
    if not selected:raise ValueError('No questions for selected split')
    docs={}
    for jp in read(Path(batch)/'batch.json')['jobs']:
        job=read(jp);package=Path(jp).parent/'candidate'
        docs[job['document_id']]={'job':job,'package':package,'manifest':read(package/'manifest.json'),'hash':package_hash(package)}
    requests={};denials=set()
    for q in selected:
        principal=q.get('query_context',{}).get('principal','local-owner')
        for ref in q['source_refs']:
            doc=docs[ref['document_id']]
            if ref['source_hash']!=doc['job']['source_hash']:raise ValueError('Source identity mismatch')
            try:authorize(doc['manifest'],principal)
            except PermissionError:
                denials.add(q['id']);break
        if q['id'] in denials:continue
        for ref in q['source_refs']:requests.setdefault(ref['document_id'],set()).add(ref['page'])
    destination.mkdir(parents=True)
    materials={};receipts=[]
    for did,pages in requests.items():
        doc=docs[did];source=Path(doc['job']['source_path'])
        if sha(source.read_bytes())!=doc['job']['source_hash']:raise ValueError('Original changed')
        target=destination/'source'/did
        task=destination/'work'/f'{did}-pages.json';write(task,sorted(pages))
        run=subprocess.run([sys.executable,'-m','research_agent.knowledge.benchmark_materials','render',
                            str(source.resolve()),str(task),str(target)],
                           cwd=Path(__file__).resolve().parents[2],capture_output=True,timeout=300)
        (task.parent/f'{did}-render.log').write_bytes(run.stdout+b'\n'+run.stderr)
        if run.returncode:raise RuntimeError('Isolated original render failed')
        source_receipt=read(target/'render-receipt.json')
        if source_receipt['source_sha256']!=doc['job']['source_hash']:raise ValueError('Rendered source changed')
        all_blocks=read_blocks(doc['package'])
        for src in source_receipt['pages']:
            n=src['page'];result=read_page_context(doc['package'],n)
            candidate_image=Path(result['path']);pix=fitz.Pixmap(str(candidate_image))
            exact=sha(pix.samples)==src['pixel_sha256'] and pix.width==src['width'] and pix.height==src['height']
            if not exact:raise ValueError('Matched reading material changed full-page pixels')
            out=destination/'candidate'/did;out.mkdir(parents=True,exist_ok=True)
            image=out/f'page-{n}.png';image.write_bytes(candidate_image.read_bytes())
            blocks=out/f'page-{n}-blocks.json'
            # Keep genuine blocks and their interpretation warnings; never put
            # expected answers or author-written summaries into reader evidence.
            write(blocks,{'source_hash':doc['job']['source_hash'],'page':n,
                          'blocks':[b for b in all_blocks if b['page']==n],
                          'notice':'Unverified table text and OCR require visual inspection; a matching page image is provided.'})
            materials[did,n]={'source':{'page_image':src['image'],'native_text':src['text']},
                              'candidate':{'page_image':str(image),'structured_blocks':str(blocks)}}
            receipts.append({'document_id':did,'page':n,'source_hash':doc['job']['source_hash'],
                             'package_hash':doc['hash'],'source_png_sha256':src['image_sha256'],
                             'candidate_png_sha256':sha(image.read_bytes()),'candidate_blocks_sha256':sha(blocks.read_bytes()),
                             'actual_page_api_used':True,'pixels_match':True,'dpi':180})
        print(did,'prepared pages',len(pages),flush=True)
    for side in ('source','candidate'):
        tasks=[]
        for q in selected:
            task={'id':q['id'],'question':q['question'],'query_context':q.get('query_context',{}),
                  'answer':None,'citations':[],'limitations':[],'read_evidence':[]}
            if q['id'] in denials:task['access_status']='denied'
            else:
                task['access_status']='authorized'
                for ref in q['source_refs']:
                    files=materials[ref['document_id'],ref['page']][side]
                    task['read_evidence'].append({'document_id':ref['document_id'],'page':ref['page'],
                                                  **files,'file_hashes':{key:sha(Path(path).read_bytes()) for key,path in files.items()}})
            tasks.append(task)
        write(destination/side/'reader-task.json',{'schema':'independent-reader-task/1','side':side,'split':split,
              'evaluation_mode':'diagnostic' if diagnostic else 'standard','production_acceptance':False,
              'suite_questions_hash':data['questions_hash'],'questions':tasks,'status':'unrun','reader':'',
              'document_bindings':{did:{'source_hash':doc['job']['source_hash'],'package_hash':doc['hash']} for did,doc in docs.items()},
              'instructions':'Use only listed evidence. Do not open suite gold answers, source-review pages, other question files, or authoring scripts. State missing evidence, conflicting source labels and uncertainty. Preserve entities, periods, units and signs. Cite document/page and any used block IDs. This task contains no gold answer; do not claim formal acceptance.'})
    result={'questions_prepared':len(selected),'split':split,'source_candidate_page_pairs':len(receipts),
            'evaluation_mode':'diagnostic' if diagnostic else 'standard','production_acceptance':False,
            'pages':receipts,'denied_questions':sorted(denials),'gold_answers_in_reader_tasks':False,
            'candidate_answers_run':False,'formal_accuracy_measured':False,'suite_frozen':bool(data.get('frozen')),
            'status':'prepared_for_reading_not_evaluated'}
    write(destination/'preparation-report.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('render');r.add_argument('source');r.add_argument('pages');r.add_argument('output')
    r=sub.add_parser('prepare');r.add_argument('suite');r.add_argument('batch');r.add_argument('output');r.add_argument('--split',choices=['dev','test','all'],default='dev');r.add_argument('--diagnostic',action='store_true')
    a=p.parse_args()
    if a.command=='render':render_source(a.source,read(a.pages),a.output)
    else:
        result=prepare(a.suite,a.batch,a.output,a.split,diagnostic=a.diagnostic);print({k:v for k,v in result.items() if k!='pages'})
