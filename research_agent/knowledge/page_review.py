"""Exercise the actual page reader on every page and build an offline review."""
import argparse
import html
from pathlib import Path

import fitz

from .store import read,write,sha,read_page_context
from .comparison import file_uri
from .workflow import package_hash


def build(batch):
    batch=Path(batch).resolve();output=batch/'page-review';output.mkdir(exist_ok=True)
    rows=[];checks=[]
    style='body{font:15px/1.6 system-ui;margin:24px;color:#173048}.layout{display:grid;grid-template-columns:48% 50%;gap:2%}iframe{position:sticky;top:0;height:90vh;width:100%}img{max-width:100%}article{border-bottom:1px solid #aaa;padding:12px}.notice{background:#fff2cf;padding:14px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ccd}a{color:#1266ab}'
    def shell(title,body):
        return '<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src file:; frame-src file:; style-src \'unsafe-inline\'"><title>'+html.escape(title)+'</title><style>'+style+'</style>'+body+'</html>'
    for jobpath in read(batch/'batch.json')['jobs']:
        doc=Path(jobpath).parent;job=read(jobpath);package=doc/'candidate'
        manifest=read(package/'manifest.json');context=manifest['page_context']
        expected=read(doc/'full-page-witness/source-pixels.json')['groups']
        elements=[];verified=[]
        for p in context['pages']:
            result=read_page_context(package,p['page'])
            pix=fitz.Pixmap(result['path'])
            gold=next(v for v in expected[f"page-{p['page']:04d}"] if v['dpi']==180)
            match=pix.width==gold['width'] and pix.height==gold['height'] and sha(pix.samples)==gold['sha256']
            if not match:raise ValueError(f"Actual page API changed pixels: {job['document_id']} page {p['page']}")
            verified.append(p['page'])
            uri=file_uri(result['path'])
            elements.append(f'<article id="page-{p["page"]}"><h2>第 {p["page"]} 页 · 包内完整页读取</h2><p><a href="{html.escape(file_uri(job["source_path"]))}#page={p["page"]}" target="source">左侧定位原件</a> · <a href="{html.escape(uri)}" target="_blank">查看原尺寸</a></p><img src="{html.escape(uri)}" loading="lazy"></article>')
        old=Path(read(doc/'full-context-revision.json')['source_document'])
        block_view=old.parent.parent/'review'/(job['document_id']+'.html')
        body='<a href="index.html">返回批次</a><h1>'+html.escape(job['title'])+'</h1><p class="notice">右侧图片由文档包自身生成，实际读取不依赖左侧原件。PNG 是检查缓存，不计入文档包。像素验证不能替代模型语义问答和人工验收。</p>'
        if block_view.exists():body+='<p><a href="'+html.escape(file_uri(block_view))+'">分块对照（前一版；本轮正文和图表区域未改变）</a></p>'
        body+='<div class="layout"><iframe name="source" src="'+html.escape(file_uri(job['source_path']))+'#page=1"></iframe><main>'+''.join(elements)+'</main></div>'
        name=job['document_id']+'.html';(output/name).write_text(shell(job['title'],body),encoding='utf-8')
        rows.append('<tr><td><a href="'+name+'">'+html.escape(job['title'])+'</a></td><td>'+str(len(verified))+'</td><td>全部匹配</td><td>待语义和人工验收</td></tr>')
        checks.append({'document_id':job['document_id'],'package_hash':package_hash(package),'pages':verified,'dpi':180,'all_api_pixels_match_source':True,'uses_original_for_reading':False})
        print(job['document_id'],'API pages',len(verified),flush=True)
    body='<h1>完整来源页回退：实际 API 对照</h1><p class="notice">逐页调用 read_page_context，并核对其 PNG 像素与原件基准相同。完整页是分块关系不确定时的回退证据；不代表结构化表格已核实，不代表文件已批准替换。</p><table><tr><th>报告</th><th>已核对页数</th><th>180 DPI API 像素</th><th>状态</th></tr>'+''.join(rows)+'</table>'
    (output/'index.html').write_text(shell('完整页读取对照',body),encoding='utf-8')
    result={'documents':checks,'pages_verified':sum(len(r['pages']) for r in checks),'actual_reader_test':True,'model_answer_accuracy_measured':False,'quality_accepted':False}
    write(batch/'page-reader-audit.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch');a=p.parse_args()
    r=build(a.batch);print({k:v for k,v in r.items() if k!='documents'})
