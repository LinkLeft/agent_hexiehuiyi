"""Offline source/candidate review views; generated files are debug artifacts."""
import argparse
import html
from pathlib import Path

from .store import read, write, sha, read_blocks, read_figure
from .workflow import package_hash


def file_uri(path):
    value = str(path)
    if value.startswith("\\\\?\\UNC\\"):
        value = "\\\\"+value[8:]
    elif value.startswith("\\\\?\\"):
        value = value[4:]
    return Path(value).absolute().as_uri()


def build(batch):
    batch = Path(batch).resolve()
    output = batch/"review"
    output.mkdir(exist_ok=True)
    rows = []; inventory = []
    style = 'body{font:15px/1.6 system-ui;margin:24px;color:#193247}a{color:#1266ab}table{border-collapse:collapse;width:100%}td,th{padding:10px;border-bottom:1px solid #ccd6df;text-align:left}.layout{display:grid;grid-template-columns:48% 50%;gap:2%}.source{position:sticky;top:0;height:90vh;width:100%;border:1px solid #ccd6df}.evidence img{max-width:100%}pre{white-space:pre-wrap;font:inherit}article{border:1px solid #ccd6df;margin:10px 0;padding:12px}.notice{background:#fff3d5;padding:12px}.meta{color:#526575;font-size:13px}'
    def page(title, body):
        return '<!doctype html><html lang="zh"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src file:; frame-src file:"><title>'+html.escape(title)+'</title><style>'+style+'</style>'+body+'</html>'
    for jobpath in read(batch/"batch.json")["jobs"]:
        job = read(jobpath)
        folder = Path(job["folder"])
        package = folder/"candidate"
        if not (package/"manifest.json").exists(): continue
        manifest = read(package/"manifest.json")
        blocks = read_blocks(package)
        digest = package_hash(package)
        task = read(folder/'review-task.json')
        if task['package_hash'] != digest or task['source_hash'] != job['source_hash']:
            raise ValueError('Review task is not bound to current document package')
        if sha(Path(job['source_path']).read_bytes()) != job['source_hash']:
            raise ValueError('Source PDF changed before review export')
        source = Path(job["source_path"]).as_uri()
        audit = read(folder/"mechanical-audit.json") if (folder/"mechanical-audit.json").exists() else {}
        elements = []
        for p in manifest["pages"]:
            elements.append(f'<h2 id="page-{p["page"]}">第 {p["page"]} 页 <a href="{html.escape(source)}#page={p["page"]}" target="source">在左侧显示原件</a></h2>')
            for b in blocks:
                if b["block_id"] not in p["block_ids"]: continue
                graphic = ''
                if "asset" in b:
                    result = read_figure(package, b["block_id"], exact_region=True)
                    uri = file_uri(result["path"])
                    graphic = f'<a href="{html.escape(uri)}" target="_blank"><img src="{html.escape(uri)}" loading="lazy"></a>'
                if b.get("ocr_candidate_text"):
                    graphic += '<details><summary>未核对的 OCR 提示，不能当作精确数据</summary><pre>'+html.escape(b["ocr_candidate_text"])+"</pre></details>"
                if b.get("interpretation_notice"):
                    graphic += '<p class="notice">表格文本尚未核实行列关系；数值须结合完整表格、表头及单位读取。</p>'
                owners = [key for key in b.get("visual_evidence_ids", []) if key != b["block_id"]]
                if owners:
                    graphic += '<p>关联图表：'+ ' / '.join('<a href="#'+html.escape(key, quote=True)+'">'+html.escape(key)+'</a>' for key in owners)+'</p>'
                elements.append('<article id="'+html.escape(b["block_id"])+'"><b>'+html.escape(b["block_id"]+' / '+b["kind"])+'</b><div class="meta">来源区域 '+html.escape(str(b.get("regions", b.get("bbox"))))+'</div>'+graphic+'<pre>'+html.escape(b.get("text", ""))+'</pre></article>')
        title = job["title"]
        page_links = ' / '.join(f'<a href="#page-{p["page"]}">{p["page"]}</a>' for p in manifest['pages'])
        body = '<a href="index.html">返回批次</a><h1>'+html.escape(title)+'</h1><p class="notice">待验收候选。左侧为原 PDF，右侧为全部内容块及原始区域检查图。这里为诊断展示，正常读取接口还会补齐明确的父组。像素相同不能证明分组完整或 AI 问答正确。</p><p>跳到来源页：'+page_links+'</p><p><a href="'+job['document_id']+'-review-template.json">下载待填写的验收模板</a></p><div class="layout"><iframe name="source" class="source" src="'+html.escape(source)+'#page=1"></iframe><main class="evidence">'+''.join(elements)+'</main></div>'
        name = job["document_id"]+'.html'
        (output/name).write_text(page(title, body), encoding="utf-8")
        from .store import size
        packed = size(package)
        saving = 1-packed/job["original_bytes"]
        pixel = str(len(audit.get("pixel_verified_figures", [])))+'/'+str(len(manifest["figure_ids"]))
        rows.append(f'<tr><td><a href="{name}">{html.escape(title)}</a></td><td>{job["original_bytes"]:,}</td><td>{packed:,}</td><td>{saving:.2%}</td><td>{pixel}</td><td>待语义和问答验收</td></tr>')
        template = {'task_id':task['task_id'],'source_hash':task['source_hash'],'package_hash':digest,
                    'reviewer':'','checks':{key:None for key in task['required_checks']},'reviewed_figures':[],
                    'issues':[], 'ai_reading':{'evidence_bundle':'','evidence_sha256':''},
                    'notice':'Blank template, not an approval. Fill only after actual review; paired reading evidence is required.'}
        template_path = output/(job['document_id']+'-review-template.json')
        if template_path.exists() and read(template_path) != template:
            raise ValueError('Do not overwrite edited review work; choose a separate review output')
        write(template_path,template)
        inventory.append({'document_id':job['document_id'],'title':title,'source_hash':job['source_hash'],
                          'package_hash':digest,'task_id':task['task_id'],'pages':[p['page'] for p in manifest['pages']],
                          'blocks':len(blocks),'visual_region_ids':manifest['figure_ids'],
                          'review_page':name,'template':template_path.name,'accepted':False})
        print(job['document_id'],'review pages',len(manifest['pages']),'visual regions',len(manifest['figure_ids']),flush=True)
    body = '<h1>Docling 分块与 AI 文档包对照</h1><p class="notice">原件保留，实际回收 0 字节。体积为候选包的真实文件大小，检查视图、模型权重和备份另计。图表数量包括表格、标识、未分类区域，并非全部都是金融图表。</p><table><thead><tr><th>报告／打开对照</th><th>原件 B</th><th>AI 包 B</th><th>候选节省率</th><th>区域像素已核对</th><th>验收</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
    (output/"index.html").write_text(page('Docling 批次对照', body), encoding="utf-8")
    write(output/'review-inventory.json',{'documents':inventory,'status':'awaiting_independent_review',
          'source_and_package_hashes_checked':True,'documents_accepted':0,
          'pages':sum(len(d['pages']) for d in inventory),'blocks':sum(d['blocks'] for d in inventory),
          'visual_regions':sum(len(d['visual_region_ids']) for d in inventory),
          'warning':'Inventory/export completeness is not semantic completeness or human acceptance.'})
    return str(output/"index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch")
    print(build(parser.parse_args().batch))
