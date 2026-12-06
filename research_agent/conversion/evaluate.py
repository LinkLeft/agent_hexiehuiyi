import html
import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from .extract import coverage, normalize
from .render import numbers, sanitize_svg
from .storage import digest, read, write, byte_size, tree_digest

CSS = '''*{box-sizing:border-box}body{margin:0;background:#eef2f5;color:#243440;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}main{max-width:980px;margin:32px auto;padding:0 20px}header{padding:24px;background:#143a4c;color:white;border-radius:12px}header h1{font-size:24px;margin:0 0 8px}.page{background:white;margin:24px 0;padding:32px;border-radius:8px;overflow-wrap:anywhere}.page-label{font-size:12px;color:#56717e;border-bottom:1px solid #dce4ea;padding-bottom:8px;margin-bottom:20px}.block{margin:16px 0;min-width:0}.block h2{font-size:21px;line-height:1.4}p{margin:8px 0}.footnote,.footer,.header,.note{font-size:12px;color:#536573}figure{margin:12px 0}img{max-width:100%;height:auto;display:block;margin:auto}figcaption{font-size:11px;color:#647986;text-align:center}table{border-collapse:collapse;width:100%}td,th{border:1px solid #d8e0e6;padding:6px;white-space:normal;text-align:left}.table-scroll{overflow-x:auto}details{margin:8px 0}a{color:#176d91}pre{white-space:pre-wrap;font:12px/1.5 monospace}.notice{padding:12px;background:#fff7dc;font-size:13px}footer{font-size:12px;color:#596e7b;margin:24px 0}@media(max-width:600px){main{padding:0 8px;margin:12px auto}.page{padding:16px}header{padding:18px}body{font-size:15px}}'''
CSS += '.flow{margin:16px 0}.flow .block,.flow p{display:inline;margin:0}'


class Fragment(HTMLParser):
    allowed = {"p","h1","h2","h3","h4","br","ul","ol","li","figure","figcaption","img","table","thead","tbody","tr","th","td","div","span","details","summary","pre","strong","em","a"}
    def __init__(self):
        super().__init__(convert_charrefs=True); self.text=[]; self.errors=[]; self.assets=[]
    def handle_starttag(self, tag, attrs):
        if tag not in self.allowed: self.errors.append("不允许的 HTML 标签: "+tag)
        for name,value in attrs:
            if name not in {"class","id","src","alt","title","rowspan","colspan","href","aria-label","width"}:
                self.errors.append("不允许的 HTML 属性: "+name)
            if name in {"src","href"} and not (value or "").startswith(("assets/","#")):
                self.errors.append("不允许的外部引用")
            if name=="src": self.assets.append(value)
    def handle_data(self, data): self.text.append(data)


def assemble(docdir):
    docdir=Path(docdir); package=docdir/"package"; package.mkdir(exist_ok=True)
    meta=read(docdir/"document.json")
    pages=[read(p) for p in sorted((docdir/"pages").glob("*.json"))]
    blocks_data=[]; source_map=[]; sections=[]; used_assets=set()
    previous=None
    for page in pages:
        blocks={b["block_id"]:b for b in page["blocks"]}
        fragments=[]; overlay_fragments=[]; flow_previous=None
        for block_id in page["reading_order"]:
            block=blocks[block_id]; result=read(docdir/"results"/(block_id+".json"))
            parsed=Fragment(); parsed.feed(result["html"])
            if parsed.errors: raise ValueError("；".join(parsed.errors))
            used_assets.update(parsed.assets)
            fragment=f'<article class="block" id="{block_id}" data-block="{block_id}">{result["html"]}</article>'
            flowable = result["route"]=="native_text" and block["role"]=="paragraph" and not block.get("source_overlay")
            continuation = flowable and flow_previous and abs(block["bbox"][0]-flow_previous["bbox"][0])<3 and \
                0 <= block["bbox"][1]-flow_previous["bbox"][3] <= block.get("font_size",10)*.85 and \
                abs(block.get("font_size",10)-flow_previous.get("font_size",10))<1
            if block.get("source_overlay"):
                overlay_fragments.append(fragment)
            elif continuation:
                fragments[-1]=fragments[-1][:-6]+' '+fragment+'</div>'
            else:
                fragments.append('<div class="flow">'+fragment+'</div>' if flowable else fragment)
            flow_previous=block if flowable else None
            data={k:v for k,v in block.items() if k in {"block_id","page","bbox","kind","role","order","related_ids","text","chart","table","transcription","version"}}
            if meta.get("text_layer_policy")=="raster_only":
                data.pop("text",None);data["text_status"]="untrusted_source_mapping"
            if previous and previous["page"]==page["page"]-1 and previous["role"]==block["role"]=="paragraph":
                data["continuation_candidate"]=previous["block_id"]
            blocks_data.append(data)
            source_map.append({"block_id":block_id,"page":page["page"],"bbox":block["bbox"],
                  "coordinate_space":page["coordinate_space"],"original_rotation":page["original_rotation"],
                  "route":result["route"],"editable":result["editable"],"related_ids":block["related_ids"]})
            previous=block
        if overlay_fragments:
            fragments.append('<details class="source-notes"><summary>来源边栏与水印文字</summary>'+''.join(overlay_fragments)+'</details>')
        sections.append(f'<section class="page" id="page-{page["page"]}"><div class="page-label">来源第 {page["page"]} 页 · 内容顺序重排</div>{"".join(fragments)}</section>')
    # Discard only orphaned generated assets within this task's package directory.
    for path in (package/"assets").glob("*"):
        if "assets/"+path.name not in used_assets: path.unlink()
    for name, value in (("document.json", {"schema":"pdf-html/1","source_hash":meta["source_hash"],"title":meta["title"],"text_layer_policy":meta.get("text_layer_policy","native_candidate"),"blocks":blocks_data}),
                        ("source-map.json", {"source_hash":meta["source_hash"],"blocks":source_map})):
        (package/name).write_text(json.dumps(value,ensure_ascii=False,separators=(",",":")),encoding="utf-8")
    (package/"style.css").write_text(CSS,encoding="utf-8")
    contents=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' data:; style-src 'self'; base-uri 'none'; form-action 'none'"><title>{html.escape(meta['title'])}</title><link rel="stylesheet" href="style.css"></head><body><main><header><h1>{html.escape(meta['title'])}</h1><div>本地阅读候选 · {len(pages)} 页 · {html.escape(meta.get('source','本地文件'))}</div></header><p class="notice">转换候选须结合验收记录使用。文字和结构化数据可编辑；保留图形不代表已恢复其数据。编辑后的副本需要重新验收。</p>{''.join(sections)}<footer>来源标识：{meta['source_hash']} · 数字与观点来自原材料，本转换不核实投资结论。</footer></main></body></html>'''
    (package/"index.html").write_text(contents,encoding="utf-8")
    return tree_digest(package)


def deterministic_checks(docdir):
    docdir=Path(docdir); meta=read(docdir/"document.json"); issues=[]; routes=Counter(); block_count=0
    pages=[read(p) for p in sorted((docdir/"pages").glob("*.json"))]
    if len(pages)!=meta["page_count"]: issues.append({"code":"missing_pages","severity":"hard"})
    for page in pages:
        issues += [{**i,"page":page["page"],"severity":"hard"} for i in coverage(page)]
        for block in page["blocks"]:
            block_count+=1
            path=docdir/"results"/(block["block_id"]+".json")
            if not path.exists():
                issues.append({"code":"missing_result","block_id":block["block_id"],"severity":"hard"});continue
            result=read(path);routes[result["route"]]+=1
            parser=Fragment();parser.feed(result["html"]);output="".join(parser.text)
            for err in parser.errors:issues.append({"code":"unsafe_html","message":err,"block_id":block["block_id"],"severity":"hard"})
            if result["route"]=="native_text" and normalize(block["text"])!=normalize(output):
                issues.append({"code":"text_changed","block_id":block["block_id"],"severity":"hard"})
            if result["route"] in {"semantic_rebuild","semantic_table"}:
                missing=numbers(block["text"])-numbers(output)
                if missing:issues.append({"code":"numeric_omission","block_id":block["block_id"],"missing":dict(missing),"severity":"hard"})
                missing_chars=Counter(normalize(block["text"]))-Counter(normalize(output))
                if missing_chars:issues.append({"code":"semantic_text_omission","block_id":block["block_id"],"severity":"hard"})
            for asset in parser.assets:
                path=(docdir/"package"/asset).resolve()
                if not path.is_relative_to((docdir/"package/assets").resolve()) or not path.is_file():
                    issues.append({"code":"missing_asset","block_id":block["block_id"],"severity":"hard"})
                elif path.suffix==".svg":
                    try:sanitize_svg(path.read_text(encoding="utf-8"))
                    except ValueError:issues.append({"code":"unsafe_svg","block_id":block["block_id"],"severity":"hard"})
    intact=digest(Path(meta["source_path"]).read_bytes())==meta["source_hash"]
    if not intact: issues.append({"code":"source_changed","severity":"hard"})
    pre=read(docdir/"preflight.json")
    warnings=[p["page"] for p in pre["pages"] if p["warnings"]]
    return {"page_count":len(pages),"block_count":block_count,"routes":dict(routes),"issues":issues,
            "source_intact":intact,"source_render_warning_pages":warnings,
            "deterministic_pass":not any(i["severity"]=="hard" for i in issues)}


def launch_browser(playwright):
    """Use installed Microsoft Edge when present, otherwise Playwright's Chromium
    (run `python -m playwright install chromium` once on machines without Edge)."""
    try:
        return playwright.chromium.launch(channel="msedge", headless=True)
    except Exception:
        return playwright.chromium.launch(headless=True)


def browser_checks(docdir):
    from playwright.sync_api import sync_playwright
    docdir=Path(docdir); screenshots=docdir/"previews/browser"; screenshots.mkdir(parents=True,exist_ok=True)
    errors=[]; pages=[]
    with sync_playwright() as playwright:
        browser=launch_browser(playwright)
        try:
            tab=browser.new_page(viewport={"width":1100,"height":900},device_scale_factor=1)
            tab.on("pageerror",lambda error:errors.append(str(error)))
            tab.on("requestfailed",lambda request:errors.append("resource_failed:"+request.url.split('/')[-1]))
            tab.goto((docdir/"package/index.html").as_uri(),wait_until="load")
            tab.evaluate("document.fonts.ready")
            if tab.locator('main').evaluate("e=>getComputedStyle(e).maxWidth")!='980px':
                errors.append("stylesheet_not_applied")
            image_errors=tab.locator("img").evaluate_all("els=>els.filter(e=>!e.complete || !e.naturalWidth).map(e=>e.getAttribute('src'))")
            errors += ["broken_image:"+str(v) for v in image_errors]
            for i in range(tab.locator("section.page").count()):
                locator=tab.locator("section.page").nth(i)
                info=locator.evaluate("e=>({id:e.id,width:e.getBoundingClientRect().width,height:e.getBoundingClientRect().height,overflow:e.scrollWidth>e.clientWidth+2})")
                path=screenshots/f"{i+1:04d}.png"
                if info["height"] <= 24000:
                    locator.screenshot(path=str(path),timeout=60000)
                    info["screenshot"]=path.relative_to(docdir).as_posix()
                else:
                    info["screenshot"]=None;errors.append("screenshot_too_tall:"+info["id"])
                if info["overflow"]:errors.append("horizontal_overflow:"+info["id"])
                pages.append(info)
            tab.set_viewport_size({"width":480,"height":900})
            mobile_overflow=tab.evaluate("document.documentElement.scrollWidth>window.innerWidth+2")
            if mobile_overflow:errors.append("mobile_horizontal_overflow")
        finally:browser.close()
    return {"renderer":"Edge/Playwright","pages":pages,"errors":errors,"passed":not errors}


def metrics(docdir, approved=False):
    docdir=Path(docdir); source=read(docdir/"preflight.json")["source_bytes"]
    replacement=byte_size(docdir/"package")
    components=Counter()
    for asset in (docdir/"package").rglob("*"):
        if asset.is_file():components[asset.suffix.lower() or "other"]+=asset.stat().st_size
    work=byte_size(docdir)
    return {"original_bytes":source,"replacement_bytes":replacement,
            "candidate_saving_bytes":source-replacement,"candidate_saving_ratio":1-replacement/source,
            "replacement_components":dict(components),"extra_work_bytes":work-replacement,
            "work_bytes_including_package":work,"original_retained_bytes":source,
            "actual_cloud_reclaimed_bytes":0,"human_approved":approved,
            "eligible_for_replacement":approved and replacement<source}


def review_page(docdir):
    docdir=Path(docdir); meta=read(docdir/"document.json"); evaluation=read(docdir/"evaluation.json")
    rows=[]
    for page in sorted((docdir/"pages").glob("*.json")):
        data=read(page); n=data["page"]
        rendered=f"previews/browser/{n:04d}.png"
        rows.append(f'<section><h2>第 {n} 页</h2><div class="pair"><a href="{data["preview"]}"><img src="{data["preview"]}" alt="原页 {n}"></a><a href="{rendered}"><img src="{rendered}" alt="阅读版 {n}"></a></div><a href="package/index.html#page-{n}">打开可编辑阅读页</a></section>')
    markup=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>对照验收</title><style>body{{font:15px/1.6 system-ui;margin:24px;color:#243440}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:20px;align-items:start}}img{{max-width:100%}}section{{border-top:1px solid #ddd;padding:20px 0}}pre{{white-space:pre-wrap}}a{{color:#176d91}}</style><h1>{html.escape(meta['title'])}</h1><p>左：原页；右：浏览器实际渲染。状态：待人工验收。</p><p><a href="{Path(meta['source_path']).as_uri()}">打开原 PDF</a> · <a href="package/index.html">阅读 HTML</a> · <a href="package/document.json">结构化数据</a></p><details><summary>自动检查记录</summary><pre>{html.escape(json.dumps(evaluation,ensure_ascii=False,indent=2))}</pre></details>{''.join(rows)}</html>'''
    (docdir/"review.html").write_text(markup,encoding="utf-8")
