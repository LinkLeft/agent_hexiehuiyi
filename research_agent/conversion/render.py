import html
import io
import math
import re
import threading
import xml.etree.ElementTree as ET
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

import fitz
from PIL import Image, ImageChops, ImageStat, ImageFilter
from langgraph.graph import StateGraph, START, END
from .extract import PDF_LOCK, normalize
from .schema import BlockState, ChartData, TableData
from .storage import digest, read, write

BLOCK_LIMIT = threading.BoundedSemaphore(4)
ESC = lambda s: html.escape(str(s), quote=True)
NUMBER = re.compile(r"[+−-]?(?:\d[\d,]*\.?\d*|\.\d+)\s*%?")
SVG_TAGS = {"svg", "g", "defs", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon", "text", "tspan", "title", "desc", "clipPath", "mask", "use", "symbol", "linearGradient", "radialGradient", "stop"}


def numbers(s):
    return Counter(re.sub(r"\s+", "", x) for x in NUMBER.findall(s))


def numeric_value(raw):
    value=raw.strip().replace("\u2212","-").removesuffix("%").strip()
    if "," in value and not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?",value):
        raise ValueError("数值千分位格式无效")
    value=value.replace(",","")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)",value):
        raise ValueError("数值格式无效")
    return Decimal(value)


def sanitize_svg(svg):
    root = ET.fromstring(svg)
    for element in root.iter():
        if element.tag.split("}")[-1] not in SVG_TAGS:
            raise ValueError("SVG 含不允许的标签")
        for key, value in element.attrib.items():
            key = key.split("}")[-1].lower()
            if key.startswith("on") or "javascript:" in value.lower() or "@import" in value.lower():
                raise ValueError("SVG 含可执行内容")
            if key in {"href", "src"} and not value.startswith("#"):
                raise ValueError("SVG 不允许外部资源")
            if re.search(r"url\(\s*[^#]", value, re.I):
                raise ValueError("SVG 不允许外部 URL")
    return svg


def validate_chart(data, block):
    chart = ChartData.model_validate(data)
    if not chart.labels or not chart.series or len(chart.labels) > 200:
        raise ValueError("图表数据为空或超过首版支持范围")
    if chart.kind in {"bar", "line"} and len(chart.series) != 1:
        raise ValueError("单序列图必须恰好有一个序列")
    if chart.kind == "grouped_bar" and not 2 <= len(chart.series) <= 6:
        raise ValueError("分组柱状图支持 2–6 个序列")
    lo, hi = numeric_value(chart.axis_min), numeric_value(chart.axis_max)
    if not lo.is_finite() or not hi.is_finite() or lo >= hi:
        raise ValueError("坐标轴范围无效")
    literals = set(chart.source_literals)
    for series in chart.series:
        if len(series.values) != len(chart.labels):
            raise ValueError("标签与数值数量不匹配")
        for value in series.values:
            if value is None:
                continue
            number = numeric_value(value)
            if value.strip().endswith("%") and chart.unit not in {"%","percent","percentage","百分比"}:
                raise ValueError("百分号与图表单位不一致")
            if not number.is_finite() or number < lo or number > hi or value not in literals:
                raise ValueError("图表数值无来源或不在轴范围内")
            if chart.value_origin == "native_labels" and value not in numbers(block["text"]):
                raise ValueError("原生文字中找不到图表数值")
    if chart.value_origin == "visible_labels" and not block.get("vision_result"):
        raise ValueError("视觉数值必须绑定识别任务")
    return chart


def chart_svg(chart):
    width, height = 900, 430
    left, right, top, bottom = 85, 865, 65, 340
    lo, hi = float(numeric_value(chart.axis_min)), float(numeric_value(chart.axis_max))
    y = lambda value: bottom - (value-lo)/(hi-lo)*(bottom-top)
    base = min(hi, max(lo, 0))
    colors = ["#2563a6", "#dc7947", "#27866b", "#8558a6", "#a08634", "#50616f"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
             f'<title>{ESC(chart.title)}</title><rect width="900" height="430" fill="white"/>',
             f'<text x="85" y="28" font-size="17">{ESC(chart.title)}</text>',
             f'<text x="85" y="49" font-size="12">{ESC(chart.unit)}</text>']
    for i in range(6):
        value = lo + (hi-lo)*i/5
        py = y(value)
        parts.append(f'<line x1="85" y1="{py}" x2="865" y2="{py}" stroke="#dfe6ee"/><text x="78" y="{py+4}" text-anchor="end" font-size="11">{value:.6g}</text>')
    step = (right-left)/len(chart.labels)
    for s, series in enumerate(chart.series):
        points = []
        for i, raw in enumerate(series.values):
            x = left+step*(i+.5)
            if raw is None:
                if points:
                    parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[s]}" stroke-width="2"/>')
                points = []
                continue
            value = float(numeric_value(raw)); py = y(value)
            title = f'<title>{ESC(series.name)} / {ESC(chart.labels[i])}: {ESC(raw)} {ESC(chart.unit)}</title>'
            if chart.kind == "line":
                points.append(f"{x},{py}")
                parts.append(f'<circle cx="{x}" cy="{py}" r="3" fill="{colors[s]}">{title}</circle>')
            else:
                bw = step*.75/len(chart.series)
                x = left+step*i+step*.125+bw*s
                parts.append(f'<rect x="{x}" y="{min(py,y(base))}" width="{bw*.9}" height="{abs(py-y(base))}" fill="{colors[s]}">{title}</rect>')
            if len(chart.labels) <= 20:
                parts.append(f'<text x="{x}" y="{py-5}" font-size="10">{ESC(raw)}</text>')
        if points:
            parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[s]}" stroke-width="2"/>')
        parts.append(f'<text x="{85+s*140}" y="412" fill="{colors[s]}" font-size="12">{ESC(series.name)}</text>')
    for i, label in enumerate(chart.labels):
        if len(chart.labels) <= 20 or i % math.ceil(len(chart.labels)/20) == 0:
            parts.append(f'<text x="{left+step*(i+.5)}" y="365" text-anchor="middle" font-size="10">{ESC(label)}</text>')
    parts.append('</svg>')
    return sanitize_svg("".join(parts))


def table_html(data, source_text):
    table = TableData.model_validate(data)
    if not table.rows or not table.rows[0] or not 0 <= table.header_rows <= len(table.rows):
        raise ValueError("表格结构为空")
    width = len(table.rows[0])
    if any(len(row) != width for row in table.rows):
        raise ValueError("表格必须保留完整行列网格")
    occupied, spans = set(), {}
    for spec in table.spans:
        if set(spec) != {"row", "column", "rowspan", "colspan"}:
            raise ValueError("合并单元格字段无效")
        r, c, rs, cs = (spec[k] for k in ("row", "column", "rowspan", "colspan"))
        if any(type(v) is not int for v in (r, c, rs, cs)) or min(r,c) < 0 or min(rs,cs) < 1 or r+rs > len(table.rows) or c+cs > width:
            raise ValueError("合并单元格越界")
        cells = {(i,j) for i in range(r,r+rs) for j in range(c,c+cs)}
        if occupied & cells: raise ValueError("合并单元格冲突")
        for i,j in cells-{(r,c)}:
            if table.rows[i][j]: raise ValueError("被合并的单元格含未展示内容")
        occupied |= cells
        spans[(r,c)] = (rs,cs)
    covered = occupied-set(spans)
    text = " ".join(cell for row in table.rows for cell in row)+" "+" ".join(table.footnotes)
    if source_text.strip() and numbers(text) != numbers(source_text):
        raise ValueError("表格数字与源区域不一致")
    rows = []
    for r, row in enumerate(table.rows):
        cells = []
        for c, value in enumerate(row):
            if (r,c) in covered: continue
            tag = "th" if r < table.header_rows else "td"
            rs,cs = spans.get((r,c),(1,1))
            cells.append(f'<{tag} rowspan="{rs}" colspan="{cs}">{ESC(value)}</{tag}>')
        rows.append('<tr>'+''.join(cells)+'</tr>')
    return '<div class="table-scroll"><table>'+''.join(rows)+'</table></div>'+''.join(f'<p class="note">{ESC(n)}</p>' for n in table.footnotes)


def image_asset(source, block, docdir, allow_vector=True):
    docdir = Path(docdir)
    assets = docdir / "package/assets"
    assets.mkdir(parents=True, exist_ok=True)
    with PDF_LOCK, fitz.open(source) as pdf:
        page = pdf[block["page"]-1]
        page.set_rotation(0)
        clip = fitz.Rect(block["bbox"]) & page.rect
        pix = page.get_pixmap(matrix=fitz.Matrix(2.5,2.5), clip=clip, alpha=False)
        original = pix.tobytes("png")
        im = Image.open(io.BytesIO(original)).convert("RGB")
        lossless = io.BytesIO(); im.save(lossless, "WEBP", lossless=True, method=4)
        candidates = [(len(original), "png", original), (len(lossless.getvalue()), "webp", lossless.getvalue())]
        metrics = [{"format":"png", "bytes":len(original), "pixel_exact":True},
                   {"format":"webp_lossless", "bytes":len(lossless.getvalue()), "pixel_exact":True}]
        if ImageChops.difference(im, Image.open(io.BytesIO(lossless.getvalue())).convert("RGB")).getbbox():
            candidates = candidates[:1]
            metrics[1]["pixel_exact"] = False
        # Lossy/downscaled candidates are review-only until explicitly assessed.
        review_dir = docdir / "candidates" / block["block_id"]
        review_dir.mkdir(parents=True, exist_ok=True)
        for label, candidate in (("same_size", im), ("scaled_85", im.resize((max(1,int(im.width*.85)),max(1,int(im.height*.85))), Image.Resampling.LANCZOS))):
            out = io.BytesIO(); candidate.save(out, "WEBP", quality=90, method=4)
            (review_dir/f"{label}.webp").write_bytes(out.getvalue())
            restored = Image.open(io.BytesIO(out.getvalue())).convert("RGB").resize(im.size, Image.Resampling.LANCZOS)
            mae = sum(ImageStat.Stat(ImageChops.difference(im, restored)).mean)/3
            metrics.append({"format":label,"bytes":len(out.getvalue()),"mae":mae,"selected":False,"requires_visual_review":True})
            if block.get("image_variant")==label and block.get("vision_result") and mae<=6:
                candidates.append((len(out.getvalue()),"webp",out.getvalue()))
                metrics[-1]["visually_approved_by"]=block["vision_result"]
        # Retain an unmasked, unrotated original raster stream when this block is
        # exactly that image and contains no native text drawn over it.
        if not block.get("text","").strip() and not page.get_text("text",clip=clip).strip():
            for info in page.get_image_info(xrefs=True):
                r=fitz.Rect(info["bbox"]); transform=info["transform"]
                if max(abs(a-b) for a,b in zip(r,clip))<.1 and abs(transform[1])+abs(transform[2])<.01 and transform[0]>0 and transform[3]>0 and info["xref"]:
                    entries=[i for i in page.get_images(full=True) if i[0]==info["xref"]]
                    if entries and not entries[0][1]:
                        raw=pdf.extract_image(info["xref"])
                        if raw["ext"] in {"png","jpeg","jpg","webp"}:
                            candidates.append((len(raw["image"]),raw["ext"],raw["image"]))
                            metrics.append({"format":"original_embedded","bytes":len(raw["image"]),"source_exact":True})
        intersects_raster = any((fitz.Rect(i["bbox"]) & clip).get_area() > 1 for i in page.get_image_info())
        if allow_vector and not intersects_raster and block.get("extraction") != "page_fallback":
            try:
                temp = fitz.open(); p = temp.new_page(width=clip.width,height=clip.height)
                p.show_pdf_page(p.rect, pdf, block["page"]-1, clip=clip)
                svg = sanitize_svg(p.get_svg_image(text_as_path=True)).encode()
                temp.close()
                # An SVG is eligible only if its rendered pixels agree with the source crop.
                with fitz.open(stream=svg,filetype="svg") as vector:
                    vp = vector[0].get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False)
                rendered = Image.open(io.BytesIO(vp.tobytes("png"))).convert("RGB")
                same = rendered.size == im.size
                mae = sum(ImageStat.Stat(ImageChops.difference(im,rendered)).mean)/3 if same else 255
                metrics.append({"format":"svg","bytes":len(svg),"mae":mae,"eligible":same and mae < .5})
                if same and mae < .5: candidates.append((len(svg),"svg",svg))
            except Exception as exc:
                metrics.append({"format":"svg","eligible":False,"reason":"export_or_validation_failed","detail":str(exc)[:160]})
    _, ext, data = min(candidates, key=lambda c:c[0])
    name = digest(data)+"."+ext
    (assets/name).write_bytes(data)
    write(review_dir/"metrics.json", metrics)
    return {"asset":"assets/"+name,"route":"vector_preserve" if ext=="svg" else "raster_keep",
            "editable":"visual" if ext=="svg" else "placement_only", "candidate_metrics":metrics,
            "pixel_width":im.width,"pixel_height":im.height}


def render_text(state):
    docdir = Path(state["docdir"]); block = read(docdir/state["block_ref"])
    role = block["role"]
    tag = "h2" if role=="heading" else "p"
    text = block.get("transcription") or block["text"]
    markup = f'<{tag} class="{ESC(role)}">{ESC(text)}</{tag}>'
    if role=="list": markup='<ul><li>'+ESC(text)+'</li></ul>'
    result = {"html":markup,"route":"native_text" if not block.get("transcription") else "vision_transcription",
              "editable":"text","rendered_text":text, "block_id":block["block_id"]}
    return {"result":result}


def render_figure(state):
    docdir = Path(state["docdir"]); block = read(docdir/state["block_ref"])
    issues = []
    if block.get("chart") and not block.get("force_raster"):
        try:
            chart = validate_chart(block["chart"],block)
            svg = chart_svg(chart)
            name = digest(svg)+".svg"; assets=docdir/"package/assets"; assets.mkdir(parents=True,exist_ok=True)
            (assets/name).write_text(svg,encoding="utf-8")
            rows = '<tr><th>标签</th>'+''.join('<th>'+ESC(s.name)+'</th>' for s in chart.series)+'</tr>'
            for i,label in enumerate(chart.labels):
                rows += '<tr><td>'+ESC(label)+'</td>'+''.join('<td>'+ESC(s.values[i] if s.values[i] is not None else '缺失')+'</td>' for s in chart.series)+'</tr>'
            markup = f'<figure><img width="900" src="assets/{name}" alt="{ESC(chart.title)}"><figcaption>{ESC(chart.unit)}</figcaption></figure><details><summary>可编辑图表的数据</summary><div class="table-scroll"><table>{rows}</table></div></details>'
            markup += ''.join('<p class="note">'+ESC(n)+'</p>' for n in chart.footnotes)
            if block["text"].strip():
                markup += '<details><summary>来源区域文字</summary><pre>'+ESC(block["text"])+'</pre></details>'
            return {"result":{"block_id":block["block_id"],"html":markup,"asset":"assets/"+name,
                   "route":"semantic_rebuild","editable":"data","rendered_text":block["text"],
                   "data":chart.model_dump(),"requires_visual_review":True}}
        except (ValueError,InvalidOperation) as exc:
            issues.append({"code":"chart_reconstruction_rejected","message":str(exc)})
    if block.get("table") and not block.get("force_raster"):
        try:
            markup = table_html(block["table"],block["text"])
            return {"result":{"block_id":block["block_id"],"html":markup,"route":"semantic_table",
                     "editable":"data","rendered_text":block["text"],"data":block["table"],"requires_visual_review":True}}
        except ValueError as exc:
            issues.append({"code":"table_reconstruction_rejected","message":str(exc)})
    image = image_asset(state["source_path"],block,docdir,allow_vector=not block.get("force_raster"))
    return {"result":{"block_id":block["block_id"],**image,"issues":issues,
        "html":f'<figure><img width="{round((block["bbox"][2]-block["bbox"][0])*2)}" src="{image["asset"]}" alt="来源第 {block["page"]} 页区域"><figcaption>保留原图形 · 第 {block["page"]} 页</figcaption></figure>',
        "rendered_text":None,"requires_visual_review":True}}


def text_graph():
    def extract(state):
        block=read(Path(state["docdir"])/state["block_ref"])
        return {"source_text_hash":digest(normalize(block.get("transcription") or block["text"]))}
    def structure(state):
        block=read(Path(state["docdir"])/state["block_ref"])
        if block["role"] not in {"heading","paragraph","list","caption","footnote","header","footer","figure"}:
            raise ValueError("文本角色无效")
        return {}
    def verify(state):
        from html.parser import HTMLParser
        class Text(HTMLParser):
            def __init__(self):super().__init__();self.parts=[]
            def handle_data(self,data):self.parts.append(data)
        parser=Text();parser.feed(state["result"]["html"])
        if digest(normalize("".join(parser.parts)))!=state["source_text_hash"]:
            raise ValueError("文本生成改变了来源内容")
        return {}
    builder = StateGraph(BlockState)
    for name,fn in (("extract",extract),("restore_structure",structure),("generate_html",render_text),("verify",verify)):
        builder.add_node(name,fn)
    builder.add_edge(START,"extract");builder.add_edge("extract","restore_structure")
    builder.add_edge("restore_structure","generate_html");builder.add_edge("generate_html","verify");builder.add_edge("verify",END)
    return builder.compile()


def figure_graph():
    def assess(state):
        block=read(Path(state["docdir"])/state["block_ref"])
        route="raster" if block.get("force_raster") else "semantic" if block.get("chart") or block.get("table") else "preserve"
        return {"processing_route":route}
    builder=StateGraph(BlockState);builder.add_node("assess",assess)
    for name in ("semantic","preserve","raster"):
        builder.add_node(name,render_figure);builder.add_edge(name,END)
    builder.add_edge(START,"assess")
    builder.add_conditional_edges("assess",lambda state:state["processing_route"],["semantic","preserve","raster"])
    return builder.compile()


TEXT_GRAPH = text_graph()
FIGURE_GRAPH = figure_graph()


def process_block(state):
    with BLOCK_LIMIT:
        docdir = Path(state["docdir"]); block = read(docdir/state["block_ref"])
        fingerprint = digest({"renderer":"v2", "block":block})
        path = docdir/"results"/(block["block_id"]+".json")
        if path.exists():
            cached=read(path)
            if cached.get("fingerprint")==fingerprint and (not cached.get("asset") or (docdir/"package"/cached["asset"]).is_file()):
                return cached
            write(docdir/"result-history"/(block["block_id"]+"-"+cached["fingerprint"][:16]+".json"),cached)
            # v2 changes presentation sizing only for existing unchanged raster crops.
            # Reuse their verified bytes instead of encoding identical crops again.
            if cached.get("fingerprint")==digest({"renderer":"v1","block":block}) and cached.get("route")=="raster_keep" and (docdir/"package"/cached["asset"]).is_file():
                cached["html"]=cached["html"].replace('<img ',f'<img width="{round((block["bbox"][2]-block["bbox"][0])*2)}" ',1)
                cached["fingerprint"]=fingerprint
                write(path,cached)
                return cached
        graph = TEXT_GRAPH if block["kind"]=="text" and not block.get("force_raster") else FIGURE_GRAPH
        state={**state,**{k:block[k] for k in ("page","bbox","kind","role","order","related_ids","extraction","repair_count")},"status":"running"}
        result = graph.invoke(state)["result"]
        result.update({"fingerprint":fingerprint,"source_hash":state["source_hash"],"page":block["page"],"status":"completed",
                       "bbox":block["bbox"],"role":block["role"],"kind":block["kind"],"related_ids":block["related_ids"]})
        write(path,result)
        return result
