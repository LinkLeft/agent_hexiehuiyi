from pathlib import Path
from typing import Protocol
from .schema import VisionResponse
from .storage import digest, read, write

INSTRUCTIONS = {
    "analyze_layout": "查看原页与 blocks，检查块边界、阅读顺序、图注脚注归属和遗漏。不要改写原生文字。需要时返回 patches 与完整 reading_order；不能确定则 needs_review。",
    "interpret_chart": "查看原区域，识别图表类型、轴、单位、图例和脚注。仅转录明确标注数据，禁止从像素估计。缺少准确数据则 fallback。输出结构化 chart/table，不生成任意代码。",
    "review_conversion": "独立查看原页/区域和实际浏览器渲染截图，核对内容、数字单位、图注归属、阅读顺序和清晰度。不要依据生成者解释判定正确。填写实际检查过的页码和具体问题，未检查页面不能宣称通过。",
}


class VisionPort(Protocol):
    """Future API adapters return the same strict response; orchestration stays unchanged."""
    def submit(self, docdir: Path, role: str, source_hash: str, inputs: dict) -> str: ...
    def result(self, docdir: Path, task_id: str) -> dict | None: ...


def create_task(docdir, role, source_hash, inputs):
    docdir = Path(docdir)
    input_digest = digest(inputs)
    task_id = f"{role}-{input_digest[:20]}"
    path = docdir / "tasks" / task_id
    if (path / "superseded.json").exists(): (path / "superseded.json").unlink()
    if not (path / "task.json").exists():
        write(path / "task.json", {"task_id": task_id, "source_hash": source_hash,
              "input_digest": input_digest, "role": role, "inputs": inputs,
              "instructions": INSTRUCTIONS[role], "status": "pending"})
        template = VisionResponse(task_id=task_id, source_hash=source_hash, input_digest=input_digest,
                                 role=role, reviewer="填写实际评估者", decision="needs_review")
        write(path / "response.template.json", template.model_dump())
    return task_id


def get_response(docdir, task_id):
    path = Path(docdir) / "tasks" / task_id / "response.json"
    return read(path) if path.exists() else None


def import_response(docdir, response_path):
    docdir = Path(docdir)
    response = VisionResponse.model_validate(read(response_path))
    if "/" in response.task_id or "\\" in response.task_id:
        raise ValueError("无效任务 ID")
    task_path = docdir / "tasks" / response.task_id / "task.json"
    if not task_path.exists():
        raise ValueError("任务不存在")
    task = read(task_path)
    if any(getattr(response, k) != task[k] for k in ("source_hash", "input_digest", "role")):
        raise ValueError("识别结果与当前任务的来源/输入版本不匹配")
    metadata = docdir / "document.json"
    if metadata.exists():
        meta = read(metadata)
        if digest(Path(meta["source_path"]).read_bytes()) != response.source_hash:
            raise ValueError("来源 PDF 已改变，识别结果不能应用")
    permitted = set(task["inputs"].get("pages", []))
    if not set(response.inspected_pages).issubset(permitted):
        raise ValueError("检查页码不属于此任务")
    if response.decision == "pass" and set(response.inspected_pages) != permitted:
        raise ValueError("不能将未检查的页面标为通过")
    locations = {b["block_id"]:page["page"] for p in docdir.glob("pages/*.json")
                 for page in [read(p)] for b in page["blocks"]}
    replacement_ids = {b.block_id for b in (response.replacement_blocks or [])}
    for item in response.patches:
        if item.block_id not in replacement_ids and locations.get(item.block_id) not in response.inspected_pages:
            raise ValueError("只能修正实际检查过页面中的内容块")
    if response.replacement_blocks is not None and (response.role != "analyze_layout" or len(permitted)!=1 or set(response.inspected_pages)!=permitted):
        raise ValueError("完整布局替换只支持已检查的单页布局任务")
    old = get_response(docdir, response.task_id)
    record = response.model_dump()
    if old and old != record:
        raise ValueError("该任务已有不同结果；需要新版本任务，不能覆盖历史评估")
    write(task_path.parent / "response.json", record)
    return response.task_id


def apply_layout(page, response):
    if response["decision"] == "fallback":
        from .extract import fallback_page
        return fallback_page(page)
    if response.get("replacement_blocks") is not None:
        atoms = {a["id"]: a for a in page["atoms"]}
        primitives = {p["id"] for p in page["primitives"]}
        proposed = response["replacement_blocks"]
        ids = [b["block_id"] for b in proposed]
        if len(ids) != len(set(ids)) or not proposed:
            raise ValueError("替换布局必须含唯一块 ID")
        blocks = []
        for spec in proposed:
            if not set(spec["atom_ids"]).issubset(atoms) or not set(spec["primitive_ids"]).issubset(primitives):
                raise ValueError("替换布局引用未知来源元素")
            if not set(spec["related_ids"]).issubset(ids):
                raise ValueError("替换布局关联块不存在")
            blocks.append({**spec, "text":"\n".join(atoms[a]["text"] for a in spec["atom_ids"]),
                "page":page["page"],"source_hash":page["source_hash"],"version":2,
                "order":len(blocks),"extraction":"native_text" if spec["kind"]=="text" and any(atoms[a]["text"].strip() for a in spec["atom_ids"]) else "native_region",
                "repair_count":0,"vision_result":response["task_id"]})
        page["blocks"] = blocks
        page["reading_order"] = ids
        assigned={p for b in blocks for p in b["primitive_ids"]}
        page["decorations"]=[p for p in page["decorations"] if p["id"] not in assigned]
    blocks = {b["block_id"]: b for b in page["blocks"]}
    for patch in response["patches"]:
        if patch["block_id"] not in blocks:
            raise ValueError("识别结果引用了不存在的内容块")
        b = blocks[patch["block_id"]]
        for key in ("kind", "role", "bbox", "related_ids", "chart", "table", "transcription", "image_variant"):
            if patch.get(key) is not None:
                if key == "bbox" and len(patch[key]) != 4:
                    raise ValueError("bbox 必须有四个坐标")
                if key == "related_ids" and not set(patch[key]).issubset(blocks):
                    raise ValueError("关联块不存在")
                if key == "transcription" and b.get("text","").strip():
                    raise ValueError("不能用模型转录替换原生文字")
                b[key] = patch[key]
        b["vision_result"] = response["task_id"]
        b["version"] = b.get("version", 1) + 1
    if response.get("reading_order") is not None:
        order = response["reading_order"]
        if len(order) != len(blocks) or set(order) != set(blocks):
            raise ValueError("reading_order 必须完整且不重复")
        page["reading_order"] = order
    for b in blocks.values():
        b["order"] = page["reading_order"].index(b["block_id"])
    page["layout_review"] = response["decision"]
    page["vision_issues"] = response["issues"]
    return page


class ManualVision:
    submit = staticmethod(create_task)
    result = staticmethod(get_response)
