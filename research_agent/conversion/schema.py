from typing import Annotated, Literal, TypedDict
from pydantic import BaseModel, ConfigDict, Field

KINDS = {"text", "table", "chart", "image", "formula", "unknown"}


def merge_results(left: dict, right: dict) -> dict:
    return {**left, **right}


class BatchState(TypedDict, total=False):
    batch_id: str
    manifest_ref: str
    documents: Annotated[dict, merge_results]
    counts: dict
    metrics: dict


class DocumentState(TypedDict, total=False):
    document_id: str
    docdir: str
    source_hash: str
    source_path: str
    page_count: int
    page_cursor: int
    page_number: int
    page_ref: str
    layout_ref: str
    sample_pages: list[int]
    phase: str
    task_id: str
    repairs: int
    status: str
    package_ref: str
    evaluation_ref: str
    human_decision: str
    output_digest: str
    chart_task_ids: list[str]
    page_status_ref: str
    block_results_ref: str


class BlockState(TypedDict, total=False):
    docdir: str
    source_path: str
    source_hash: str
    block_ref: str
    block_id: str
    result: dict
    processing_route: str
    source_text_hash: str
    page: int
    bbox: list[float]
    kind: str
    role: str
    order: int
    related_ids: list[str]
    extraction: str
    issues: list[dict]
    repair_count: int
    status: str


class BlockPoolState(TypedDict, total=False):
    docdir: str
    jobs: list[dict]
    results: Annotated[dict, merge_results]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Series(StrictModel):
    name: str
    values: list[str | None]


class ChartData(StrictModel):
    kind: Literal["bar", "grouped_bar", "line"]
    title: str
    labels: list[str]
    series: list[Series]
    unit: str = ""
    footnotes: list[str] = Field(default_factory=list)
    axis_min: str
    axis_max: str
    axis_scale: Literal["linear"] = "linear"
    value_origin: Literal["native_labels", "visible_labels"]
    source_literals: list[str]


class TableData(StrictModel):
    rows: list[list[str]]
    header_rows: int = 1
    spans: list[dict] = Field(default_factory=list)
    footnotes: list[str] = Field(default_factory=list)
    source_literals: list[str]


class BlockPatch(StrictModel):
    block_id: str
    kind: Literal["text", "table", "chart", "image", "formula", "unknown"] | None = None
    role: Literal["heading", "paragraph", "list", "caption", "footnote", "header", "footer", "figure"] | None = None
    bbox: list[float] | None = None
    related_ids: list[str] | None = None
    chart: ChartData | None = None
    table: TableData | None = None
    transcription: str | None = None
    image_variant: Literal["same_size", "scaled_85", "lossless"] | None = None


class LayoutBlock(StrictModel):
    block_id: str = Field(pattern=r"^[a-zA-Z0-9_-]+$")
    kind: Literal["text", "table", "chart", "image", "formula", "unknown"]
    role: Literal["heading", "paragraph", "list", "caption", "footnote", "header", "footer", "figure"]
    bbox: list[float] = Field(min_length=4, max_length=4)
    atom_ids: list[str]
    primitive_ids: list[str] = Field(default_factory=list)
    related_ids: list[str] = Field(default_factory=list)


class VisionResponse(StrictModel):
    task_id: str
    source_hash: str
    input_digest: str
    role: Literal["analyze_layout", "interpret_chart", "review_conversion"]
    reviewer: str = Field(min_length=1)
    decision: Literal["pass", "revise", "fallback", "needs_review"]
    inspected_pages: list[int] = Field(default_factory=list)
    patches: list[BlockPatch] = Field(default_factory=list)
    replacement_blocks: list[LayoutBlock] | None = None
    reading_order: list[str] | None = None
    issues: list[dict] = Field(default_factory=list)
    notes: str = ""
