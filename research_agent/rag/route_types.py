"""Advisory evidence types for dialogue-authored retrieval plans."""

import re


EVIDENCE_TYPES = frozenset({"visual", "text"})

PLANNING_GUIDANCE = (
    "Set evidence_type=visual when the requested evidence must be read from a "
    "plot, figure, diagram or specific table. Preserve identifying details "
    "such as series, axes, columns, periods and units in the search query. "
    "An exhibit can be indexed as an image or an unknown block.",
    "Set evidence_type=text when seeking the report's narrative, a quoted "
    "statement, methodology, qualifiers, or an author's explanation. For a "
    "question asking for both exhibit values and a prose explanation, use "
    "separate routes if the requested source artifacts differ. Preserve "
    "captions, footnotes and data within an exhibit when they belong together. "
    "A rasterized paragraph or an unknown region can still contain prose.",
    "Omit evidence_type if either representation can answer the requirement. "
    "A type guides which retrieved evidence reaches the reader. Use focused "
    "source-language query terms to change which candidates are recalled. "
    "Retain a nonzero delivery quota for each distinct artifact and keep the "
    "total quota at or below eight.",
)

_VISUAL = re.compile(
    r"\b(?:charts?|plots?|tables?|exhibits?|scatterplots?|diagrams?|"
    r"trend lines?|stacked bars?|axis|axes|legends?|in (?:the|this) figures?|"
    r"figures?\s+[\dA-Z])\b"
    r"|图表|折线图?|柱状图?|散点图?|风险回报图|柱顶|"
    r"按图读取|图上|坐标轴|图例|趋势线|表格|数据表|营收表|表头|财务表",
    re.IGNORECASE,
)
_TEXT = re.compile(
    r"\b(?:prose|narrative|body text|author(?:'s)? explanation|quoted statement|"
    r"methodology paragraph|transcript|interview excerpt)\b"
    r"|正文|文字叙述|段落|原话|方法说明|解释文字|访谈摘录",
    re.IGNORECASE,
)


def suggest_evidence_type(query):
    """Suggest a type for an explicit artifact mention, leaving ambiguity open."""
    visual = bool(_VISUAL.search(query))
    prose = bool(_TEXT.search(query))
    if visual == prose:
        return None
    return "visual" if visual else "text"
