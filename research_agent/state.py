from typing import TypedDict


class Evidence(TypedDict):
    id: str
    title: str
    text: str
    source: str
    published_at: str | None


class ResearchState(TypedDict, total=False):
    question: str
    query: str
    rounds: int
    max_rounds: int
    evidence: list[Evidence]
    gaps: list[str]
    sufficient: bool
    report: str
    status: str
