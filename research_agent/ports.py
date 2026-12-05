"""Replace these ports with MCP and model implementations when connecting live data."""
from typing import Protocol
from .state import Evidence


class ResearchSource(Protocol):
    def search_and_read(self, query: str, round_number: int) -> list[Evidence]: ...


class ResearchAnalyst(Protocol):
    def plan(self, question: str) -> str: ...

    def assess(self, question: str, evidence: list[Evidence]) -> list[str]:
        """Return missing evidence; empty means sufficient for this task."""
        ...

    def refine(self, question: str, gaps: list[str]) -> str: ...

    def draft(self, question: str, evidence: list[Evidence], gaps: list[str]) -> str: ...
