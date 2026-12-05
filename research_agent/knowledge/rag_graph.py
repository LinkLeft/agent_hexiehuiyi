from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from .retrieval import search_evidence


class EvidenceState(TypedDict, total=False):
    query: str
    principal: str
    date_from: str
    date_to: str
    evidence: dict
    answer: dict
    status: str


def build_rag_graph(database, models=None, checkpointer=None):
    def retrieve(state):
        evidence = search_evidence(database, state["query"], state["principal"], models,
                                   state.get("date_from"), state.get("date_to"))
        return {"evidence": evidence, "status": "waiting_for_reader"}

    def reader(state):
        if not state["evidence"]["evidence"]:
            return {"status": "insufficient_evidence", "answer": {"text": "没有可用的授权证据", "citations": []}}
        response = interrupt({"kind": "read_evidence", "query": state["query"], "evidence": state["evidence"]})
        valid = set()
        for hit in state["evidence"]["evidence"]:
            valid.add(hit["document_id"]+":"+hit["block_id"])
            valid.update(hit["document_id"]+":"+b["block_id"] for b in hit["related"])
        if not response.get("text") or not response.get("citations") or not set(response["citations"]).issubset(valid):
            raise ValueError("Answer requires citations to retrieved evidence")
        # Citation existence is deterministic; entailment still requires independent review.
        return {"answer": response, "status": "needs_answer_review"}
    graph = StateGraph(EvidenceState)
    graph.add_node("retrieve", retrieve); graph.add_node("reader", reader)
    graph.add_edge(START, "retrieve"); graph.add_edge("retrieve", "reader"); graph.add_edge("reader", END)
    return graph.compile(checkpointer=checkpointer)
