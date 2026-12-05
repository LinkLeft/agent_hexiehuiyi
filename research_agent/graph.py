from langgraph.graph import END, START, StateGraph
from .ports import ResearchAnalyst, ResearchSource
from .state import ResearchState


def build_graph(source: ResearchSource, analyst: ResearchAnalyst, checkpointer=None):
    def plan(state: ResearchState):
        question = state.get("question", "").strip()
        maximum = state.get("max_rounds", 2)
        if not question:
            raise ValueError("研究问题不能为空")
        if not 1 <= maximum <= 5:
            raise ValueError("检索轮数必须在 1–5 之间")
        return {"question": question, "query": analyst.plan(question),
                "max_rounds": maximum, "rounds": 0, "evidence": [],
                "gaps": [], "sufficient": False, "report": "", "status": "running"}

    def retrieve(state: ResearchState):
        round_number = state["rounds"] + 1
        found = source.search_and_read(state["query"], round_number)
        # Source-qualified IDs prevent collisions between different libraries.
        merged = {(e["source"], e["id"]): e for e in state["evidence"]}
        for evidence in found:
            merged[(evidence["source"], evidence["id"])] = evidence
        return {"evidence": list(merged.values()), "rounds": round_number}

    def assess(state: ResearchState):
        gaps = analyst.assess(state["question"], state["evidence"])
        return {"gaps": gaps, "sufficient": not gaps}

    def route(state: ResearchState):
        return "refine" if state["gaps"] and state["rounds"] < state["max_rounds"] else "report"

    def refine(state: ResearchState):
        return {"query": analyst.refine(state["question"], state["gaps"])}

    def report(state: ResearchState):
        return {"report": analyst.draft(state["question"], state["evidence"], state["gaps"]),
                "status": "insufficient_evidence" if state["gaps"] else "completed"}

    builder = StateGraph(ResearchState)
    for name, node in [("plan", plan), ("retrieve", retrieve), ("assess", assess),
                       ("refine", refine), ("report", report)]:
        builder.add_node(name, node)
    builder.add_edge(START, "plan")
    builder.add_edge("plan", "retrieve")
    builder.add_edge("retrieve", "assess")
    builder.add_conditional_edges("assess", route, {"refine": "refine", "report": "report"})
    builder.add_edge("refine", "retrieve")
    builder.add_edge("report", END)
    return builder.compile(checkpointer=checkpointer)
