"""Synthetic fixtures only: no network, model, production data, or investment claims."""
from .state import Evidence


class DemoSource:
    def search_and_read(self, query: str, round_number: int) -> list[Evidence]:
        return [{"id": f"demo-{round_number}",
                 "title": f"离线演示材料 {round_number}（非真实研报）",
                 "text": "此条目仅用于验证编排，不包含真实投资研究结论。",
                 "source": "offline-demo", "published_at": None}]


class DemoAnalyst:
    def plan(self, question: str) -> str:
        return question

    def assess(self, question: str, evidence: list[Evidence]) -> list[str]:
        return [] if len(evidence) >= 2 else ["演示分支：需要第二条样例材料"]

    def refine(self, question: str, gaps: list[str]) -> str:
        return question + "；补充：" + "；".join(gaps)

    def draft(self, question: str, evidence: list[Evidence], gaps: list[str]) -> str:
        lines = ["# LangGraph 离线编排验证", "", "这不是投资研究报告，未调用模型或真实知识库。",
                 "", f"输入问题：{question}", "", f"样例证据数：{len(evidence)}"]
        lines += [f"- [{e['id']}] {e['title']}；来源：{e['source']}" for e in evidence]
        lines += ["", "未完成项：" + ("；".join(gaps) if gaps else "样例条件已满足")]
        return "\n".join(lines) + "\n"
