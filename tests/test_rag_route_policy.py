import unittest

try:
    from outputs.evaluate_rag_routes_v30 import audit_question, build_trial
except ModuleNotFoundError as exc:
    if not (exc.name or "").startswith("outputs"):
        raise
    # outputs/ holds local experiment scripts and data that are not tracked in git.
    raise unittest.SkipTest("需要本地实验脚本 outputs/evaluate_rag_routes_v30.py（未纳入版本库）") from exc
from research_agent.rag.contracts import validate_plan
from research_agent.rag.route_types import suggest_evidence_type


class RoutePolicyTests(unittest.TestCase):
    def test_conservative_type_suggestions(self):
        self.assertEqual(suggest_evidence_type("Read the legend of the stacked bar chart"), "visual")
        self.assertEqual(suggest_evidence_type("核对风险回报图的读数"), "visual")
        self.assertEqual(suggest_evidence_type("核对正文原话"), "text")
        self.assertEqual(suggest_evidence_type("An interview excerpt on digital twins"), "text")
        self.assertIsNone(suggest_evidence_type("Compare the chart and the narrative"))
        self.assertIsNone(suggest_evidence_type("How did camera calibration affect the estimate?"))
        self.assertIsNone(suggest_evidence_type("Compare the October revenue figures"))

    def test_advisory_type_preserves_query_scope_and_requirements(self):
        quarter = {"id": "q1", "query": "read latest earnings table",
                   "filters": {"document_ids": ["report"]}, "quota": 3, "required": ["figure"]}
        question = {"id": "fixture", "plan": {"task_type": "fact", "subquestions": [quarter]}}
        typed = build_trial(question, {}, "typed")["plan"]
        self.assertEqual(validate_plan(typed)["subquestions"], [dict(quarter, evidence_type="visual")])
        self.assertNotIn("evidence_type", quarter)
        self.assertNotIn("kinds", typed["subquestions"][0]["filters"])

    def test_raw_rank_and_reader_bundle_are_audited_separately(self):
        question = {"id": "fixture", "requirements": [
            {"id": key, "alternatives": [f"doc:{key}"]}
            for key in ("a", "b", "lost", "route", "missing")
        ]}
        def candidate(block):
            return {"evidence_id": f"doc:{block}"}

        routes = (
            ("q1", ["a", "lost", *[f"first-{i}" for i in range(15)], "route"]),
            ("q2", [f"second-{i}" for i in range(16)]),
        )
        result = {
            "subquestions": [{"subquestion_id": key, "result": {
                "recall_candidates": [candidate(block) for block in blocks]}}
                for key, blocks in routes],
            "evidence": [
                dict(candidate("a"), document_id="doc", requested=[{"block_id": "a"}], related=[{"block_id": "b"}]),
                dict(candidate("lost"), document_id="doc", requested=[{"block_id": "lost"}], related=[],
                     retrieval_route="explicit_page_context"),
            ],
            "elapsed_ms": 10,
        }
        checked = audit_question(question, result)
        self.assertEqual(checked["recall20"], .4)
        self.assertEqual(checked["expanded_recall"], .4)
        self.assertEqual([group["status"] for group in checked["groups"]], [
            "primary_selected", "related_selected", "global_top20_not_selected",
            "route_top20_only_not_selected", "outside_route_top20",
        ])
