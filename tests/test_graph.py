import os
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import tempfile
import unittest
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from research_agent.demo import DemoAnalyst, DemoSource
from research_agent.graph import build_graph


class EmptySource:
    def search_and_read(self, query, round_number):
        return []


class GraphTests(unittest.TestCase):
    def test_followup_retrieval_and_durable_state(self):
        with tempfile.TemporaryDirectory() as directory:
            db = str(Path(directory) / "checkpoints.sqlite3")
            config = {"configurable": {"thread_id": "durable-demo"}}
            with SqliteSaver.from_conn_string(db) as saver:
                graph = build_graph(DemoSource(), DemoAnalyst(), saver)
                result = graph.invoke({"question": "示例", "max_rounds": 2}, config)
                self.assertEqual(result["rounds"], 2)
                self.assertEqual(result["status"], "completed")
            with SqliteSaver.from_conn_string(db) as reopened:
                graph = build_graph(DemoSource(), DemoAnalyst(), reopened)
                self.assertEqual(graph.get_state(config).values, result)
                self.assertEqual(graph.get_state(config).next, ())

    def test_no_evidence_stops_at_budget_without_claiming_success(self):
        graph = build_graph(EmptySource(), DemoAnalyst())
        result = graph.invoke({"question": "示例", "max_rounds": 2})
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["status"], "insufficient_evidence")

    def test_input_validation(self):
        graph = build_graph(DemoSource(), DemoAnalyst())
        with self.assertRaises(ValueError):
            graph.invoke({"question": " "})
        with self.assertRaises(ValueError):
            graph.invoke({"question": "示例", "max_rounds": 6})
