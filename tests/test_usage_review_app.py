"""Tests for the local usage reviewer app (usage_review_app.py), with AppTest.

usage_review.USAGE_DIR is pointed at a temporary folder holding a copy of the
saved report reports/usage/2026-12-15_1150_rag_usage.json, or at an empty or
missing folder. No model, API key or network is needed.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_usage_review_app -v
"""

import ast
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from usage import usage_review

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "usage_review_app.py")
PROJECT_PACKAGES = {"app", "main", "tickets", "usage"}
SAVED = ROOT / "reports" / "usage" / "2026-12-15_1150_rag_usage.json"


class ReviewerAppTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def run_app(self, usage_dir):
        with mock.patch.object(usage_review, "USAGE_DIR", usage_dir):
            at = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(at.exception)
        return at

    @unittest.skipUnless(SAVED.exists(), "recorded usage export not included in this copy")
    def test_saved_report(self):
        shutil.copy(SAVED, self.dir / SAVED.name)
        at = self.run_app(self.dir)
        self.assertEqual(at.title[0].value, "Recorded RAG usage")
        self.assertEqual(len(at.warning), 1)
        self.assertEqual(at.warning[0].proto.title, "Recorded test run, not live usage")
        self.assertIn("not live usage", at.warning[0].value)
        self.assertIn("RRG-010", at.warning[0].value)
        self.assertEqual({m.label: m.value for m in at.metric},
                         {"API calls": "4", "Input tokens": "995", "Output tokens": "48",
                          "Total cost (USD)": "$0.00017649"})

        table = at.dataframe[0].value
        self.assertEqual(list(table["Step"]), ["Router", "Query rewrite", "Query embedding", "Answer"])
        self.assertEqual(list(table["Model"]), ["openai/gpt-4o-mini", "openai/gpt-4o-mini",
                                                "text-embedding-3-small", "openai/gpt-4o-mini"])
        self.assertEqual(list(table["Input tokens"]), [336, 118, 12, 529])
        self.assertEqual(list(table["Output tokens"][[0, 1, 3]]), [5, 12, 31])
        self.assertTrue(table["Output tokens"].isna()[2])  # embeddings: no output tokens
        self.assertAlmostEqual(table["Cost (USD)"].sum(), 0.00017649, places=10)

        chart = at.echarts_chart[0]
        self.assertEqual(len(chart.datasets[chart.spec["dataset"]["source"]["name"]]), 4)
        self.assertTrue(chart.proto.alt.endswith("Answer costs the most"), chart.proto.alt)
        details = at.table[0].value
        self.assertIn(f"reports/usage/{SAVED.name}", details.to_string())

    def test_no_report(self):
        for usage_dir in (self.dir, self.dir / "missing"):
            at = self.run_app(usage_dir)
            self.assertEqual(at.info[0].proto.title, "No recorded test run")
            self.assertIn("No recorded RAG usage report", at.info[0].value)
            self.assertEqual((len(at.metric), len(at.dataframe), len(at.warning), len(at.error)), (0, 0, 0, 0))
        self.assertFalse((self.dir / "missing").exists())  # nothing is created

    @unittest.skipUnless(SAVED.exists(), "recorded usage export not included in this copy")
    def test_unreported_cost_marks_total_incomplete(self):
        data = json.loads(SAVED.read_text(encoding="utf-8"))
        data["calls"][2]["cost_usd"] = None
        data["totals"].update(cost_usd=None, cost_complete=False, calls_with_unknown_cost=["query_embedding"],
                              cost_usd_known_calls=0.00017625)
        (self.dir / "2026-12-15_1200_rag_usage.json").write_text(json.dumps(data), encoding="utf-8")
        at = self.run_app(self.dir)
        self.assertEqual({m.label: m.value for m in at.metric}["Total cost (USD)"], "Incomplete")
        self.assertTrue(at.dataframe[0].value["Cost (USD)"].isna()[2])  # null, not 0
        self.assertEqual(len(at.warning), 2)

    def test_unreadable_report_shows_short_error(self):
        (self.dir / "2026-12-15_1200_rag_usage.json").write_text("{not json", encoding="utf-8")
        at = self.run_app(self.dir)
        self.assertEqual(len(at.error), 1)
        self.assertIn("could not be read", at.error[0].value)
        self.assertNotIn("Traceback", at.error[0].value)
        self.assertEqual(len(at.metric), 0)


class ReviewerIsolationTest(unittest.TestCase):
    def test_imports_no_app_ticket_or_model_code(self):
        for source in ("app/usage_review_app.py", "usage/usage_review.py"):
            tree = ast.parse((ROOT / source).read_text(encoding="utf-8"))
            names = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                     for alias in node.names}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):  # project packages: keep the module actually imported
                    if node.module in PROJECT_PACKAGES:
                        names |= {f"{node.module}.{alias.name}" for alias in node.names}
                    else:
                        names.add(node.module.split(".")[0])
            self.assertTrue(names <= {"pandas", "streamlit", "usage.usage_review", "json", "dataclasses", "pathlib",
                                      "sys"}, (source, names))

    def test_employee_app_does_not_include_the_reviewer(self):
        self.assertNotIn("usage_review", (ROOT / "app" / "employee_app.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
