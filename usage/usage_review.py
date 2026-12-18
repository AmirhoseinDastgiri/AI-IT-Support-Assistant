"""Read-only access to recorded RAG usage reports for usage_review_app.py.

Reads the newest reports/usage/*_rag_usage.json written by measure_rag_usage.py.
Pure Python: no Streamlit, no network, no API key, no ticket data. Nothing is
written.
"""

import json
from dataclasses import dataclass
from pathlib import Path

USAGE_DIR = Path(__file__).resolve().parents[1] / "reports" / "usage"
PATTERN = "*_rag_usage.json"
STEP_LABELS = {
    "router": "Router",
    "query_rewrite": "Query rewrite",
    "query_embedding": "Query embedding",
    "answer": "Answer",
}


class ReportError(Exception):
    """The report file exists but cannot be read as a RAG usage report."""


@dataclass
class UsageReport:
    file_name: str
    data: dict

    @property
    def calls(self):
        return self.data["calls"]

    @property
    def totals(self):
        return self.data["totals"]

    @property
    def cost_complete(self):
        return bool(self.totals.get("cost_complete")) and self.totals.get("cost_usd") is not None


def latest_report_path(usage_dir=None):
    """The newest RAG usage report (file names start with YYYY-MM-DD_HHMM), or None."""
    folder = Path(usage_dir or USAGE_DIR)
    if not folder.is_dir():
        return None
    files = sorted(folder.glob(PATTERN))
    return files[-1] if files else None


def load_report(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as err:
        raise ReportError(type(err).__name__) from None
    if not isinstance(data, dict) or not isinstance(data.get("calls"), list) or not isinstance(data.get("totals"), dict):
        raise ReportError("missing calls or totals")
    for call in data["calls"]:
        if not isinstance(call, dict) or "step" not in call:
            raise ReportError("a call has no step")
    return UsageReport(Path(path).name, data)


def call_rows(report):
    """One row per recorded API call, in call order. Unreported values stay None."""
    return [
        {
            "Call": call.get("call"),
            "Step": STEP_LABELS.get(call["step"], call["step"]),
            "Endpoint": call.get("endpoint"),
            "Model": call.get("response_model") or call.get("requested_model"),
            "Input tokens": call.get("input_tokens"),
            "Output tokens": call.get("output_tokens"),
            "Cost (USD)": call.get("cost_usd"),
            "Time (s)": call.get("elapsed_s"),
        }
        for call in report.calls
    ]


def format_cost(value):
    return "not reported" if value is None else f"${value:.8f}".rstrip("0").rstrip(".")
