"""Local reviewer app for one recorded RAG usage test run.

Shows the newest reports/usage/*_rag_usage.json (written by measure_rag_usage.py):
model, tokens, cost and calls per step. It is a recorded synthetic test run,
not live usage. Separate from the employee app (app.py): no chat, no tickets,
no API key, no settings, no file actions. Run it locally only:

    venv\\Scripts\\streamlit.exe run app\\usage_review_app.py --server.address=127.0.0.1
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]  # project root, so the packages import when Streamlit runs this file
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from usage import usage_review

st.set_page_config(page_title="Recorded RAG usage (test run)", page_icon=":material/receipt_long:")

st.title("Recorded RAG usage", anchor=False)

path = usage_review.latest_report_path()
if path is None:
    st.info(
        "No recorded RAG usage report found in `reports/usage/`. "
        "Create one with `venv\\Scripts\\python.exe -m usage.measure_rag_usage`.",
        title="No recorded test run",
        icon=":material/info:",
    )
    st.stop()

try:
    report = usage_review.load_report(path)
except usage_review.ReportError:
    st.error(f"The report `{path.name}` could not be read as a RAG usage report.", icon=":material/error:")
    st.stop()

data, totals = report.data, report.totals
st.warning(
    f"This page shows one saved measurement of a synthetic test question ({data.get('test_case', 'unknown case')}), "
    f"recorded at {data.get('measured_at', 'an unknown time')}. It is not live usage and does not update.",
    title="Recorded test run, not live usage",
    icon=":material/history:",
)

with st.container(horizontal=True):
    st.metric("API calls", totals.get("calls", len(report.calls)), border=True)
    st.metric("Input tokens", totals.get("input_tokens") if totals.get("input_tokens") is not None else "–", border=True)
    st.metric("Output tokens", totals.get("output_tokens") if totals.get("output_tokens") is not None else "–", border=True)
    if report.cost_complete:
        st.metric("Total cost (USD)", usage_review.format_cost(totals["cost_usd"]), border=True,
                  help="Sum of the costs OpenRouter reported for each call in this test run.")
    else:
        st.metric("Total cost (USD)", "Incomplete", border=True,
                  help=f"Known calls only: {usage_review.format_cost(totals.get('cost_usd_known_calls'))}. "
                       f"No cost reported for: {', '.join(totals.get('calls_with_unknown_cost') or []) or 'unknown'}.")
if not report.cost_complete:
    st.warning("At least one call reported no cost, so the total is incomplete. Missing costs are shown as "
               "\"not reported\", not as zero.", icon=":material/warning:")

rows = pd.DataFrame(usage_review.call_rows(report))
with st.container(border=True):
    st.subheader("Calls by step", anchor=False)
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Call": st.column_config.NumberColumn(width="small"),
            "Input tokens": st.column_config.NumberColumn(format="%d"),
            "Output tokens": st.column_config.NumberColumn(format="%d", help="Empty: not applicable or not reported"),
            "Cost (USD)": st.column_config.NumberColumn(format="$%.8f", help="Empty: not reported by the provider"),
            "Time (s)": st.column_config.NumberColumn(format="%.2f"),
        },
        alt="API calls of the recorded RAG test run, one row per step, with model, tokens and cost",
        key="calls_table",
    )

known = rows.dropna(subset=["Cost (USD)"])[["Step", "Cost (USD)"]]
if not known.empty:
    with st.container(border=True):
        st.subheader("Cost by step", anchor=False)
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "dataset": {"source": known},
                "xAxis": {"type": "category"},
                "yAxis": {"type": "value", "name": "USD"},
                "series": [{"type": "bar", "encode": {"x": "Step", "y": "Cost (USD)"}, "label": {"show": True}}],
            },
            alt=f"Provider-reported cost per step of the recorded test run; "
                f"{known.loc[known['Cost (USD)'].idxmax(), 'Step']} costs the most",
            key="cost_chart",
        )
        if len(known) < len(rows):
            st.caption("Steps without a reported cost are not shown in this chart.")

with st.container(border=True):
    st.subheader("Recorded run", anchor=False)
    index = data.get("index") or {}
    st.table(
        {
            "Report file": f"reports/usage/{report.file_name}",
            "Recorded at": data.get("measured_at", "–"),
            "Test case": data.get("test_case", "–"),
            "Entry point": data.get("entry_point", "–"),
            "Index": f"{index.get('path', '–')} ({index.get('chunks', '–')} chunks)",
            "Route": data.get("path", "–"),
            "Request time": f"{data.get('request_elapsed_s', '–')} s",
        },
        border="horizontal",
        alt="Details of the recorded test run",
    )
    st.caption("Costs are as reported by OpenRouter in each response. No prompts, answers or keys are stored in the report.")
