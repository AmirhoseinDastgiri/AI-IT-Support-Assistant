"""Local IT demo page: open-ticket queue and one ticket by ID, read-only.
Separate from the employee app.

Sidebar: the open-ticket queue, P1 to P4 and by earliest first-response due time
within each priority (it_queue.py), with overdue tickets marked, plus a separate
list of tickets awaiting priority. Each entry has a department badge, and a
department filter (?department=Sales) narrows both lists. Clicking an entry opens
its detail view.
Detail: every saved ticket field (title, description, department, status,
priority and its review status, creation time, the first-response SLA due time
with its details), what the employee tried with the approved guide ("I tried
it; still not fixed"), the saved screenshots shown inline, and the AI usage
of status/SLA chat requests linked to this verified ticket ID.
"Get AI suggestion" (IT only, like the whole page) is the page's one model
call, made only when clicked, never on load: local OCR (local_ocr.py) reads the
screenshots on this machine, and only text (ticket text, guide feedback, OCR
lines, each with a stable ID) goes to the model, never the images (ai_hint.py).
The result is labelled an unverified AI hint: evidence from ticket text as
quotes checked against it, from screenshots as cited OCR line IDs shown as the
original line (unknown IDs rejected), a possible cause only if the evidence
supports one (never the title alone), and the next check to try; otherwise it
says the evidence is insufficient. It is kept in session state only and
changes no priority, SLA or other ticket data. A second tab
shows AI usage of general RAG requests by Berlin date (usage_log.py; request
count, tokens by model, USD cost with missing costs flagged, indexing apart). It reads the same
ticket database as the employee app (ticket_store.configured_db(): the
IT_SUPPORT_TICKET_DB setting, else storage/tickets.db) through the read-only
readers: TicketStore(read_only=True).get_ticket / get_guide_feedback /
list_open_tickets / get_ticket_images. Due times come from the same Python SLA
function the chat uses (sla.py, via sla_tool); nothing is written.

It runs as the IT view of the single demo app (app/demo_app.py), which registers
it only after the demo IT sign-in. The page also checks that sign-in itself
(demo_auth.is_it_signed_in) before it reads anything, so started on its own or
opened without the sign-in it shows only a notice. The employee page
(employee_app.py) neither links to nor imports this page. Run it only on this
machine, with synthetic demo data.

    venv\\Scripts\\streamlit.exe run app\\demo_app.py --server.port 8603 --server.address 127.0.0.1

After signing in, open one ticket directly with /it?ticket=TKT-000001.
"""

import hashlib
import json
import logging
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]  # project root, so the packages import when Streamlit runs this file
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import demo_auth
from tickets import ai_hint, local_ocr
from usage import usage_log
from tickets.guide_lookup import recommend_guide
from tickets.it_queue import build_queue, filter_department
from main.sla import BERLIN
from main.sla_tool import calculate_sla_deadline
from tickets.ticket_store import DEPARTMENTS, PRIORITY_PENDING, UNKNOWN_DEPARTMENT, TicketStore, configured_db, parse_id

log = logging.getLogger(__name__)
READ_ERROR = "Could not read the ticket database."
ALL_DEPARTMENTS = "all"
DEPARTMENT_LABELS = {ALL_DEPARTMENTS: "All", "sales": "Sales", "marketing": "Marketing", "hr": "HR",
                     "unknown": "Unknown"}
DEPARTMENT_COLORS = {"sales": "blue", "marketing": "violet", "hr": "green", "unknown": "gray"}


def open_ticket(ticket_id: str) -> None:
    """Queue button callback: show this ticket in the detail view (and the URL)."""
    st.session_state.ticket = ticket_id


MARKDOWN_SPECIALS = re.compile(r"([\\`*_{}\[\]()<>#+\-.!|~:$])")
HINT_STATE = "it_ai_hints"  # ticket ID -> last AI suggestion result; this session only
OCR_STATE = "it_ocr_lines"  # image SHA-256 -> lines local OCR read; this session only


def md(text) -> str:
    """Text shown literally inside st.markdown (no formatting, links or colours)."""
    return MARKDOWN_SPECIALS.sub(r"\\\1", str(text))


def format_created(value: str) -> str:
    try:
        created = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return md(value)
    created = created.replace(tzinfo=BERLIN) if created.tzinfo is None else created.astimezone(BERLIN)
    return f"{created:%d.%m.%Y %H:%M} ({created:%A}), Europe/Berlin · saved as {md(value)}"


def sla_text(pending: bool, sla: dict | None) -> str:
    if pending:
        return "No SLA clock: the priority is pending IT review."
    if not sla or "due_local" not in sla:
        return "Unavailable: the due time could not be calculated."
    holidays = ", ".join(str(h) for h in sla.get("holidays_applied") or []) or "none"
    return (f"First response due {sla['due_local']} ({sla.get('due_weekday', '')}), {sla.get('timezone', '')} · "
            f"{sla.get('due_at', '')} · holidays applied: {md(holidays)}")


def show_fields(ticket: dict, pending: bool, sla: dict | None) -> None:
    """Every saved field of the ticket; the employee's text is shown literally."""
    st.subheader("Ticket details")
    department = ticket.get("department") or UNKNOWN_DEPARTMENT
    with st.container(border=True, key="ticket_fields"):
        st.caption("Title (the employee's words)")
        st.code(ticket["title"], language=None, wrap_lines=True)
        st.caption("Description (the employee's words)")
        st.code(ticket["description"], language=None, wrap_lines=True)
        st.markdown(
            f"**Department:** {md(DEPARTMENT_LABELS.get(department, department))}  \n"
            f"**Status:** {md(ticket['status'].capitalize())}  \n"
            f"**Priority:** {'none yet' if pending else md(ticket['priority'])}  \n"
            f"**Priority status:** {'Pending IT review' if pending else 'Set'}  \n"
            f"**Created:** {format_created(ticket['created_at'])}  \n"
            f"**SLA:** {sla_text(pending, sla)}")


def show_screenshots(ticket_id: str, images: list[dict]) -> None:
    """The saved screenshots, inline. Displayed only: this sends them nowhere."""
    st.subheader("Screenshots")
    if not images:
        st.info("No screenshots were saved with this ticket.", icon=":material/hide_image:")
        return
    st.caption(f"{len(images)} saved screenshot(s), in upload order.")
    with st.container(key="screenshots"):
        for position, image in enumerate(images, start=1):
            st.image(image["data"], caption=f"{position}. {image['filename']} ({image['size_bytes'] / 1024:.0f} KiB)",
                     alt=f"Screenshot {position} that the employee attached to ticket {ticket_id}")


def read_screenshot_text(images: list[dict]) -> tuple[dict[int, list[str]], list[int]]:
    """Local OCR on each screenshot (cached per image in this session):
    position -> lines, and the positions OCR could not read."""
    cache = st.session_state.setdefault(OCR_STATE, {})
    lines, failed = {}, []
    for position, image in enumerate(images, start=1):
        digest = hashlib.sha256(image["data"]).hexdigest()
        if digest not in cache:
            try:
                cache[digest] = [line.text for line in local_ocr.read_text(image["data"])]
            except Exception as err:  # the OCR engine can fail in many ways; the hint still works without it
                log.error("IT view: local OCR failed: %s", type(err).__name__)
                failed.append(position)
                continue
        lines[position] = cache[digest]
    return lines, failed


def request_hint(ticket: dict, feedback: dict | None, images: list[dict]) -> None:
    """The page's only model call, run from the button. Text only, never the images."""
    if not demo_auth.is_it_signed_in():  # IT only, even if this is ever called from elsewhere
        return
    ocr_lines, ocr_failed = read_screenshot_text(images)
    hint_input = ai_hint.collect_input(ticket, feedback, ocr_lines)
    result = {"sources": hint_input.labels(), "images": len(images),
              "ocr_read": sum(1 for lines in ocr_lines.values() if lines), "ocr_failed": ocr_failed}
    try:
        result["hint"] = ai_hint.suggest(hint_input, ai_hint.make_llm())
    except ai_hint.HintError as err:
        result["error"] = str(err)
    except Exception as err:  # network, provider or library errors: no details on the page
        log.error("IT view: AI suggestion failed: %s", type(err).__name__)
        result["error"] = "The AI suggestion failed. Try again later."
    st.session_state.setdefault(HINT_STATE, {})[ticket["ticket_id"]] = result


def show_ai_hint(ticket: dict, feedback: dict | None, images: list[dict]) -> None:
    st.subheader("AI suggestion")
    st.caption("IT only, and only when you click. Local OCR reads the screenshots on this machine; then the "
               "ticket text, the guide feedback and the OCR text go to the language model. The screenshots "
               "are never sent. The result is not saved and changes no priority, SLA or ticket data.")
    if st.button("Get AI suggestion", key="get_ai_hint", icon=":material/lightbulb:"):
        with st.spinner("Reading the screenshots locally and asking the model..."):
            request_hint(ticket, feedback, images)
    result = st.session_state.get(HINT_STATE, {}).get(ticket["ticket_id"])
    if result is None:
        return
    if "error" in result:
        st.error(result["error"], icon=":material/error:")
        return

    hint = result["hint"]
    with st.container(border=True, key="ai_hint"):
        st.badge("Unverified AI hint", color="orange", icon=":material/warning:")
        st.caption("Written by a language model from the ticket text and screenshot text. "
                   "It may be wrong: check it before acting on it.")
        if hint.title_only:
            st.warning("Not enough evidence: the ticket title alone cannot support a cause.",
                       icon=":material/help:")
        elif not hint.sufficient:
            st.warning("Not enough evidence: the ticket text and screenshot text do not support "
                       "a specific cause.", icon=":material/help:")
        st.markdown("**Evidence**")
        if hint.evidence:
            for item in hint.evidence:
                st.caption(md(item.source))
                st.code(item.quote, language=None, wrap_lines=True)
        else:
            st.caption("No quote from the ticket or its screenshots.")
        if hint.dropped_quotes:
            st.caption(f"{hint.dropped_quotes} quote(s) from the model do not occur in the ticket text "
                       "and are not shown. Screenshot text counts only when cited by its OCR line ID.")
        if hint.rejected_ids:
            st.caption(f"{hint.rejected_ids} cited OCR line ID(s) do not exist and are not shown.")
        if hint.possible_cause:
            st.markdown("**Possible cause**")
            st.markdown(md(hint.possible_cause))
        st.markdown("**Next check to try**")
        st.markdown(md(hint.next_check) if hint.next_check
                    else "Collect more details from the employee (exact error text, when it started, a screenshot).")
        ocr_note = (f"Screenshots: {result['images']}, text read locally from {result['ocr_read']}"
                    + (f", OCR failed for screenshot(s) {', '.join(map(str, result['ocr_failed']))}"
                       if result["ocr_failed"] else "") + ". No images were sent.")
        st.caption("Sent to the model: " + md("; ".join(result["sources"])) + ". " + md(ocr_note))


def show_detail(db, ticket_id: str) -> None:
    ticket = feedback = None
    images = []
    if parse_id(ticket_id) is not None and db.is_file():  # never create the database
        try:
            with TicketStore(db, read_only=True) as store:
                if store.ticket_exists(ticket_id):
                    ticket = store.get_ticket(ticket_id)
                    feedback = store.get_guide_feedback(ticket_id)
                    images = store.get_ticket_images(ticket_id)
        except sqlite3.Error as err:
            log.error("IT view could not read the ticket database: %s", type(err).__name__)
            st.error(READ_ERROR)
            return
    if ticket is None:
        st.error(f"No ticket with ID {ticket_id}.", icon=":material/search_off:")
        return

    pending = ticket["priority_status"] == PRIORITY_PENDING
    sla = None
    if pending:
        due, due_help = "No deadline", "The priority is pending IT review, so no SLA clock runs yet."
    else:
        sla = json.loads(calculate_sla_deadline.invoke({"priority": ticket["priority"],
                                                        "created_at": ticket["created_at"]}))
        due = sla.get("due_local", "Unavailable")
        due_help = (f"First-response due time, Europe/Berlin "
                    f"({sla.get('due_weekday', '')}, {sla.get('due_at', '')}).")

    st.subheader(ticket["ticket_id"])
    with st.container(horizontal=True, key="ticket_facts"):
        st.metric("Status", ticket["status"].capitalize(), border=True)
        st.metric("Priority", "Pending IT review" if pending else ticket["priority"], border=True)
        st.metric("First response due", due, help=due_help, border=True)
    show_fields(ticket, pending, sla)

    st.subheader("What the employee tried")
    if feedback is None:
        st.info("No guide feedback was saved with this ticket.", icon=":material/info:")
    else:
        with st.container(border=True, key="guide_feedback"):
            outcome = "Still not fixed after trying the step" if feedback["still_not_fixed"] else "—"
            st.markdown(f"**Error code:** {feedback['error_code']}  \n"
                        f"**Guide:** {feedback['guide_id']}, section {feedback['section_id']}, "
                        f"version {feedback['version']}  \n"
                        f"**Outcome:** {outcome}")
            st.caption("Step the employee tried (their own words):")
            st.code(feedback["attempted_step"], language=None, wrap_lines=True)

    show_screenshots(ticket["ticket_id"], images)
    show_ai_hint(ticket, feedback, images)
    show_ticket_usage(usage_log.usage_db_for(db), ticket["ticket_id"])


STEP_LABELS = {"router": "Routing", "query_rewrite": "Query rewrite", "query_embedding": "Query embedding",
               "answer": "Answer", "tool_call": "Tool call", "index_embedding": "Index embedding"}


def read_usage(usage_db, method: str, *args) -> list[dict] | None:
    """Rows from the read-only usage log; None (after an error message) if it cannot be read."""
    try:
        with usage_log.UsageStore(usage_db, read_only=True) as store:
            return getattr(store, method)(*args)
    except sqlite3.Error as err:
        log.error("IT view could not read the usage log: %s", type(err).__name__)
        st.error("Could not read the AI usage log.")
        return None


def show_usage_summary(summary: usage_log.Summary, key: str) -> None:
    """Request count, calls, cost (flagged when incomplete) and tokens by model."""
    with st.container(horizontal=True, key=f"{key}_metrics"):
        st.metric("Requests", summary.requests, border=True)
        st.metric("Model calls", summary.calls, border=True)
        if summary.cost_complete:
            st.metric("Cost (USD)", usage_log.format_usd(summary.cost_known_usd), border=True,
                      help="Sum of the costs OpenRouter reported for each call.")
        else:
            st.metric("Cost (USD)", "Incomplete", border=True,
                      help=f"Known calls only: {usage_log.format_usd(summary.cost_known_usd)}.")
    if not summary.cost_complete:
        st.warning(f"{summary.missing_cost_calls} call(s) reported no cost, so the total is incomplete. "
                   f"Known cost: {usage_log.format_usd(summary.cost_known_usd)}. "
                   "Missing costs are not counted as zero.", icon=":material/warning:")
    with st.container(key=f"{key}_models"):
        st.dataframe(pd.DataFrame([{
            "Model": m.model, "Calls": m.calls, "Input tokens": m.input_tokens, "Output tokens": m.output_tokens,
            "Cost (USD)": usage_log.format_usd(m.cost_known_usd) if not m.missing_cost_calls
            else f"missing for {m.missing_cost_calls} call(s); known {usage_log.format_usd(m.cost_known_usd)}",
        } for m in summary.by_model]), hide_index=True)
    st.caption("Calls by step: " + ", ".join(f"{STEP_LABELS.get(step, step)} {count}"
                                             for step, count in summary.by_step.items()))


def show_ticket_usage(usage_db, ticket_id: str) -> None:
    st.subheader("AI usage for this ticket")
    st.caption("Status and SLA requests in the employee chat that named this ticket ID and found it in the "
               "ticket store. IT only; no question text is stored.")
    rows = read_usage(usage_db, "ticket_rows", ticket_id)
    if rows is None:
        return
    summary = usage_log.summarize(rows)
    if summary.calls == 0:
        st.info("No assistant requests are linked to this ticket.", icon=":material/info:")
        return
    show_usage_summary(summary, "ticket_usage")


def show_daily_rag(usage_db) -> None:
    st.subheader("Daily RAG usage")
    st.caption("General documentation requests from the employee chat, by Berlin date. Every model call counts "
               "once: routing, query rewrite, query embedding and answer, when used. Index building is "
               "listed separately and not included. No question text is stored.")
    rows = read_usage(usage_db, "rag_rows")
    if rows is None:
        return
    days = usage_log.by_date(rows)
    if not days:
        st.info("No RAG requests recorded yet.", icon=":material/info:")
        return
    overview = []
    for day, day_rows in days.items():
        summary = usage_log.summarize(day_rows)
        overview.append({"Berlin date": day, "Requests": summary.requests, "Model calls": summary.calls,
                         "Input tokens": summary.input_tokens, "Output tokens": summary.output_tokens,
                         "Cost (USD)": usage_log.cost_text(summary)})
    with st.container(key="rag_days"):
        st.dataframe(pd.DataFrame(overview), hide_index=True)

    day = st.selectbox("Berlin date", list(days), key="rag_day")
    show_usage_summary(usage_log.summarize(days[day]), "rag_usage")
    indexing = usage_log.summarize(days[day], usage_log.INDEXING)
    if indexing.calls:
        st.info(f"Index building during requests on {day}: {indexing.calls} embedding call(s), "
                f"{indexing.input_tokens} input tokens, cost {usage_log.cost_text(indexing)}. "
                "Not included in the totals above.", icon=":material/database:", )
    else:
        st.caption(f"No index building recorded on {day}.")


def show_common_errors(db) -> None:
    st.subheader("Common errors")
    st.caption("Last 30 Berlin calendar days, including today. Counts distinct saved tickets "
               "with exact Rheinbridge error codes. Codes must occur in at least two tickets. "
               "No feedback does not mean the guide worked.")
    if not db.is_file():
        st.info("No recurring error codes recorded yet.")
        return
    try:
        with TicketStore(db, read_only=True) as store:
            counts = store.common_error_counts(datetime.now(BERLIN))
    except sqlite3.Error as err:
        log.error("Common errors could not be read: %s", type(err).__name__)
        st.error(READ_ERROR)
        return
    if not counts:
        st.info("No recurring error codes recorded yet.")
        return

    rows = []
    for code, count, attempts in counts:
        try:
            guide = recommend_guide(code)
        except (OSError, ValueError, KeyError, TypeError) as err:
            log.warning("Guide could not be verified: %s", type(err).__name__)
            guide, action = None, "Guide verification unavailable"
        else:
            if guide is None:
                action = "Investigate and consider creating or approving a guide"
            elif attempts:
                action = "Review the reported guide versions"
            else:
                action = "Existing guide available"
        versions = "; ".join(f"{doc} / {section} v{version}: {n}"
                             for (doc, section, version), n in sorted(attempts.items()))
        rows.append({
            "Error code": code,
            "Tickets": count,
            "Reported still not fixed": sum(attempts.values()),
            "Feedback by guide version": versions or "-",
            "Current verified guide": (
                f"{guide.document_id} / {guide.section_id} v{guide.version}" if guide else "-"
            ),
            "Suggested next step": action,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)


def queue_button(entry, selected: str) -> None:
    st.button(entry.ticket_id, key=f"open_{entry.ticket_id}", on_click=open_ticket, args=(entry.ticket_id,),
              type="primary" if entry.ticket_id == selected else "secondary", icon=":material/open_in_new:")


def department_badge(entry) -> None:
    st.badge(DEPARTMENT_LABELS.get(entry.department, entry.department),
             color=DEPARTMENT_COLORS.get(entry.department, "gray"), icon=":material/apartment:")


def show_queue(db, selected: str) -> None:
    """Sidebar: open tickets by priority and due time, then those awaiting priority,
    optionally only one department (the order is unchanged)."""
    st.header("Open tickets")
    # The options are the labels themselves: the bound URL value is the label (?department=Sales).
    labels = [DEPARTMENT_LABELS[code] for code in (ALL_DEPARTMENTS, *DEPARTMENTS)]
    chosen = st.segmented_control("Department", labels, key="department", default=labels[0], required=True,
                                  bind="query-params") or labels[0]
    department = {label: code for code, label in DEPARTMENT_LABELS.items()}[chosen]
    department = None if department == ALL_DEPARTMENTS else department
    if not db.is_file():
        st.caption("No ticket database yet.")
        return
    try:
        with TicketStore(db, read_only=True) as store:
            rows = store.list_open_tickets()
    except sqlite3.Error as err:
        log.error("IT queue could not read the ticket database: %s", type(err).__name__)
        st.error(READ_ERROR)
        return
    now = datetime.now(BERLIN)
    queue, awaiting = build_queue(rows, now)
    queue, awaiting = filter_department(queue, department), filter_department(awaiting, department)
    st.caption(f"P1 to P4, earliest first response first. As of {now:%d.%m.%Y %H:%M} (Berlin).")
    if not queue:
        st.caption("No open tickets with a priority" + (" in this department." if department else "."))
    for entry in queue:
        with st.container(horizontal=True, vertical_alignment="center", key=f"queue_{entry.ticket_id}"):
            queue_button(entry, selected)
            st.markdown(f"**{entry.priority}** · due {entry.due_at:%d.%m. %H:%M}")
            department_badge(entry)
            if entry.overdue:
                st.badge("Overdue", color="red", icon=":material/alarm:")

    st.subheader("Awaiting priority")
    st.caption("No SLA due time until IT sets the priority (ticket_admin.py set-priority).")
    if not awaiting:
        st.caption("None" + (" in this department." if department else "."))
    for entry in awaiting:
        with st.container(horizontal=True, vertical_alignment="center", key=f"awaiting_{entry.ticket_id}"):
            queue_button(entry, selected)
            st.markdown(f"created {entry.created_at:%d.%m. %H:%M}")
            department_badge(entry)


st.set_page_config(page_title="IT ticket view (demo)", page_icon=":material/support_agent:")
if not demo_auth.is_it_signed_in():  # before any IT data is read, wherever this page is started
    st.error("IT sign-in required. Open the demo app (app/demo_app.py) and sign in as IT.", icon=":material/lock:")
    st.stop()
st.title("IT ticket view")
st.caption("Local demo for IT staff, after the demo IT sign-in. Read-only, synthetic data: "
           "run it only on this machine.")

db = configured_db()
ticket_id = st.text_input("Ticket ID", key="ticket", bind="query-params", placeholder="TKT-000001",
                          max_chars=20).strip().upper()
with st.sidebar:
    show_queue(db, ticket_id)
tickets_tab, rag_tab, errors_tab = st.tabs(["Ticket", "AI usage: daily RAG", "Common errors"])
with tickets_tab:
    if ticket_id:
        show_detail(db, ticket_id)
    else:
        st.info("Enter a ticket ID such as TKT-000001, or open one from the queue.", icon=":material/search:")
with rag_tab:
    show_daily_rag(usage_log.usage_db_for(db))
with errors_tab:
    show_common_errors(db)
