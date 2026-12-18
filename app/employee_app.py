"""Minimal Streamlit chat UI for the IT support assistant.

Each message goes to Assistant.handle_message on its own (single turn). The
chat history in session state is for display only and is never sent to the
backend. RAG, routing and the tools are used as they are.

The "New ticket" dialog previews up to 5 PNG/JPEG images (5 MiB each) from
memory and writes nothing until "Save ticket" is clicked. Then TicketStore
saves the ticket and its images in one transaction, in the file
lookup_ticket_status reads (ticket_tool.TICKET_DB). Images are never sent to a
model. "Read screenshot text" runs local RapidOCR (local_ocr.py) on the
previewed images and shows the text under each image; it changes no field and
saves nothing. "Use screenshot text" then fills only the blank title and
description with a local draft (ticket_draft.py): the exact error codes and the
displayed text, no cause and no priority. Below the OCR text the dialog shows
the approved guide (guide_lookup.py) when the text holds exactly one error code
with a verified, approved guide; it reuses the OCR result, never runs OCR again,
and shows nothing otherwise. Saving is the same either way. Under the guide,
"I tried it; still not fixed" asks which step was tried; Save stores that with
the guide ID, section and version (ticket_store guide feedback). It is cleared
when the guide shown changes. The chat is never stored with a ticket.

"Search with screenshots" (above the chat) takes up to 5 PNG/JPEG screenshots
(5 MiB each), held in memory only and never saved. "Read screenshot text" runs
local OCR and puts the text into an editable box; the employee checks and edits
it, then "Search" uses only that approved text (screenshot_search.py): an exact
error code with a verified, approved guide shows that guide locally with no
model call; otherwise the text goes straight to the existing RAG search
(Assistant.run_rag), never the images. Unreadable text is not searched, and a
RAG reply that abstains or cites no source is not shown as an answer: the panel
says no source supports one and offers a ticket draft. No diagnosis is made up.
After any result, "New screenshot search" clears the uploads (a fresh uploader key),
the OCR state and the draft text, and starts nothing. Earlier answers and their
citations stay listed read-only for the session; the chat is not touched.

"Voice search" records up to 30 seconds with the browser microphone (st.audio_input,
held in memory only) and transcribes it on this computer in English or German
(voice_search.py, a local Whisper model; the audio is never sent, saved or kept in
the session). The transcript is shown with "Search with this text" and "Record
again"; only accepting it runs the existing RAG search (Assistant.run_rag, text
only), shown with its citations, or says that no source supports an answer.
"Record again" stays available after any result; it resets the recorder and the
pending transcript only, and earlier answers stay listed with their citations.
After a voice search, "Send to IT review" previews a ticket without typing: the
accepted transcript as its description, a title from its first words, department
unknown, priority pending IT review (no priority or SLA is guessed). Only "Confirm
and send to IT" saves it (TicketStore.create_ticket, priority_pending=True, text
only, never audio); a one-time token per preview prevents a duplicate on rerun or
a second click, and the new ticket ID is shown.
Silence, an overlong or unreadable recording and a failed transcription are
reported; a blocked microphone is shown by the browser widget, and the caption
says how to allow it. A ticket is saved only through the confirmed handoff below.

An English / Deutsch selector at the top (default English, kept per session in
st.session_state.lang) sets the language of the New ticket form. All its text
comes from the shared dictionary in ui_text.py; stored values and the priority
logic are the same in both languages.

Beside the chat, a support office (support_office.py) shows one isometric room with
three people: Read screenshot, Find guide and IT. A person turns to the monitor and
types only when a real workflow event reaches their desk: local OCR has read the
screenshots, the approved-guide lookup ran on the codes read, the assistant started
a RAG search for a chat question (until its answer is back), or a ticket was saved
for IT. Each desk also says in text what happened, and users who prefer reduced
motion get a still picture. The
New ticket form opens as a drawer on the left, so the office stays in view. The
office has no timer: it is redrawn on every app run. A click in the drawer reruns
only the drawer, so a drawer action that reaches a desk reruns the app once and
reopens the drawer, and the office shows the event at once. The people's motion
is CSS inside the picture and runs in the browser. A short event stays shown as
working until the next action.

Run: venv/Scripts/streamlit.exe run app/employee_app.py
"""

import hashlib
import json
import logging
import sqlite3
import sys
import uuid
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]  # project root, so the packages import when Streamlit runs this file
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tickets import guide_lookup
from tickets import local_ocr
from tickets import screenshot_search
from tickets import voice_search
from tickets import ticket_draft
from tickets import ticket_priority_form
from tickets import ticket_tool
from app import demo_auth, support_office, tool_cards, ui_text
from usage import usage_log
from main.assistant import Assistant
from main.answer_question import NO_ANSWER, NO_ANSWER_EN
from tickets.ticket_store import (DEPARTMENTS, MAX_IMAGE_BYTES, MAX_IMAGES, MAX_STEP_CHARS, UNKNOWN_DEPARTMENT, TicketStore,
                          check_images, image_type)
from app.ui_text import t

PATH_LABELS = {
    "rag": "Documentation (RAG)",
    "ticket": "Ticket lookup",
    "priority": "Priority classification",
    "sla": "SLA deadline",
}
BACKEND_ERROR = "Sorry, something went wrong while answering. Please try again."
BLANK_INPUT_ERROR = "Please enter a question."
PENDING_OPTION = "Priorität unklar"  # saved with no priority, flagged for IT review

log = logging.getLogger(__name__)

st.set_page_config(page_title="IT support assistant", layout="wide")
# No server timer by default: a 1 s timer reran the office for every open session, and six idle
# sessions kept a CPU core busy.
# Desks follow normal app runs instead; see office_signature() and new_ticket_dialog().
OFFICE_REFRESH_SECONDS = None


def lang() -> str:
    """The session's interface language ("en" or "de")."""
    return st.session_state.get("lang") or ui_text.DEFAULT_LANGUAGE


def switch_language_in_dialog() -> None:
    """Callback of the selector inside the open dialog: the same session
    language as the selector at the top. The dialog then reruns the whole app
    once and reopens itself, so its title follows; every input is kept."""
    st.session_state.lang = st.session_state.lang_in_dialog
    st.session_state.relabel_ticket_dialog = True
    st.session_state.reopen_ticket_dialog = True


def language_selector(key: str, on_change=None) -> None:
    st.segmented_control(t("language", lang()), list(ui_text.LANGUAGES), format_func=ui_text.LANGUAGES.get,
                         key=key, required=True, on_change=on_change)


@st.cache_resource
def get_assistant() -> Assistant:
    # Both handlers only observe, and only inside usage_log.capture() / support_office.watch_rag().
    return Assistant(callbacks=[usage_log.HANDLER, support_office.RAG_HANDLER])


# This run's office slot: an st.empty owned by the main script (set in the page layout below; a fresh
# dict every run). During a chat turn the main script draws the office into it; at the end of every
# run the office fragment takes the slot over again. The main script must never write into an element
# the fragment created: then Streamlit no longer sees the turn's run as finished, and a chat_input
# with submit_mode="disable" stays locked for good.
OFFICE = {}


def draw_office() -> None:
    """Redraw the office now, during a long chat turn; the fragment's own refresh can't run then."""
    slot = OFFICE.get("slot")
    if slot is not None:
        slot.html(support_office.office_html(support_office.events(st.session_state), lang()))


def rag_search_started() -> None:
    """The assistant really started a RAG search: the guide specialist turns and types."""
    support_office.record(st.session_state, "guide", "office_rag_searching", busy=True)
    draw_office()


def rag_search_finished(reply: dict) -> None:
    """The search is over (answer or error): the guide specialist stops typing now."""
    if "error" in reply:
        support_office.record(st.session_state, "guide", "office_rag_failed", settled=True)
    else:
        support_office.record(st.session_state, "guide", "office_rag_answered", settled=True,
                              count=len(reply.get("sources") or []))
    draw_office()


def run_backend(call) -> dict:
    """Run one assistant request (call() returns its reply); on failure return an
    error entry without any details. Its model calls go to the IT-only AI usage log
    (no question or answer text); saving it never changes the reply, and nothing of
    it is shown here."""
    started_at = usage_log.now_berlin()
    with usage_log.capture() as recorder, support_office.watch_rag(rag_search_started) as rag:
        try:
            reply = call()
        except Exception as err:  # noqa: BLE001 - shown to the user as a short error only
            # Log only the exception type: provider messages can echo parts of an API key.
            log.error("assistant request failed: %s", type(err).__name__)
            reply = {"error": BACKEND_ERROR}
    usage_log.save_safely(usage_log.usage_db_for(ticket_tool.TICKET_DB), started_at, reply, recorder)
    if rag.started:  # other routes (ticket status, priority, SLA) leave the office as it is
        rag_search_finished(reply)
    return reply


def ask_backend(message: str) -> dict:
    """One chat turn through the router (only the new message, no history)."""
    return run_backend(lambda: get_assistant().handle_message(message))


def search_documentation(text: str) -> dict:
    """Screenshot search: the approved text straight to the RAG search (no routing), text only.
    Retrieval uses the text unchanged; the answer step gets it as quoted screen text with
    a question in the UI language (screenshot_search.answer_question)."""
    question = screenshot_search.answer_question(text, lang())
    return run_backend(lambda: {"path": "rag", **get_assistant().run_rag(text, question=question)})


MARKDOWN_SPECIAL = str.maketrans({c: "\\" + c for c in "\\`*_[]<>#|~$"})


def plain(text: str) -> str:
    """Stored or tool text shown as literal text in st.markdown."""
    return str(text).translate(MARKDOWN_SPECIAL)


def render_card(card: tool_cards.Card) -> None:
    """One readable card for the employee: a title, label/value rows and a note; never raw JSON."""
    with st.container(border=True):
        st.markdown(f"**{plain(card.title)}**")
        if card.rows:
            st.markdown("  \n".join(f"{plain(label)}: **{plain(value)}**" for label, value in card.rows))
        if card.note:
            st.markdown(plain(card.note))


def render_tool_result(call: dict) -> None:
    """Raw tool call and result: IT diagnostics only (see render_assistant)."""
    with st.container(border=True):
        st.caption(f"Tool: {call['name']}")
        st.markdown("**Arguments**")
        st.json(call["args"])
        st.markdown("**Result**")
        try:
            st.json(json.loads(call["result"]))
        except (TypeError, ValueError):
            st.code(str(call["result"]), language=None)


def priority_needs_clarification(reply: dict) -> bool:
    """True if the priority path's last classification asked for more details."""
    if reply.get("path") != "priority":
        return False
    results = [call["result"] for call in reply.get("tool_calls", []) if call["name"] == "classify_ticket_priority"]
    if not results:
        return False
    try:
        return json.loads(results[-1]).get("status") == "needs_clarification"
    except (TypeError, ValueError, AttributeError):
        return False


def start_pending_ticket(source_message: str) -> None:
    """Button callback: a fresh New ticket form with "Priorität unklar" chosen
    and, if the description is empty, the chat message as its description.
    Nothing is saved here; only Save ticket in the dialog saves."""
    for key in ("new_ticket_id", "new_ticket_pending", "ocr_results", "draft_notice", *GUIDE_FEEDBACK_KEYS):
        st.session_state.pop(key, None)
    st.session_state.ticket_priority = PENDING_OPTION
    if source_message and not (st.session_state.get("ticket_description") or "").strip():
        st.session_state.ticket_description = source_message[:4000]


def is_rag_abstention(reply: dict) -> bool:
    """The RAG answer is the assistant's fixed "the documents don't say" sentence (EN or DE)."""
    answer = reply.get("answer") or ""
    return reply.get("path") == "rag" and (NO_ANSWER in answer or NO_ANSWER_EN in answer)


def reset_new_ticket_form() -> None:
    """A fresh, empty New ticket form; the IT desk keeps its ticket."""
    for key in ("new_ticket_id", "new_ticket_pending", "new_ticket_result", "ocr_results", "draft_notice",
                "new_ticket_feedback", "office_guide_pending"):
        st.session_state.pop(key, None)
    support_office.reset(st.session_state, "screenshot", "guide")
    clear_guide_feedback()


def start_abstention_ticket(source_message: str) -> None:
    """Button callback after a RAG abstention: a fresh New ticket draft with the question as its
    description. Only a draft: nothing is saved here; only Save ticket in the dialog saves."""
    reset_new_ticket_form()
    st.session_state.ticket_description = source_message[:4000]


def render_assistant(reply: dict, key: str, source_message: str = "") -> None:
    if "error" in reply:
        st.error(reply["error"])
        return
    path = reply["path"]
    st.badge(f"Path: {PATH_LABELS.get(path, path)}", icon=":material/alt_route:")
    cards = tool_cards.cards(reply.get("tool_calls", []), lang())
    if not tool_cards.card_is_the_answer(path, cards):  # the localized card replaces the model's duplicate
        st.markdown(reply["answer"])
    if reply.get("sources"):
        st.markdown("**Sources**")
        st.markdown("\n".join(f"- {source}" for source in reply["sources"]))
    for card in cards:
        render_card(card)
    if reply.get("tool_calls") and demo_auth.is_it_signed_in():  # raw diagnostics: signed-in IT only
        with st.expander(t("diagnostics_it", lang()), icon=":material/lock:"):
            for call in reply["tool_calls"]:
                render_tool_result(call)
    if priority_needs_clarification(reply):
        if st.button(f"Create ticket with “{PENDING_OPTION}”", key=f"pending_ticket_{key}",
                     icon=":material/pending_actions:", on_click=start_pending_ticket, args=(source_message,),
                     help="Opens New ticket with no priority; IT reviews it and sets the priority."):
            new_ticket_dialog()
    elif is_rag_abstention(reply):
        st.caption(t("abstain_hint", lang()))
        if st.button(t("new_ticket", lang()), key=f"abstain_ticket_{key}", icon=":material/add:",
                     on_click=start_abstention_ticket, args=(source_message,)):
            new_ticket_dialog()


def save_ticket(title: str, description: str, priority: str, images: list[tuple[str, bytes]],
                feedback: dict | None = None, department: str = UNKNOWN_DEPARTMENT) -> str:
    """Save one ticket, its images and any guide feedback (one transaction) in the
    SQLite file that lookup_ticket_status reads. The first and only disk write of
    the dialog. PENDING_OPTION saves the ticket with no priority, flagged for IT review."""
    with TicketStore(ticket_tool.TICKET_DB) as store:
        if priority == PENDING_OPTION:
            return store.create_ticket(title, description, None, images=images, priority_pending=True,
                                       guide_feedback=feedback, department=department)
        return store.create_ticket(title, description, priority, images=images, guide_feedback=feedback,
                                   department=department)


def record_ticket_for_it(ticket_id: str, priority: str, feedback: dict | None) -> None:
    """The saved ticket reached IT: the IT desk's event."""
    pending = priority == PENDING_OPTION
    status = {(False, False): "office_ticket_priority", (True, False): "office_ticket_pending",
              (False, True): "office_ticket_tried", (True, True): "office_ticket_pending_tried"}
    values = {"ticket_id": ticket_id} if pending else {"ticket_id": ticket_id, "priority": priority}
    support_office.record(st.session_state, "it", status[(pending, feedback is not None)], **values)


@st.fragment(run_every=OFFICE_REFRESH_SECONDS)
def show_support_office() -> None:
    """The office beside the chat, drawn at the end of every app run (no timer unless
    OFFICE_REFRESH_SECONDS is set); the HTML only changes when an event does."""
    st.html(support_office.office_html(support_office.events(st.session_state), lang()))


def image_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_screenshot_text(images: list[tuple[str, bytes]]) -> None:
    """Local OCR (RapidOCR) on each image; results go to session state only.
    No field changes, nothing is saved, and nothing leaves this machine."""
    results = st.session_state.setdefault("ocr_results", {})
    for _, data in images:
        try:
            results[image_digest(data)] = local_ocr.read_text(data)
        except Exception as err:  # noqa: BLE001 - shown as a short error under the image
            log.error("local OCR failed: %s", type(err).__name__)
            results[image_digest(data)] = None
    read = [results[image_digest(data)] for _, data in images]
    office = st.session_state
    support_office.reset(office, "guide")  # a new reading: the guide desk waits for its lookup
    if any(lines is None for lines in read):
        support_office.record(office, "screenshot", "office_read_failed")
        return
    codes = ticket_draft.error_codes(line.text for lines in read for line in lines)
    if codes:
        support_office.record(office, "screenshot", "office_read_codes", count=len(images), codes=", ".join(codes))
        st.session_state.office_guide_pending = True  # the lookup on these codes is the guide desk's event
    else:
        support_office.record(office, "screenshot", "office_read_no_code", count=len(images))


def preview_images(images: list[tuple[str, bytes]]) -> list[tuple[str, list[str]]]:
    """Each image, with its locally read text underneath once OCR has run.
    Returns (image name, text lines) for every image whose text is displayed."""
    results = st.session_state.get("ocr_results", {})
    displayed = []
    for number, (name, data) in enumerate(images, start=1):
        with st.container(border=True, key=f"image_preview_{number}"):
            st.image(data, width=320, caption=name, alt=t("image_alt", lang(), name=name))
            digest = image_digest(data)
            if digest not in results:
                continue
            lines = results[digest]
            if lines is None:
                st.error(t("ocr_error", lang()))
            elif lines:
                st.caption(t("text_read_caption", lang()))
                st.code("\n".join(line.text for line in lines), language=None, wrap_lines=True)
                displayed.append((name, [line.text for line in lines]))
            else:
                st.info(t("no_text_found", lang()), icon=":material/visibility_off:")
    return displayed


@st.cache_data(ttl="10m", max_entries=64, show_spinner=False)
def approved_guide(codes: tuple[str, ...]) -> guide_lookup.Guide | None:
    """The verified, approved guide for exactly one code (guide_lookup), else None.
    A lookup error also gives None: it must never block ticket creation."""
    try:
        return guide_lookup.guide_for_codes(codes)
    except Exception as err:  # noqa: BLE001 - logged; the dialog simply shows no guide
        log.error("guide lookup failed: %s", type(err).__name__)
        return None


GUIDE_FEEDBACK_KEYS = ("guide_tried", "guide_step", "guide_feedback_for")


def clear_guide_feedback() -> None:
    for key in GUIDE_FEEDBACK_KEYS:
        st.session_state.pop(key, None)


def show_approved_guide(displayed: list[tuple[str, list[str]]]) -> guide_lookup.Guide | None:
    """Below the OCR text: the approved guide for the one exact code in the text
    already shown (no second OCR), with "I tried it; still not fixed" and the step
    tried. Nothing is shown for no code, an unknown or unapproved code, or
    conflicting codes. The feedback belongs to one guide: if the guide shown
    changes or goes away, it is cleared. Returns the guide shown, or None."""
    codes = ticket_draft.error_codes(line for _, lines in displayed for line in lines)
    guide = approved_guide(codes) if codes else None
    shown = None if guide is None else (guide.code, guide.document_id, guide.section_id, guide.version)
    if codes and st.session_state.pop("office_guide_pending", False):
        if guide is None:
            support_office.record(st.session_state, "guide", "office_guide_none", codes=", ".join(codes))
        else:
            support_office.record(st.session_state, "guide", "office_guide_found", section=guide.section_id,
                                  version=guide.version, code=guide.code)
    if st.session_state.get("guide_feedback_for") != shown:
        clear_guide_feedback()  # before the widgets are drawn in this run
        st.session_state.guide_feedback_for = shown
    if guide is None:
        return None
    with st.container(border=True, key="approved_guide"):
        st.markdown(f"**{t('guide_header', lang(), code=guide.code)}**")
        st.markdown(guide.text)
        st.caption(t("guide_source", lang(), document=guide.document_id, title=guide.title, path=guide.path,
                     section=guide.heading, version=guide.version))
        if st.checkbox(t("guide_tried", lang()), key="guide_tried"):
            st.text_area(t("guide_step", lang()), key="guide_step", max_chars=MAX_STEP_CHARS, height=80)
    return guide


def guide_feedback(guide: guide_lookup.Guide | None) -> dict | None:
    """The confirmed attempt for the guide shown now, or None if not confirmed.
    attempted_step is "" when the box is ticked but no step is written."""
    if guide is None or not st.session_state.get("guide_tried"):
        return None
    return {"guide_id": guide.document_id, "section_id": guide.section_id, "version": guide.version,
            "error_code": guide.code, "attempted_step": str(st.session_state.get("guide_step") or "").strip()}


DRAFT_FIELDS = (("ticket_title", "title"), ("ticket_description", "description"))


def use_draft(draft: ticket_draft.Draft) -> None:
    """Button callback (runs before the widgets are drawn): put the draft into
    blank fields only. Text the user typed is kept; priority is never set."""
    filled, kept = [], []
    for key, field in DRAFT_FIELDS:
        if str(st.session_state.get(key) or "").strip():
            kept.append(field)
        else:
            st.session_state[key] = getattr(draft, field)
            filled.append(field)
    st.session_state.draft_notice = {"filled": filled, "kept": kept}  # worded when shown


def draft_notice_text(notice: dict) -> str:
    def fields(names):
        return t("and", lang()).join(t(f"field_{name}", lang()) for name in names)
    parts = [t("draft_filled", lang(), fields=fields(notice["filled"])) if notice["filled"] else "",
             t("draft_kept", lang(), fields=fields(notice["kept"])) if notice["kept"] else "",
             t("draft_check", lang())]
    return " ".join(part for part in parts if part)


def image_problem_texts(images: list[tuple[str, bytes]]) -> list[str]:
    """The same checks as ticket_store.check_images, worded in the session language."""
    problems = []
    if len(images) > MAX_IMAGES:
        problems.append(t("image_too_many", lang(), max=MAX_IMAGES, count=len(images)))
    for name, data in images:
        if len(data) > MAX_IMAGE_BYTES:
            problems.append(t("image_too_large", lang(), name=name))
        elif image_type(data) is None:
            problems.append(t("image_not_image", lang(), name=name))
    return problems


def priority_questions() -> dict:
    """The policy questions in plain language. Returns widget key -> answer (None if unanswered)."""
    # The options are the stable English answer labels; only their display is translated.
    current = lang()  # bound now: Streamlit may call format_func outside this run

    def show(answer):
        return ui_text.translate_answer(answer, current)

    def label(q):
        return t(f"{q.key}_label", lang())

    def help_text(q):
        return t(f"{q.key}_help", lang()) or None

    st.markdown(f"**{t('priority_header', lang())}**")
    st.caption(t("priority_caption", lang()))
    answers = {}
    for q in ticket_priority_form.QUESTIONS:
        if not q.special:
            answers[q.key] = st.radio(label(q), q.labels, index=None, key=q.key, format_func=show,
                                      help=help_text(q))
    with st.container(border=True, key="special_situations"):
        st.markdown(f"**{t('special_header', lang())}**")
        for q in ticket_priority_form.QUESTIONS:
            if q.special:
                answers[q.key] = st.segmented_control(label(q), q.labels, key=q.key, format_func=show,
                                                      help=help_text(q))
    return answers


def office_signature() -> str:
    """The office's events as text, to see whether a run reached a desk."""
    return json.dumps(support_office.events(st.session_state), sort_keys=True, default=str)


def ticket_drawer() -> None:
    """The drawer's content. A click in it reruns only the drawer, which can't redraw the office
    beside the chat. So when this run reached a desk (screenshot read, guide lookup, ticket saved),
    rerun the whole app once and reopen the drawer, with every input kept (as after a language switch)."""
    before = office_signature()
    ticket_dialog_body()
    if office_signature() != before:
        st.session_state.reopen_ticket_dialog = True
        st.rerun()


def new_ticket_dialog() -> None:
    """Open the New ticket dialog, titled in the session language."""
    # A drawer on the left, so the support office beside the chat stays in view.
    st.dialog(t("new_ticket", lang()), width="medium", position="left")(ticket_drawer)()


def read_search_text(images: list[tuple[str, bytes]]) -> None:
    """Local OCR for the screenshot search. The text goes into the editable search box
    (set before the box is drawn in this run); nothing is saved and nothing is sent."""
    screens, failed = [], 0
    for _, data in images:
        try:
            screens.append([line.text for line in local_ocr.read_text(data)])
        except Exception as err:  # noqa: BLE001 - counted and shown as a short error
            log.error("local OCR failed: %s", type(err).__name__)
            failed += 1
    text = screenshot_search.ocr_text(screens)
    st.session_state.search_text = text
    st.session_state.search_ocr = {"failed": failed, "empty": not text}
    archive_search_result()


KEPT_SEARCH_ACTIONS = ("guide", "search", "no_support")  # answers worth keeping, with their citations


def archive_search_result() -> None:
    """Move the current result to this session's read-only history (answers only; an
    empty, unreadable or failed search is just dropped)."""
    result = st.session_state.pop("search_result", None)
    if result and result["action"] in KEPT_SEARCH_ACTIONS:
        st.session_state.setdefault("search_history", []).append(result)


def search_images_key() -> str:
    """The uploader's key for this search round: a new round gives an empty uploader."""
    return f"search_images_{st.session_state.get('search_round', 0)}"


def reset_screenshot_search() -> None:
    """Callback of "New screenshot search": clear uploads, OCR and draft text only.
    Keeps earlier answers (history) and the chat; never starts a search."""
    archive_search_result()
    st.session_state.search_round = st.session_state.get("search_round", 0) + 1
    st.session_state.search_text = ""
    st.session_state.pop("search_ocr", None)


def run_screenshot_search(text: str) -> None:
    """Search with the approved text only: the approved guide for an exact code (local,
    no model), else the RAG search. An unsupported answer is never shown as one."""
    archive_search_result()  # a second Search keeps the earlier answer
    plan = screenshot_search.plan(text, approved_guide)
    result = {"action": plan.action, "text": plan.text}
    if plan.action == "guide":
        result["guide"] = plan.guide
    elif plan.action == "search":
        reply = search_documentation(plan.text)
        if "error" in reply:
            result["action"] = "error"
        elif screenshot_search.supported(reply):
            result["reply"] = reply
        else:
            result["action"] = "no_support"
    st.session_state.search_result = result


def show_search_result(result: dict, past: int | None = None) -> None:
    """One search result. past: its number in the session history, shown read-only
    (own container keys, no ticket button); None for the current result."""
    action = result["action"]

    def key(name):
        return f"search_{name}" if past is None else f"search_past_{past}_{name}"
    if action == "empty":
        st.warning(t("shot_empty", lang()), icon=":material/edit:")
    elif action == "unreadable":
        st.warning(t("shot_unreadable", lang()), icon=":material/visibility_off:")
    elif action == "error":
        st.error(t("shot_error", lang()))
    elif action == "guide":
        guide = result["guide"]
        with st.container(border=True, key=key("guide")):
            st.markdown(f"**{t('guide_header', lang(), code=guide.code)}**")
            st.markdown(guide.text)
            st.caption(t("guide_source", lang(), document=guide.document_id, title=guide.title, path=guide.path,
                         section=guide.heading, version=guide.version))
            st.caption(t("shot_guide_local", lang()))
    elif action == "search":
        reply = result["reply"]
        with st.container(border=True, key=key("answer")):
            st.badge(f"Path: {PATH_LABELS['rag']}", icon=":material/alt_route:")
            st.markdown(reply["answer"])
            st.markdown(f"**{t('shot_sources', lang())}**")
            st.markdown("\n".join(f"- {plain(source)}" for source in reply["sources"]))
            st.caption(t("shot_searched", lang()))
            st.code(result["text"], language=None, wrap_lines=True)
    elif action == "no_support":
        with st.container(border=True, key=key("no_support")):
            st.info(t("shot_no_support", lang()), icon=":material/help:")
            st.caption(t("shot_searched", lang()))
            st.code(result["text"], language=None, wrap_lines=True)
            if past is None and st.button(t("new_ticket", lang()), key="search_ticket", icon=":material/add:",
                                          on_click=start_abstention_ticket, args=(result["text"],)):
                new_ticket_dialog()


def screenshot_search_panel() -> None:
    """Screenshot search in the chat: up to MAX_IMAGES screenshots, read locally, text
    checked and edited by the employee, then searched. Images stay in memory only."""
    with st.expander(t("shot_search", lang()), icon=":material/image_search:"):
        with st.container(key="screenshot_search"):
            history = st.session_state.get("search_history", [])
            if history:
                with st.container(key="search_history"):
                    st.caption(t("shot_history", lang()))
                    for number, past in enumerate(history, start=1):
                        st.markdown(f"**{t('shot_history_item', lang(), number=number)}**")
                        show_search_result(past, past=number)
            st.caption(t("shot_caption", lang(), max=MAX_IMAGES))
            uploads = st.file_uploader(
                t("shot_images_label", lang()), type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                key=search_images_key(), max_upload_size=MAX_IMAGE_BYTES // (1024 * 1024),
            ) or []
            images = [(upload.name, upload.getvalue()) for upload in uploads]  # in memory only, never saved
            if not images:
                st.session_state.pop("search_ocr", None)
            if check_images(images):
                st.error(t("images_rejected", lang(), problems="; ".join(image_problem_texts(images))))
            elif images:
                with st.container(horizontal=True, key="search_previews"):
                    for name, data in images:
                        st.image(data, width=160, caption=name, alt=t("shot_image_alt", lang(), name=name))
                if st.button(t("read_text", lang()), key="search_read_text", icon=":material/document_scanner:"):
                    with st.spinner(t("reading_text", lang())):
                        read_search_text(images)
            ocr = st.session_state.get("search_ocr")
            if ocr and ocr["failed"]:
                st.error(t("shot_ocr_failed", lang(), count=ocr["failed"]))
            if ocr and ocr["empty"]:
                st.info(t("shot_no_text", lang()), icon=":material/visibility_off:")
            st.text_area(t("shot_text_label", lang()), key="search_text",
                         max_chars=screenshot_search.MAX_SEARCH_CHARS, height=120)
            if st.button(t("shot_search_button", lang()), key="search_screenshot_text", type="primary",
                         icon=":material/search:"):
                with st.spinner(t("shot_searching", lang())):
                    run_screenshot_search(st.session_state.get("search_text") or "")
            result = st.session_state.get("search_result")
            if result:
                show_search_result(result)
                st.button(t("shot_new_search", lang()), key="new_screenshot_search", icon=":material/restart_alt:",
                          on_click=reset_screenshot_search)  # resets only; the next search needs a click


@st.cache_resource(show_spinner=False)
def voice_transcriber() -> voice_search.Transcriber:
    """The local speech-to-text model, loaded on the first transcription (never at page load)."""
    return voice_search.Transcriber(voice_search.voice_model())


VOICE_LANGUAGE_LABELS = {"en": "English", "de": "Deutsch"}
VOICE_STATUS_MESSAGES = {"silence": ("warning", "voice_silence"), "too_long": ("warning", "voice_too_long"),
                         "invalid": ("error", "voice_invalid"), "no_model": ("error", "voice_no_model"),
                         "error": ("error", "voice_error")}


def voice_audio_key() -> str:
    """The recorder's key for this round: "Record again" gives an empty recorder."""
    return f"voice_audio_{st.session_state.get('voice_round', 0)}"


def archive_voice_result() -> None:
    """Move the current voice result to this session's history (answers, no-source results
    and anything sent to IT; a failed search is just dropped). Each kept result keeps its
    own "Send to IT review" button; an open ticket preview moves with it, unsaved."""
    result = st.session_state.pop("voice_result", None)
    if result and (result["action"] in ("answer", "no_support") or result.get("ticket_id")):
        st.session_state.setdefault("voice_history", []).append(result)


def find_voice_result(result_id: str | None) -> dict | None:
    """The current or an earlier voice result with this id (None: the current result)."""
    current = st.session_state.get("voice_result")
    if result_id is None:
        return current
    for result in [current, *st.session_state.get("voice_history", [])]:
        if result and result.get("id") == result_id:
            return result
    return None


VOICE_TITLE_CHARS = 80


def voice_ticket_title(text: str) -> str:
    """"Voice request: <first words>", cut at a word boundary."""
    words, title = text.split(), ""
    for word in words:
        if len(title) + len(word) + 1 > VOICE_TITLE_CHARS:
            title += " …"
            break
        title = f"{title} {word}".strip()
    return t("voice_ticket_title", lang(), words=title)


def start_voice_ticket(result_id: str | None = None) -> None:
    """Callback of "Send to IT review" (current or earlier result): a preview only; nothing
    is saved. One preview at a time."""
    result = find_voice_result(result_id)
    if not result or result.get("ticket_id"):
        return
    st.session_state.voice_ticket_draft = {"title": voice_ticket_title(result["text"]), "description": result["text"],
                                           "token": uuid.uuid4().hex, "result_id": result.get("id")}
    st.session_state.pop("voice_ticket_error", None)


def cancel_voice_ticket() -> None:
    for name in ("voice_ticket_draft", "voice_ticket_error"):
        st.session_state.pop(name, None)


def confirm_voice_ticket() -> None:
    """Callback of "Confirm and send to IT": the one save. Text only, priority pending IT
    review, department unknown. A preview's token is saved at most once."""
    draft = st.session_state.pop("voice_ticket_draft", None)
    result = find_voice_result(draft.get("result_id")) if draft else None
    if not draft or not result or result.get("ticket_id"):
        return
    saved = st.session_state.setdefault("voice_ticket_tokens", {})
    ticket_id = saved.get(draft["token"])
    if ticket_id is None:
        try:
            ticket_id = save_ticket(draft["title"], draft["description"], PENDING_OPTION, images=[])
        except Exception as err:  # noqa: BLE001 - shown as a short error; the preview stays open
            log.error("voice ticket could not be saved: %s", type(err).__name__)
            st.session_state.voice_ticket_draft = draft
            st.session_state.voice_ticket_error = True
            return
        saved[draft["token"]] = ticket_id
        record_ticket_for_it(ticket_id, PENDING_OPTION, None)
    result["ticket_id"] = ticket_id
    st.session_state.pop("voice_ticket_error", None)


def voice_ticket_section(result: dict, key: str = "voice") -> None:
    """The no-typing handoff for one voice result: button, preview, confirmation. key:
    "voice" for the current result, "voice_past_<n>" for an earlier one (its own widgets)."""
    if result.get("ticket_id"):
        if key == "voice":  # an earlier result shows "Sent to IT as ..." above its answer
            st.success(t("voice_ticket_saved", lang(), ticket_id=result["ticket_id"]), icon=":material/check_circle:")
        return
    draft = st.session_state.get("voice_ticket_draft")
    if not draft or draft.get("result_id") != result.get("id"):
        st.button(t("voice_ticket_button", lang()), key=f"{key}_ticket", icon=":material/assignment_ind:",
                  on_click=start_voice_ticket, args=(result.get("id"),))
        return
    with st.container(border=True, key=f"{key}_ticket_preview"):
        st.markdown(f"**{t('voice_ticket_preview', lang())}**")
        st.markdown(f"**{t('title', lang())}:** {plain(draft['title'])}  \n"
                    f"**{t('department', lang())}:** {ui_text.department_label(UNKNOWN_DEPARTMENT, lang())}  \n"
                    f"**{t('voice_ticket_priority', lang())}:** {t('voice_ticket_pending', lang())}")
        st.markdown(f"**{t('description', lang())}:**")
        st.code(draft["description"], language=None, wrap_lines=True)
        st.caption(t("voice_ticket_note", lang()))
        if st.session_state.get("voice_ticket_error"):
            st.error(t("voice_ticket_error", lang()))
        with st.container(horizontal=True):
            st.button(t("voice_ticket_confirm", lang()), key=f"{key}_ticket_confirm", type="primary",
                      icon=":material/send:", on_click=confirm_voice_ticket)
            st.button(t("voice_ticket_cancel", lang()), key=f"{key}_ticket_cancel", on_click=cancel_voice_ticket)


def record_voice_again() -> None:
    """Callback of "Record again": a fresh recorder and no pending transcript. Earlier
    answers stay (history) and the chat is untouched; nothing is transcribed or searched."""
    archive_voice_result()
    st.session_state.voice_round = st.session_state.get("voice_round", 0) + 1
    for name in ("voice_transcript", "voice_digest"):
        st.session_state.pop(name, None)


def transcribe_voice(data: bytes, language: str) -> None:
    """Transcribe a new recording once (per spoken language). Only a hash of the audio
    and the transcript go into session state, never the audio itself."""
    digest = f"{image_digest(data)}:{language}"
    if st.session_state.get("voice_digest") == digest:
        return
    with st.spinner(t("voice_transcribing", lang())):
        transcript = voice_search.transcribe_recording(data, language, voice_transcriber)
    st.session_state.voice_digest = digest
    st.session_state.voice_transcript = {"status": transcript.status, "text": transcript.text}
    archive_voice_result()  # a new recording keeps the earlier answer


def run_voice_search(text: str) -> None:
    """The accepted transcript to the existing RAG search (text only, no routing, no tickets).
    Retrieval uses the transcript unchanged; the answer step gets it as a quoted question
    that only matching excerpts may answer (voice_search.answer_question)."""
    archive_voice_result()  # searching again keeps the earlier answer
    question = voice_search.answer_question(text, lang())
    reply = run_backend(lambda: {"path": "rag", **get_assistant().run_rag(text, question=question)})
    if "error" in reply:
        result = {"action": "error", "text": text}
    elif screenshot_search.supported(reply):
        result = {"action": "answer", "text": text, "reply": reply}
    else:
        result = {"action": "no_support", "text": text}
    result["id"] = uuid.uuid4().hex  # ties a ticket preview to this result, also in the history
    st.session_state.voice_result = result


def show_voice_result(result: dict, past: int | None = None) -> None:
    """One voice search result. past: its number in the session history (read-only, own
    container keys); None for the current result."""
    key = "voice" if past is None else f"voice_past_{past}"
    if past is not None and result.get("ticket_id"):
        st.caption(t("voice_ticket_sent", lang(), ticket_id=result["ticket_id"]))
    if result["action"] == "error":
        if past is None:
            st.error(t("voice_search_error", lang()))
        return
    if result["action"] == "answer":
        reply = result["reply"]
        with st.container(border=True, key=f"{key}_answer"):
            st.badge(f"Path: {PATH_LABELS['rag']}", icon=":material/alt_route:")
            st.markdown(reply["answer"])
            st.markdown(f"**{t('shot_sources', lang())}**")
            st.markdown("\n".join(f"- {plain(source)}" for source in reply["sources"]))
            st.caption(t("voice_searched", lang()))
            st.code(result["text"], language=None, wrap_lines=True)
    else:
        with st.container(border=True, key=f"{key}_no_support"):
            st.info(t("voice_no_support", lang()), icon=":material/help:")
            st.caption(t("voice_searched", lang()))
            st.code(result["text"], language=None, wrap_lines=True)


# The pinned "New voice" bar stays in view while the panel scrolls (a long answer otherwise
# pushes every recording control above the window). Sticky must sit on the bar's layout
# wrapper (the direct child of the panel container); the bar itself is exactly as tall.
VOICE_NEW_CSS = ("<style>.st-key-voice_search > div:has(> .st-key-voice_new_bar){position:sticky;"
                 "top:3.75rem;z-index:3;background:#FFFFFF;padding:0.25rem 0;}</style>")


def voice_processing_pending() -> bool:
    """True when this run will transcribe a new recording or run an accepted search
    (both widget values are known before the widgets are drawn)."""
    if st.session_state.get("voice_accept"):
        return True
    audio = st.session_state.get(voice_audio_key())
    if audio is None:
        return False
    language = st.session_state.get("voice_language", lang())
    return st.session_state.get("voice_digest") != f"{image_digest(audio.getvalue())}:{language}"


def voice_search_panel() -> None:
    """Voice search: record up to MAX_SECONDS, transcribe locally, accept or record again,
    then search the documentation with the accepted text only."""
    with st.expander(t("voice_search", lang()), icon=":material/mic:"):
        with st.container(key="voice_search"):
            if st.session_state.get("voice_language_for") != lang():  # follow a UI language switch
                st.session_state.voice_language = lang()
                st.session_state.voice_language_for = lang()
            # "New voice": always first in the panel, outside the answer and ticket branches.
            # Disabled while this run transcribes or searches; the enabled button replaces it
            # in the same slot at the end of the run.
            st.html(VOICE_NEW_CSS)
            with st.container(key="voice_new_bar"):
                new_voice = st.empty()
            if voice_processing_pending():
                new_voice.button(t("voice_new", lang()), key="voice_new_busy", icon=":material/mic:", disabled=True)
            history = st.session_state.get("voice_history", [])
            if history:
                with st.container(key="voice_history"):
                    st.caption(t("shot_history", lang()))
                    for number, past in enumerate(history, start=1):
                        st.markdown(f"**{t('shot_history_item', lang(), number=number)}**")
                        show_voice_result(past, past=number)
                        voice_ticket_section(past, key=f"voice_past_{number}")
            st.caption(t("voice_caption", lang(), max=voice_search.MAX_SECONDS))
            language = st.radio(t("voice_language", lang()), list(VOICE_LANGUAGE_LABELS), horizontal=True,
                                key="voice_language", format_func=VOICE_LANGUAGE_LABELS.get)
            audio = st.audio_input(t("voice_record", lang()), key=voice_audio_key(),
                                   sample_rate=voice_search.SAMPLE_RATE)
            if audio is None:  # nothing recorded yet, or the recording was removed
                for name in ("voice_transcript", "voice_digest"):
                    st.session_state.pop(name, None)
            else:
                transcribe_voice(audio.getvalue(), language)  # in memory; the bytes are not kept
            transcript = st.session_state.get("voice_transcript")
            if transcript and transcript["status"] == "ok":
                with st.container(border=True, key="voice_transcript"):
                    st.markdown(f"**{t('voice_transcript', lang())}**")
                    st.markdown(plain(transcript["text"]))
            elif transcript:
                kind, message = VOICE_STATUS_MESSAGES[transcript["status"]]
                getattr(st, kind)(t(message, lang(), max=voice_search.MAX_SECONDS))
            if transcript or st.session_state.get("voice_result"):
                # Record again stays available after a transcript, a problem, an answer,
                # a no-source result or a failed search.
                with st.container(horizontal=True, key="voice_actions"):
                    if transcript and transcript["status"] == "ok" and st.button(
                            t("voice_accept", lang()), key="voice_accept", type="primary",
                            icon=":material/search:"):
                        with st.spinner(t("voice_searching", lang())):
                            run_voice_search(transcript["text"])
                    st.button(t("voice_again", lang()), key="voice_again", icon=":material/mic:",
                              on_click=record_voice_again)
            result = st.session_state.get("voice_result")
            if result:
                show_voice_result(result)
                voice_ticket_section(result)
            new_voice.button(t("voice_new", lang()), key="voice_new", icon=":material/mic:",
                             on_click=record_voice_again, help=t("voice_new_help", lang()))


def ticket_dialog_body() -> None:
    if st.session_state.pop("relabel_ticket_dialog", False):
        st.rerun()  # whole app: the dialog reopens with its title in the new language
    st.session_state.lang_in_dialog = lang()
    language_selector("lang_in_dialog", on_change=switch_language_in_dialog)

    ticket_id = st.session_state.get("new_ticket_id")
    if ticket_id:
        st.success(t("saved", lang(), ticket_id=ticket_id), icon=":material/check_circle:")
        result = st.session_state.get("new_ticket_result") or {}
        if st.session_state.get("new_ticket_pending"):
            st.info(t("pending_saved", lang()), icon=":material/pending_actions:")
            st.caption(ui_text.pending_reason(result, lang()))
        elif result.get("priority"):
            st.info(t("priority_set", lang(), priority=result["priority"], rule=result["rule_id"]),
                    icon=":material/flag:")
        saved_feedback = st.session_state.get("new_ticket_feedback")
        if saved_feedback:
            st.info(t("guide_feedback_saved", lang(), section=saved_feedback["section_id"],
                      version=saved_feedback["version"]), icon=":material/history:")
        st.caption(t("saved_department", lang(), department=ui_text.department_label(
            st.session_state.get("new_ticket_department") or UNKNOWN_DEPARTMENT, lang())))
        st.caption(t("use_id", lang()))
        return

    # No st.form here: the image preview needs a rerun before saving. Each
    # change reruns only this dialog; nothing is written until Save ticket.
    title = st.text_input(t("title", lang()), key="ticket_title", max_chars=200)
    description = st.text_area(t("description", lang()), key="ticket_description", max_chars=4000)
    current = lang()  # bound now: Streamlit may call format_func outside this run
    department = st.segmented_control(
        t("department", lang()), DEPARTMENTS, key="ticket_department", default=UNKNOWN_DEPARTMENT, required=True,
        format_func=lambda code: ui_text.department_label(code, current), help=t("department_help", lang()),
    ) or UNKNOWN_DEPARTMENT  # chosen by the employee only; never inferred
    answers = priority_questions()
    uploads = st.file_uploader(
        t("images_label", lang()), type=["png", "jpg", "jpeg"], accept_multiple_files=True,
        key="ticket_images", max_upload_size=MAX_IMAGE_BYTES // (1024 * 1024),
    ) or []
    st.caption(t("images_caption", lang(), max=MAX_IMAGES))

    images = [(upload.name, upload.getvalue()) for upload in uploads]  # held in memory only
    image_problems = check_images(images)
    guide = None
    if image_problems:
        st.error(t("images_rejected", lang(), problems="; ".join(image_problem_texts(images))))
    elif images:
        if st.button(t("read_text", lang()), key="read_screenshot_text", icon=":material/document_scanner:"):
            with st.spinner(t("reading_text", lang())):
                read_screenshot_text(images)
        displayed = preview_images(images)
        guide = show_approved_guide(displayed)
        draft = ticket_draft.build_draft(displayed)
        if draft is not None:
            st.button(t("use_text", lang()), key="use_screenshot_text", icon=":material/edit_note:",
                      on_click=use_draft, args=(draft,), help=t("use_text_help", lang()))
            notice = st.session_state.pop("draft_notice", None)
            if notice:
                st.info(draft_notice_text(notice), icon=":material/info:")

    if not st.button(t("save", lang()), key="save_ticket", type="primary", icon=":material/save:"):
        return  # nothing is saved before an explicit click

    missing = [name for name, value in (("title", title), ("description", description)) if not value.strip()]
    if missing:
        st.error(t("fill_in", lang(), fields=", ".join(t(f"field_{name}", lang()) for name in missing)))
        return
    open_questions = ticket_priority_form.unanswered(answers)
    if open_questions:
        st.error(t("answer_all", lang(), questions="; ".join(t(f"{q.key}_label", lang()) for q in open_questions)))
        return
    if image_problems:
        st.error(t("remove_images", lang()))
        return
    feedback = guide_feedback(guide)
    if feedback is not None and not feedback["attempted_step"]:
        st.error(t("guide_step_missing", lang()))
        return
    unknown = ticket_priority_form.unknown_answers(answers)
    if unknown:  # an applicable answer is Unknown: IT review, and classify is not called
        result = ticket_priority_form.pending_for_unknown(unknown)
    else:  # the existing Python classifier on the form facts only; no model is called
        result = ticket_priority_form.classify_answers(answers)
    priority = result["priority"] if result["status"] == "classified" else PENDING_OPTION
    try:
        st.session_state.new_ticket_id = save_ticket(title, description, priority, images, feedback, department)
        st.session_state.new_ticket_pending = priority == PENDING_OPTION
        st.session_state.new_ticket_result = result
        st.session_state.new_ticket_feedback = feedback
        st.session_state.new_ticket_department = department
        record_ticket_for_it(st.session_state.new_ticket_id, priority, feedback)
    except (ValueError, sqlite3.Error, OSError) as err:
        log.error("ticket save failed: %s", type(err).__name__)
        st.error(t("save_error", lang()))
        return
    # Show only the new ID, so the ticket can't be saved twice. The whole app reruns, so the IT desk
    # beside the chat shows the ticket now; the drawer reopens with the ID.
    st.session_state.reopen_ticket_dialog = True
    st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []  # display only; never passed to the backend

st.session_state.setdefault("lang", ui_text.DEFAULT_LANGUAGE)  # English unless chosen, per session
chat_column, office_column = st.columns([2, 1], gap="large")
with office_column:
    with st.container(key="support_office"):
        OFFICE["slot"] = st.empty()  # the office fragment fills it at the end of the run
if st.session_state.get("chat"):  # this run answers a chat message: the main script owns the office now
    draw_office()

with chat_column:
    language_selector("lang")
    st.caption(t("brand_line", lang()))
    st.title("IT support assistant", icon=":material/support_agent:")
    st.caption(
        "Ask about IT documentation, a ticket status, a ticket priority or an SLA "
        "deadline. Each message is answered on its own."
    )
    if st.button(t("new_ticket", lang()), key="open_new_ticket", icon=":material/add:", type="primary"):
        reset_new_ticket_form()
        new_ticket_dialog()
    elif st.session_state.pop("reopen_ticket_dialog", False):
        new_ticket_dialog()  # after a language switch inside the dialog; its input is kept
    screenshot_search_panel()
    voice_search_panel()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
            else:
                render_assistant(msg["reply"], msg["id"], msg.get("source_message", ""))

prompt = st.chat_input("Ask the IT support assistant", key="chat", submit_mode="disable")

if prompt is not None:
    with chat_column:
        if not prompt.strip():
            st.error(BLANK_INPUT_ERROR)
        else:
            message = prompt.strip()
            st.session_state.messages.append({"id": uuid.uuid4().hex, "role": "user", "content": message})
            with st.chat_message("user"):
                st.markdown(message)
            with st.chat_message("assistant"):
                with st.spinner("Working on it..."):
                    reply = ask_backend(message)  # only the new message, no history
                reply_id = uuid.uuid4().hex  # same button key in this run and in later reruns
                render_assistant(reply, reply_id, message)
            st.session_state.messages.append(
                {"id": reply_id, "role": "assistant", "reply": reply, "source_message": message}
            )

with OFFICE["slot"]:  # last, so a chat turn above has finished with the slot
    show_support_office()
