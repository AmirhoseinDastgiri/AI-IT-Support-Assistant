"""The support office beside the employee chat: one shared isometric office with three
people at their desks, following the real workflow.

- Read screenshot: works when local OCR has actually read the uploaded screenshots.
- Find guide: works when the approved-guide lookup has run on the codes read, and while
  a chat question is in the RAG search (from the moment the assistant starts its
  search-query rewrite, the first step of run_rag, until the answer is back).
- IT: works when a ticket has actually been saved for IT.

record() is called only at those points in employee_app.py, and RAG_HANDLER only
reports a RAG step the assistant really started; nothing else starts an animation.
A pulse event (OCR, guide lookup, saved ticket: instant steps) is "active" for
ACTIVE_SECONDS, then "done". The RAG search has a real duration: a busy event keeps the
desk active until the answer is back, and the answer is recorded settled ("done" at once),
so the guide specialist stops typing when the work really ends.

While a desk is active, its person turns to the monitor and types (office_scene.py).
Every state is also written as text (badge and status line), so nothing depends on
the picture, and users who prefer reduced motion get a still picture of the same state.

office_html() is a pure function of the recorded events, the language and the time,
so it can be tested without Streamlit.
"""

import contextlib
import contextvars
import html
import re
import time

from langchain_core.callbacks import BaseCallbackHandler

from app import office_scene
from app.ui_text import t
from main.search_chunks import REWRITE_TAG

STATE_KEY = "support_office"
DESKS = office_scene.DESKS
ACTIVE_SECONDS = 4.0

CODE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9.]+)+\b")  # RB-VPN-17, NET-002.2, TKT-000008: never broken at "-"

# The scene is an <img> (st.html removes inline SVG). Two copies: animated and still; CSS shows one.
CSS = """
.rb-office{background:#0B2545;color:#F1F5F9;border-radius:14px;padding:16px 16px 10px;}
.rb-office h3{margin:0 0 2px;font-size:1.05rem;font-weight:700;color:#FFFFFF;}
.rb-office .rb-lead{margin:0 0 8px;font-size:.85rem;color:#C9DCEB;}
.rb-scene{display:block;width:100%;height:auto;margin:0 0 8px;border-radius:10px;}
.rb-scene--still{display:none;}
@media (prefers-reduced-motion: reduce){.rb-scene--moving{display:none;}.rb-scene--still{display:block;}
  .rb-office *{animation:none !important;transition:none !important;}}
.rb-desk{margin:0 0 6px;padding:7px 10px;border-radius:10px;background:#13315C;border:2px solid #22466F;}
.rb-desk--active{border-color:#2DD4BF;background:#123A5E;}
.rb-desk--done{border-color:#1C7F78;}
.rb-name{margin:0;font-weight:700;font-size:.92rem;color:#FFFFFF;}
.rb-status{margin:2px 0 0;font-size:.85rem;line-height:1.35;color:#D6E4F0;overflow-wrap:break-word;}
.rb-code{white-space:nowrap;}
.rb-badge{display:inline-block;margin-left:6px;padding:0 7px;border-radius:999px;font-size:.72rem;font-weight:700;
  vertical-align:1px;background:#22466F;color:#E2E8F0;}
.rb-desk--active .rb-badge{background:#2DD4BF;color:#0B2545;}
.rb-desk--done .rb-badge{background:#99F6E4;color:#0B2545;}
"""


def _text_html(text: str) -> str:
    """Escaped text; codes and IDs are kept on one line."""
    escaped = html.escape(text)
    return CODE.sub(lambda m: f'<span class="rb-code">{m.group(0)}</span>', escaped)


def desk_state(event: dict | None, now: float) -> str:
    """'idle' (no event yet), 'active' (a busy event, or a pulse in the last ACTIVE_SECONDS) or 'done'."""
    if not event:
        return "idle"
    if event.get("busy"):
        return "active"
    if event.get("settled"):
        return "done"
    return "active" if now - event["at"] < ACTIVE_SECONDS else "done"


def status_text(desk: str, event: dict | None, lang: str) -> str:
    if not event:
        return t("office_idle", lang)
    return t(event["status"], lang, **event.get("values", {}))


def office_html(events: dict, lang: str, now: float | None = None) -> str:
    """The office panel: title, lead, the scene, and one line of text per desk."""
    now = time.time() if now is None else now
    states = {desk: desk_state(events.get(desk), now) for desk in DESKS}
    names = {desk: t(f"desk_{desk}", lang) for desk in DESKS}
    alt = html.escape(t("office_scene", lang) + ": " + "; ".join(
        f"{names[desk]}: {t(f'office_badge_{states[desk]}', lang)}" for desk in DESKS), quote=True)
    moving = office_scene.data_uri(office_scene.scene_svg(states, names, animated=True))
    still = office_scene.data_uri(office_scene.scene_svg(states, names, animated=False))
    desks = []
    for desk in DESKS:
        state = states[desk]
        desks.append(
            f'<li class="rb-desk rb-desk--{state}" data-desk="{desk}" data-state="{state}">'
            f'<p class="rb-name">{html.escape(names[desk])}'
            f'<span class="rb-badge">{html.escape(t(f"office_badge_{state}", lang))}</span></p>'
            f'<p class="rb-status">{_text_html(status_text(desk, events.get(desk), lang))}</p></li>')
    return (f"<style>{CSS}</style>"
            f'<section class="rb-office" aria-labelledby="rb-office-title">'
            f'<h3 id="rb-office-title">{html.escape(t("office_title", lang))}</h3>'
            f'<p class="rb-lead">{html.escape(t("office_lead", lang))}</p>'
            f'<img class="rb-scene rb-scene--moving" src="{moving}" alt="{alt}">'
            f'<img class="rb-scene rb-scene--still" src="{still}" alt="{alt}">'
            f'<ul role="list" aria-live="polite" style="list-style:none;margin:0;padding:0;">{"".join(desks)}</ul>'
            "</section>")


# --- session helpers (Streamlit) -------------------------------------------------------

def events(session) -> dict:
    return session.setdefault(STATE_KEY, {})


def record(session, desk: str, status: str, now: float | None = None, busy: bool = False, settled: bool = False,
           **values) -> None:
    """A real workflow event reached this desk. A pulse animates for ACTIVE_SECONDS; a busy event
    (busy=True) animates until the next event for this desk replaces it; a settled event
    (settled=True: the end of a busy step) shows "done" at once."""
    assert desk in DESKS, desk
    assert not (busy and settled)
    event = {"status": status, "values": values, "at": time.time() if now is None else now}
    if busy:
        event["busy"] = True
    if settled:
        event["settled"] = True
    events(session)[desk] = event


def reset(session, *desks: str) -> None:
    for desk in desks:
        events(session).pop(desk, None)


# --- RAG search start, reported by the assistant's own callbacks ------------------------

_on_rag_start = contextvars.ContextVar("support_office_rag_start", default=None)


class RagWatch:
    """One chat turn: started is True once the assistant began a RAG search in it."""

    def __init__(self, notify):
        self._notify = notify
        self.started = False

    def fire(self) -> None:
        if not self.started:
            self.started = True
            self._notify()


@contextlib.contextmanager
def watch_rag(notify):
    """Within this block, notify() is called once when the assistant starts a RAG search.
    Outside it (other sessions, scripts) the handler does nothing."""
    watch = RagWatch(notify)
    token = _on_rag_start.set(watch)
    try:
        yield watch
    finally:
        _on_rag_start.reset(token)


class _RagStartHandler(BaseCallbackHandler):
    """LangChain callback: a run tagged REWRITE_TAG is the search-query rewrite, the first
    step of Assistant.run_rag. Only observes; it never changes the run."""

    def _check(self, tags) -> None:
        watch = _on_rag_start.get()
        if watch is not None and REWRITE_TAG in (tags or []):
            watch.fire()

    def on_chain_start(self, serialized, inputs, *, run_id, tags=None, **kwargs):
        self._check(tags)

    def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, **kwargs):
        self._check(tags)

    def on_llm_start(self, serialized, prompts, *, run_id, tags=None, **kwargs):
        self._check(tags)


RAG_HANDLER = _RagStartHandler()
