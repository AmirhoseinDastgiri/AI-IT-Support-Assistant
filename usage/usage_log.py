"""AI usage log for the local IT demo: every model call of an employee chat request, once.

Recording (employee app): with capture() as recorder: assistant.handle_message(...)
- HANDLER is a LangChain callback the app's Assistant gets once (Assistant(callbacks=
  [HANDLER])). It records only while capture() is active in the current thread
  (a ContextVar, so parallel sessions never mix) and counts each call once, by
  LangChain run ID and by OpenRouter generation ID. Steps: router, query_rewrite
  (tagged REWRITE_TAG), tool_call, answer.
- query embeddings come from search_chunks.embed through EMBEDDING_OBSERVERS.
  Embeddings made to build an index are category "indexing", never "request":
  they stay out of request totals and are reported separately.

Stored per request (UsageStore, SQLite <ticket database folder>/ai_usage.db): the time,
its Berlin date, the path, and the ticket ID only if the status or SLA tool
verified exactly one TKT- ID (found in the ticket store). Per call: step,
category, endpoint, model, input/output tokens, the provider-reported cost in USD
(NULL when not reported, never 0), generation ID and error type. Never stored:
the question, the answer, prompts, tool arguments or results, or the API key.

Reading (IT page only): UsageStore(path, read_only=True), then summarize().
The employee app writes this log but never shows it.
"""

import contextvars
import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler

from main import search_chunks
from main.search_chunks import REWRITE_TAG
from main.sla import BERLIN

log = logging.getLogger(__name__)

USAGE_DB_NAME = "ai_usage.db"
REQUEST, INDEXING = "request", "indexing"
PATHS = ("rag", "ticket", "priority", "sla")
TICKET_TOOLS = ("lookup_ticket_status", "calculate_sla_deadline_for_ticket")
TICKET_ID = re.compile(r"TKT-\d{6}")
CALL_FIELDS = ("step", "category", "endpoint", "model", "input_tokens", "output_tokens", "cost_usd",
               "generation_id", "error")


def usage_db_for(ticket_db):
    """The usage log that belongs to a ticket database: ai_usage.db in the same folder."""
    return Path(ticket_db).parent / USAGE_DB_NAME


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


@dataclass(frozen=True)
class Call:
    step: str
    category: str  # REQUEST or INDEXING
    endpoint: str
    model: str | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None  # None: the provider reported no cost (never treated as 0)
    generation_id: str | None = None
    error: str | None = None


class Recorder:
    """The calls of one request, each once."""

    def __init__(self):
        self.calls = []
        self._open = {}  # run_id -> start info
        self._done = set()  # run_ids already counted
        self._generations = set()

    def add(self, call):
        if call.generation_id:
            if call.generation_id in self._generations:
                return
            self._generations.add(call.generation_id)
        self.calls.append(call)


_current = contextvars.ContextVar("ai_usage_recorder", default=None)


@contextmanager
def capture():
    """Record the model calls made in this thread until the block ends."""
    recorder = Recorder()
    token = _current.set(recorder)
    try:
        yield recorder
    finally:
        _current.reset(token)


class _UsageHandler(BaseCallbackHandler):
    """Forwards chat-model calls to the active Recorder; ignores them when none is active."""

    def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, invocation_params=None, **kwargs):
        recorder = _current.get()
        if recorder is None or run_id in recorder._open or run_id in recorder._done:
            return  # not recording, or the same run seen twice (handler attached twice)
        params = invocation_params or {}
        tools = [t.get("function", {}).get("name") for t in params.get("tools") or [] if isinstance(t, dict)]
        recorder._open[run_id] = {"model": params.get("model") or params.get("model_name"),
                                  "tools": tools, "tags": list(tags or [])}

    def _finish(self, run_id):
        recorder = _current.get()
        start = recorder._open.pop(run_id, None) if recorder is not None else None
        if start is None:
            return None, None
        recorder._done.add(run_id)
        return recorder, start

    @staticmethod
    def _step(start, tool_calls):
        if REWRITE_TAG in start["tags"]:
            return "query_rewrite"
        if "Route" in start["tools"]:
            return "router"
        return "tool_call" if tool_calls else "answer"

    def on_llm_end(self, response, *, run_id, **kwargs):
        recorder, start = self._finish(run_id)
        if recorder is None:
            return
        generation = response.generations[0][0] if response.generations and response.generations[0] else None
        message = getattr(generation, "message", None)
        meta = dict(getattr(message, "response_metadata", None) or {})
        usage = dict(meta.get("token_usage") or {})
        recorder.add(Call(
            step=self._step(start, getattr(message, "tool_calls", None)), category=REQUEST,
            endpoint="chat/completions", model=meta.get("model_name") or start["model"],
            input_tokens=number(usage.get("prompt_tokens")), output_tokens=number(usage.get("completion_tokens")),
            cost_usd=number(usage.get("cost")), generation_id=meta.get("id") or None))

    def on_llm_error(self, error, *, run_id, **kwargs):
        recorder, start = self._finish(run_id)
        if recorder is None:
            return
        recorder.add(Call(step=self._step(start, None), category=REQUEST, endpoint="chat/completions",
                          model=start["model"], input_tokens=None, output_tokens=None, cost_usd=None,
                          error=type(error).__name__))  # type only: messages can echo request details


HANDLER = _UsageHandler()


def _observe_embedding(purpose, requested_model, payload, error):
    recorder = _current.get()
    if recorder is None:
        return  # e.g. building an index outside a chat request: not part of this log
    payload = payload or {}
    usage = dict(payload.get("usage") or {})
    indexing = purpose != "query"
    recorder.add(Call(
        step="index_embedding" if indexing else "query_embedding", category=INDEXING if indexing else REQUEST,
        endpoint="embeddings", model=payload.get("model") or requested_model,
        input_tokens=number(usage.get("prompt_tokens")), output_tokens=None,  # vectors, not output tokens
        cost_usd=number(usage.get("cost")), generation_id=payload.get("id") or None, error=error))


search_chunks.EMBEDDING_OBSERVERS["ai_usage_log"] = _observe_embedding  # a dict entry: never added twice


def verified_ticket_id(reply):
    """The one TKT- ID a status or SLA request was about, if the tool found it in the
    ticket store; None for other paths, no ID, an unknown ID or several IDs."""
    if not isinstance(reply, dict) or reply.get("path") not in ("ticket", "sla"):
        return None
    found = set()
    for call in reply.get("tool_calls") or []:
        if call.get("name") not in TICKET_TOOLS:
            continue
        try:
            result = json.loads(call.get("result") or "")
        except (TypeError, ValueError):
            continue
        ticket_id = str(result.get("ticket_id") or "").strip().upper() if isinstance(result, dict) else ""
        if result.get("found") is True and TICKET_ID.fullmatch(ticket_id):
            found.add(ticket_id)
    return found.pop() if len(found) == 1 else None


SCHEMA = f"""
CREATE TABLE IF NOT EXISTS usage_requests (
    request_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT NOT NULL,
    berlin_date TEXT NOT NULL,
    path        TEXT CHECK (path IS NULL OR path IN ({", ".join(f"'{p}'" for p in PATHS)})),
    ticket_id   TEXT CHECK (ticket_id IS NULL OR ticket_id GLOB 'TKT-[0-9][0-9][0-9][0-9][0-9][0-9]')
);
CREATE TABLE IF NOT EXISTS usage_calls (
    call_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id    INTEGER NOT NULL REFERENCES usage_requests (request_id) ON DELETE CASCADE,
    position      INTEGER NOT NULL,
    step          TEXT NOT NULL,
    category      TEXT NOT NULL CHECK (category IN ('{REQUEST}', '{INDEXING}')),
    endpoint      TEXT NOT NULL,
    model         TEXT,
    input_tokens  INTEGER CHECK (input_tokens IS NULL OR input_tokens >= 0),
    output_tokens INTEGER CHECK (output_tokens IS NULL OR output_tokens >= 0),
    cost_usd      REAL CHECK (cost_usd IS NULL OR cost_usd >= 0),
    generation_id TEXT,
    error         TEXT,
    UNIQUE (request_id, position)
);
CREATE UNIQUE INDEX IF NOT EXISTS usage_calls_generation ON usage_calls (generation_id)
    WHERE generation_id IS NOT NULL;
"""

ROW_SQL = ("SELECT r.request_id, r.berlin_date, r.path, r.ticket_id, "
           + ", ".join(f"c.{name}" for name in CALL_FIELDS)
           + " FROM usage_requests r JOIN usage_calls c ON c.request_id = r.request_id")


class UsageStore:
    """The usage log file. read_only=True opens an existing file with SQLite mode=ro;
    if the file does not exist then, every reader returns nothing and nothing is created."""

    def __init__(self, path, read_only=False):
        self.path = Path(path)
        self._conn = None
        if read_only:
            if self.path.is_file():
                self._conn = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path)
            self._conn.execute("PRAGMA foreign_keys = ON")
            with self._conn:
                self._conn.executescript(SCHEMA)
        if self._conn is not None:
            self._conn.row_factory = sqlite3.Row

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._conn is not None:
            self._conn.close()

    def save_request(self, started_at, path, ticket_id, calls):
        """One request and its calls in one transaction; returns its ID, or None when
        there were no calls. A call whose generation ID is already stored is skipped."""
        if not calls:
            return None
        if started_at.tzinfo is None:
            raise ValueError("started_at must be timezone-aware")
        berlin = started_at.astimezone(BERLIN)
        with self._conn:
            known = {row[0] for row in self._conn.execute(
                "SELECT generation_id FROM usage_calls WHERE generation_id IS NOT NULL")}
            cursor = self._conn.execute(
                "INSERT INTO usage_requests (started_at, berlin_date, path, ticket_id) VALUES (?, ?, ?, ?)",
                (berlin.isoformat(timespec="seconds"), berlin.date().isoformat(),
                 path if path in PATHS else None, ticket_id))
            request_id = cursor.lastrowid
            position = 0
            for call in calls:
                if call.generation_id and call.generation_id in known:
                    continue
                known.add(call.generation_id)
                position += 1
                self._conn.execute(
                    f"INSERT INTO usage_calls (request_id, position, {', '.join(CALL_FIELDS)}) "
                    f"VALUES (?, ?, {', '.join('?' * len(CALL_FIELDS))})",
                    (request_id, position, *(getattr(call, name) for name in CALL_FIELDS)))
        return request_id

    def _rows(self, where, params):
        if self._conn is None:
            return []
        return [dict(row) for row in self._conn.execute(f"{ROW_SQL} WHERE {where} ORDER BY c.call_id", params)]

    def ticket_rows(self, ticket_id):
        """Calls of status and SLA requests linked to this verified ticket ID."""
        return self._rows("r.ticket_id = ? AND r.path IN ('ticket', 'sla')", ((ticket_id or "").strip().upper(),))

    def rag_rows(self):
        """Calls of general documentation (RAG) requests, all dates."""
        return self._rows("r.path = 'rag'", ())


def save_safely(usage_db, started_at, reply, recorder):
    """Employee app: store one request's usage. Any failure is logged, never raised,
    so the chat answer is never affected."""
    try:
        with UsageStore(usage_db) as store:
            path = reply.get("path") if isinstance(reply, dict) else None
            return store.save_request(started_at, path, verified_ticket_id(reply), recorder.calls)
    except Exception as err:  # noqa: BLE001
        log.error("AI usage log not saved: %s", type(err).__name__)
        return None


@dataclass
class ModelUsage:
    model: str
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_known_usd: float = 0.0
    missing_cost_calls: int = 0


@dataclass
class Summary:
    requests: int = 0
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_known_usd: float = 0.0
    missing_cost_calls: int = 0  # calls with no reported cost: the total is then incomplete
    by_model: list = field(default_factory=list)
    by_step: dict = field(default_factory=dict)

    @property
    def cost_complete(self):
        return self.missing_cost_calls == 0


def summarize(rows, category=REQUEST):
    """Totals over stored call rows of one category; missing costs are counted, not added as 0."""
    rows = [row for row in rows if row["category"] == category]
    summary = Summary(requests=len({row["request_id"] for row in rows}), calls=len(rows))
    models = {}
    for row in rows:
        model = models.setdefault(row["model"] or "(not reported)", ModelUsage(row["model"] or "(not reported)"))
        model.calls += 1
        for target in (summary, model):
            target.input_tokens += row["input_tokens"] or 0
            target.output_tokens += row["output_tokens"] or 0
            if row["cost_usd"] is None:
                target.missing_cost_calls += 1
            else:
                target.cost_known_usd = round(target.cost_known_usd + row["cost_usd"], 10)
        summary.by_step[row["step"]] = summary.by_step.get(row["step"], 0) + 1
    summary.by_model = sorted(models.values(), key=lambda m: m.model)
    return summary


def by_date(rows):
    """{Berlin date: rows}, newest date first."""
    days = {}
    for row in rows:
        days.setdefault(row["berlin_date"], []).append(row)
    return dict(sorted(days.items(), reverse=True))


def format_usd(value):
    return f"${value:.6f}"


def cost_text(summary):
    """The cost as shown to IT: exact when complete, otherwise flagged with the known part."""
    if summary.calls == 0:
        return "–"
    if summary.cost_complete:
        return format_usd(summary.cost_known_usd)
    return (f"incomplete: {summary.missing_cost_calls} call(s) without cost; "
            f"known {format_usd(summary.cost_known_usd)}")


def now_berlin():
    return datetime.now(BERLIN)
