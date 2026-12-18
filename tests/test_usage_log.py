"""Tests for usage_log.py: recording each model call once, storing no text, and the
IT summaries per ticket and per Berlin date. Mocked usage only: no model, no network.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_usage_log -v
"""

import io
import json
import os
import sqlite3
import tempfile
import unittest
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from main import search_chunks
from usage import usage_log
from main.sla import BERLIN
from usage.usage_log import HANDLER, INDEXING, REQUEST, Call, UsageStore, capture, summarize, verified_ticket_id

MINI, EMBED = "openai/gpt-4o-mini", "openai/text-embedding-3-small"
SECRET_QUESTION = "GEHEIM-4711: Wie lautet das Passwort für den Tresor?"


def chat(step, gen, tokens_in, tokens_out, cost, model=MINI):
    return Call(step, REQUEST, "chat/completions", model, tokens_in, tokens_out, cost, gen)


def emb(gen, tokens, cost, category=REQUEST):
    step = "query_embedding" if category == REQUEST else "index_embedding"
    return Call(step, category, "embeddings", EMBED, tokens, None, cost, gen)


def berlin(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=BERLIN)


# Two tickets (TKT-000001, TKT-000002) and two Berlin dates (15 and 16 December).
MOCK_REQUESTS = [
    # R1 RAG, 15th: all four steps
    (berlin(15, 10), "rag", None, [chat("router", "g1", 300, 5, 0.00005), chat("query_rewrite", "g2", 120, 15, 0.00002),
                                   emb("g3", 12, 0.0000002), chat("answer", "g4", 800, 60, 0.0002)]),
    # R2 RAG, 15th: no rewrite; embedding without cost; the router reported twice; an index build
    (berlin(15, 16), "rag", None, [chat("router", "g5", 310, 5, 0.00005), chat("router", "g5", 310, 5, 0.00005),
                                   emb("g6", 9, None), emb("g7", 5000, 0.0001, INDEXING),
                                   chat("answer", "g8", 700, 40, 0.00015)]),
    # R3 RAG at 23:30 UTC on the 15th = 00:30 on the 16th in Berlin
    (datetime(2026, 12, 15, 23, 30, tzinfo=timezone.utc), "rag", None,
     [chat("router", "g9", 300, 5, 0.00005), chat("query_rewrite", "g10", 100, 12, 0.00002),
      emb("g11", 10, 0.0000002), chat("answer", "g12", 900, 70, 0.00025)]),
    # R4 status of TKT-000001, 15th
    (berlin(15, 11), "ticket", "TKT-000001", [chat("router", "g13", 320, 5, 0.00005),
                                              chat("tool_call", "g14", 400, 20, 0.00007),
                                              chat("answer", "g15", 450, 30, 0.00008)]),
    # R5 SLA of TKT-000001, 16th: the answer reported no cost
    (berlin(16, 9), "sla", "TKT-000001", [chat("router", "g16", 320, 5, 0.00005),
                                          chat("tool_call", "g17", 500, 25, 0.00009),
                                          chat("answer", "g18", 520, 35, None)]),
    # R6 status of TKT-000002, 16th
    (berlin(16, 10), "ticket", "TKT-000002", [chat("router", "g19", 320, 5, 0.00005),
                                              chat("tool_call", "g20", 400, 20, 0.00007),
                                              chat("answer", "g21", 450, 30, 0.00008)]),
    # R7 status request whose ID was not verified: in no ticket's usage
    (berlin(16, 11), "ticket", None, [chat("router", "g22", 320, 5, 0.00005), chat("answer", "g23", 200, 10, 0.00003)]),
    # R8 priority request: in neither view
    (berlin(16, 12), "priority", None, [chat("router", "g24", 320, 5, 0.00005), chat("answer", "g25", 300, 20, 0.00004)]),
]


def seed_mock_usage(path):
    with UsageStore(path) as store:
        for started_at, path_name, ticket_id, calls in MOCK_REQUESTS:
            store.save_request(started_at, path_name, ticket_id, calls)


def all_text(db):
    conn = sqlite3.connect(db)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return " ".join(str(v) for t in tables for row in conn.execute(f"SELECT * FROM {t}") for v in row)
    finally:
        conn.close()


def fake_model(*metas):
    return GenericFakeChatModel(messages=iter([AIMessage(content="ok", response_metadata=m) for m in metas]),
                                callbacks=[HANDLER])


def meta(gen, tokens_in=50, tokens_out=7, cost=0.00001):
    usage = {"prompt_tokens": tokens_in, "completion_tokens": tokens_out}
    if cost is not None:
        usage["cost"] = cost
    return {"model_name": MINI, "id": gen, "token_usage": usage}


class RecordingTest(unittest.TestCase):
    def test_real_langchain_call_is_recorded_once(self):
        model = fake_model(meta("gen-a"))
        with capture() as recorder:
            model.invoke(SECRET_QUESTION, config={"callbacks": [HANDLER]})  # the handler attached twice
        self.assertEqual(recorder.calls, [Call("answer", REQUEST, "chat/completions", MINI, 50, 7, 0.00001, "gen-a")])

    def test_nothing_is_recorded_outside_a_request(self):
        model = fake_model(meta("gen-b"))
        model.invoke("x")  # no capture() active: ignored, no error
        with capture() as recorder:
            pass
        self.assertEqual(recorder.calls, [])

    def test_rewrite_tag_and_missing_cost(self):
        model = fake_model(meta("gen-c", cost=None)).with_config(tags=[search_chunks.REWRITE_TAG])
        with capture() as recorder:
            model.invoke("x")
        self.assertEqual((recorder.calls[0].step, recorder.calls[0].cost_usd), ("query_rewrite", None))

    def test_router_step_error_and_repeated_end(self):
        result = LLMResult(generations=[[ChatGeneration(message=AIMessage(content="", response_metadata=meta("g")))]])
        router_run, failing_run = uuid.uuid4(), uuid.uuid4()
        with capture() as recorder:
            HANDLER.on_chat_model_start({}, [], run_id=router_run,
                                        invocation_params={"model": MINI, "tools": [{"function": {"name": "Route"}}]})
            HANDLER.on_llm_end(result, run_id=router_run)
            HANDLER.on_llm_end(result, run_id=router_run)  # a second end for the same run: ignored
            HANDLER.on_chat_model_start({}, [], run_id=failing_run, invocation_params={"model": MINI})
            HANDLER.on_llm_error(TimeoutError("contains request details"), run_id=failing_run)
        self.assertEqual([c.step for c in recorder.calls], ["router", "answer"])
        failed = recorder.calls[1]
        self.assertEqual((failed.cost_usd, failed.input_tokens, failed.error), (None, None, "TimeoutError"))

    def test_same_generation_twice_counts_once(self):
        with capture() as recorder:
            recorder.add(chat("answer", "dup", 1, 1, 0.1))
            recorder.add(chat("answer", "dup", 1, 1, 0.1))
            recorder.add(chat("answer", None, 1, 1, 0.1))
        self.assertEqual(len(recorder.calls), 2)

    def embed_with(self, payload, purpose):
        response = io.BytesIO(json.dumps(payload).encode())
        with mock.patch.object(urllib.request, "urlopen", return_value=response):
            return search_chunks.embed(["q"], "sk-test-key", purpose=purpose)

    def test_embeddings_query_vs_index(self):
        payload = {"model": EMBED, "id": "emb-1", "data": [{"index": 0, "embedding": [0.1]}],
                   "usage": {"prompt_tokens": 4, "total_tokens": 4, "cost": 0.0000001}}
        self.embed_with(payload, "query")  # outside a request: not recorded
        with capture() as recorder:
            self.embed_with(payload, "query")
            self.embed_with({**payload, "id": "emb-2"}, "index")
        self.assertEqual(recorder.calls, [
            Call("query_embedding", REQUEST, "embeddings", EMBED, 4, None, 0.0000001, "emb-1"),
            Call("index_embedding", INDEXING, "embeddings", EMBED, 4, None, 0.0000001, "emb-2")])

    def test_assistant_wiring(self):
        from main import assistant
        env = {"OPENROUTER_API_KEY": "sk-test-dummy", "OPENROUTER_CHAT_MODEL": MINI}
        with mock.patch.dict(os.environ, env), mock.patch.object(assistant, "open_index", return_value=object()):
            bot = assistant.Assistant(callbacks=[HANDLER])
            _, rewriter, _ = bot._rag_parts()  # no API call
        self.assertEqual(bot.llm.callbacks, [HANDLER])  # router, tools and answer share this model
        self.assertIn(search_chunks.REWRITE_TAG, rewriter.config["tags"])
        self.assertEqual(rewriter.config["callbacks"], [HANDLER])


class VerifiedTicketTest(unittest.TestCase):
    def reply(self, path, *results, name="lookup_ticket_status"):
        return {"path": path, "tool_calls": [{"name": name, "args": {}, "result": json.dumps(r)} for r in results]}

    def test_cases(self):
        found = {"found": True, "ticket_id": "TKT-000001"}
        self.assertEqual(verified_ticket_id(self.reply("ticket", found)), "TKT-000001")
        self.assertEqual(verified_ticket_id(self.reply("sla", found, name="calculate_sla_deadline_for_ticket")),
                         "TKT-000001")
        self.assertEqual(verified_ticket_id(self.reply("ticket", found, found)), "TKT-000001")  # same ID twice
        for reply in (self.reply("ticket", {"found": False, "ticket_id": "TKT-000009"}),
                      self.reply("ticket", {"found": True, "ticket_id": "TEST-1001"}),        # fixture, not TKT-
                      self.reply("ticket", found, {"found": True, "ticket_id": "TKT-000002"}),  # two tickets
                      self.reply("rag", found), self.reply("sla", found, name="calculate_sla_deadline"),
                      {"path": "ticket", "tool_calls": [{"name": "lookup_ticket_status", "result": "not json"}]},
                      {"error": "x"}, None):
            self.assertIsNone(verified_ticket_id(reply), reply)


class StoreAndSummaryTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "ai_usage.db"
        seed_mock_usage(self.db)

    def read(self, method, *args):
        with UsageStore(self.db, read_only=True) as store:
            return getattr(store, method)(*args)

    def test_ticket_usage(self):
        first = summarize(self.read("ticket_rows", "tkt-000001"))
        self.assertEqual((first.requests, first.calls, first.missing_cost_calls, first.cost_complete), (2, 6, 1, False))
        self.assertEqual((first.input_tokens, first.output_tokens), (2510, 120))
        self.assertAlmostEqual(first.cost_known_usd, 0.00034)  # the missing cost is not added as 0 or guessed
        self.assertEqual(first.by_step, {"router": 2, "tool_call": 2, "answer": 2})
        second = summarize(self.read("ticket_rows", "TKT-000002"))
        self.assertEqual((second.requests, second.calls, second.cost_complete), (1, 3, True))
        self.assertAlmostEqual(second.cost_known_usd, 0.0002)
        self.assertEqual(self.read("ticket_rows", "TKT-000003"), [])

    def test_daily_rag_by_berlin_date(self):
        days = usage_log.by_date(self.read("rag_rows"))
        self.assertEqual(list(days), ["2026-12-16", "2026-12-15"])  # newest first; R3 counts for the 16th

        day15 = summarize(days["2026-12-15"])
        self.assertEqual((day15.requests, day15.calls, day15.missing_cost_calls), (2, 7, 1))
        self.assertEqual(day15.by_step, {"router": 2, "query_rewrite": 1, "query_embedding": 2, "answer": 2})
        models = {m.model: (m.calls, m.input_tokens, m.output_tokens, m.missing_cost_calls) for m in day15.by_model}
        self.assertEqual(models, {MINI: (5, 2230, 125, 0), EMBED: (2, 21, 0, 1)})
        self.assertAlmostEqual(day15.cost_known_usd, 0.0004702)
        self.assertIn("incomplete: 1 call(s) without cost", usage_log.cost_text(day15))

        indexing = summarize(days["2026-12-15"], INDEXING)  # kept apart from the request totals
        self.assertEqual((indexing.calls, indexing.input_tokens, indexing.cost_known_usd), (1, 5000, 0.0001))

        day16 = summarize(days["2026-12-16"])
        self.assertEqual((day16.requests, day16.calls, day16.cost_complete), (1, 4, True))
        self.assertEqual(usage_log.cost_text(day16), "$0.000320")

    def test_each_call_is_stored_once(self):
        conn = sqlite3.connect(self.db)
        try:
            ids = [r[0] for r in conn.execute("SELECT generation_id FROM usage_calls")]
        finally:
            conn.close()
        self.assertEqual(len(ids), len(set(ids)))
        with UsageStore(self.db) as store:  # the same call again, in a later request: skipped
            store.save_request(berlin(16, 13), "rag", None, [chat("answer", "g4", 800, 60, 0.0002),
                                                              chat("answer", "g-new", 10, 1, 0.000001)])
        self.assertEqual(summarize(usage_log.by_date(self.read("rag_rows"))["2026-12-16"]).calls, 5)

    def test_no_text_is_stored(self):
        model = fake_model(meta("gen-text"))
        with capture() as recorder:
            model.invoke(SECRET_QUESTION)
        usage_log.save_safely(self.db, berlin(16, 14), {"path": "rag", "answer": "Das Passwort ist 1234."},
                              recorder)
        text = all_text(self.db)
        for content in (SECRET_QUESTION, "GEHEIM-4711", "Passwort", "1234.", "sk-test"):
            self.assertNotIn(content, text)
        conn = sqlite3.connect(self.db)
        try:
            columns = {r[1] for t in ("usage_requests", "usage_calls") for r in conn.execute(f"PRAGMA table_info({t})")}
        finally:
            conn.close()
        self.assertEqual(columns, {"request_id", "started_at", "berlin_date", "path", "ticket_id", "call_id",
                                   "position", "step", "category", "endpoint", "model", "input_tokens",
                                   "output_tokens", "cost_usd", "generation_id", "error"})

    def test_read_only_and_missing_file(self):
        missing = Path(self._tmp.name) / "none" / "ai_usage.db"
        with UsageStore(missing, read_only=True) as store:
            self.assertEqual((store.rag_rows(), store.ticket_rows("TKT-000001")), ([], []))
        self.assertFalse(missing.parent.exists())
        with UsageStore(self.db, read_only=True) as store, self.assertRaises(sqlite3.OperationalError):
            store.save_request(berlin(16, 15), "rag", None, [chat("answer", "g-x", 1, 1, 0.1)])

    def test_save_failure_never_raises(self):
        self.assertIsNone(usage_log.save_safely(Path(self._tmp.name), berlin(16, 15), {"path": "rag"},
                                                mock.Mock(calls=[chat("answer", "g-y", 1, 1, 0.1)])))


if __name__ == "__main__":
    unittest.main()
