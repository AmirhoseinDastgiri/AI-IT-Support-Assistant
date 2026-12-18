"""AppTest: the employee app records AI usage for a chat turn but never shows it.

The Assistant is replaced by a fake that makes one LangChain model call (a fake
chat model, through the app's usage handler) and one query embedding, so no
model or network is used. The ticket database (and so ai_usage.db next to it)
is a temporary file.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_app_usage_log -v
"""

import io
import json
import socket
import tempfile
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import streamlit as st
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from main import assistant
from main import search_chunks
from tickets import ticket_tool
from usage import usage_log
from tests.test_app_ticket_ocr import no_network, no_network_ex
from tests.test_usage_log import all_text

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
QUESTION = "GEHEIM-4711: Wer genehmigt meinen Zugang zum Lohnordner?"
ANSWER = "Die Führungskraft genehmigt den Zugang (Testantwort 9876)."
EMBEDDING = {"model": "openai/text-embedding-3-small", "id": "emb-app-1", "data": [{"index": 0, "embedding": [0.1]}],
             "usage": {"prompt_tokens": 11, "cost": 0.0000002}}


class FakeAssistant:
    """Stands in for assistant.Assistant: same constructor and handle_message."""

    def __init__(self, collection=None, callbacks=None):
        self.callbacks = callbacks

    def handle_message(self, message):
        model = GenericFakeChatModel(callbacks=self.callbacks, messages=iter([AIMessage(
            content=ANSWER, response_metadata={"model_name": "openai/gpt-4o-mini", "id": "gen-app-1",
                                               "token_usage": {"prompt_tokens": 640, "completion_tokens": 42,
                                                               "cost": 0.00012}})]))
        answer = model.invoke(message).content
        with mock.patch.object(urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(EMBEDDING).encode())):
            search_chunks.embed([message], "sk-test-key")
        return {"path": "rag", "answer": answer, "sources": [], "search_query": message}


class EmployeeUsageTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.ticket_db = Path(self._tmp.name) / "tickets.db"
        self.usage_db = Path(self._tmp.name) / "ai_usage.db"
        for patcher in (mock.patch.object(ticket_tool, "TICKET_DB", self.ticket_db),
                        mock.patch.object(assistant, "Assistant", FakeAssistant)):
            patcher.start()
            self.addCleanup(patcher.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)

    def test_chat_turn_is_recorded_without_text_and_not_shown(self):
        with mock.patch.object(socket.socket, "connect", no_network), \
             mock.patch.object(socket.socket, "connect_ex", no_network_ex):
            at = AppTest.from_file(APP, default_timeout=60).run()
            at.chat_input[0].set_value(QUESTION).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["messages"][-1]["reply"]["answer"], ANSWER)  # the chat works as before

        with usage_log.UsageStore(self.usage_db, read_only=True) as store:
            rows = store.rag_rows()
        summary = usage_log.summarize(rows)
        self.assertEqual((summary.requests, summary.calls, summary.by_step), (1, 2, {"answer": 1, "query_embedding": 1}))
        self.assertAlmostEqual(summary.cost_known_usd, 0.0001202)
        stored = all_text(self.usage_db)
        for content in (QUESTION, "GEHEIM-4711", "Lohnordner", ANSWER, "9876", "sk-test-key"):
            self.assertNotIn(content, stored)
        self.assertFalse(self.ticket_db.exists())  # the chat saves no ticket

        shown = " ".join(e.value for kind in ("markdown", "caption", "info", "warning") for e in getattr(at, kind))
        for word in ("USD", "token", "Cost", "usage", "$0."):
            self.assertNotIn(word, shown)
        self.assertEqual((len(at.metric), len(at.dataframe)), (0, 0))


if __name__ == "__main__":
    unittest.main()
