"""AppTest: after a RAG abstention the employee chat offers New ticket (EN/DE).

The button only opens the New ticket draft with the question as its description;
nothing is saved until Save ticket is pressed in the dialog. Answers with content,
other routes and backend errors get no such button, and the chat keeps working after
an abstention and after a backend error. A fake assistant, a temporary SQLite file
and no network access.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_app_abstention -v
"""

import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

from main import assistant
from main.answer_question import NO_ANSWER, NO_ANSWER_EN
from tickets import ticket_tool
from tests.test_app_ticket_ocr import no_network, no_network_ex

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
UNANSWERED_EN = "What is the phone number of the new manager when I change teams?"
UNANSWERED_DE = "Wie lautet die Telefonnummer der neuen Führungskraft beim Teamwechsel?"
ANSWERABLE = "Who requests my new access rights when I move to another team?"


class FakeAssistant:
    """Answers like Assistant.handle_message: abstains on phone-number questions, fails on 'boom'."""

    def __init__(self, collection=None, callbacks=None):
        pass

    def handle_message(self, message):
        if "boom" in message:
            raise RuntimeError("backend down")
        if "status" in message:
            return {"path": "ticket_status", "answer": "TKT-000001 is open.", "tool_calls": []}
        if "Telefonnummer" in message:
            return {"path": "rag", "answer": NO_ANSWER, "sources": [], "search_query": message, "retrieved": []}
        if "phone" in message:
            return {"path": "rag", "answer": NO_ANSWER_EN, "sources": [], "search_query": message, "retrieved": []}
        return {"path": "rag", "answer": "Your new manager requests the roles [1].", "search_query": message,
                "sources": ["EMP-003.1 (v1.0)"], "retrieved": []}


class AbstentionTicketTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.ticket_db = Path(self._tmp.name) / "tickets.db"
        for patcher in (mock.patch.object(ticket_tool, "TICKET_DB", self.ticket_db),
                        mock.patch.object(assistant, "Assistant", FakeAssistant),
                        mock.patch.object(socket.socket, "connect", no_network),
                        mock.patch.object(socket.socket, "connect_ex", no_network_ex)):
            patcher.start()
            self.addCleanup(patcher.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        self.at = AppTest.from_file(APP, default_timeout=60).run()

    def ask(self, question):
        self.at.chat_input[0].set_value(question).run()
        self.assertFalse(self.at.exception)

    def abstain_buttons(self):
        return [b for b in self.at.button if (b.key or "").startswith("abstain_ticket_")]

    def test_abstention_offers_a_draft_that_is_not_saved(self):
        self.ask(UNANSWERED_EN)
        buttons = self.abstain_buttons()
        self.assertEqual([b.label for b in buttons], ["New ticket"])
        self.assertIn("nothing is sent until you save it", " ".join(c.value for c in self.at.caption))
        buttons[0].click().run()
        self.assertFalse(self.at.exception)
        self.assertEqual(self.at.text_area(key="ticket_description").value, UNANSWERED_EN)  # the draft is open
        self.assertTrue(self.at.button(key="save_ticket"))  # saving is still the user's own step
        self.assertNotIn("new_ticket_id", self.at.session_state)
        self.assertFalse(self.ticket_db.exists())  # nothing saved

    def test_german(self):
        self.at.segmented_control(key="lang").set_value("de").run()
        self.ask(UNANSWERED_DE)
        self.assertEqual([b.label for b in self.abstain_buttons()], ["Neues Ticket"])
        self.assertIn("gesendet wird erst, wenn Sie ihn speichern", " ".join(c.value for c in self.at.caption))

    def test_no_button_for_answers_other_routes_or_errors(self):
        for question in (ANSWERABLE, "status of TKT-000001", "boom"):
            self.ask(question)
        self.assertEqual(self.abstain_buttons(), [])
        self.assertEqual(len(self.at.error), 1)  # the backend error is shown as a short error

    def test_chat_keeps_working_after_abstentions_and_an_error(self):
        for question in (UNANSWERED_EN, ANSWERABLE, UNANSWERED_DE, "boom", ANSWERABLE):
            self.ask(question)
        replies = [m["reply"] for m in self.at.session_state["messages"] if m["role"] == "assistant"]
        self.assertEqual(len(replies), 5)
        self.assertEqual(replies[3], {"error": replies[3]["error"]})
        self.assertEqual(replies[4]["sources"], ["EMP-003.1 (v1.0)"])
        self.assertEqual(len(self.abstain_buttons()), 2)  # one per abstention, still shown after later turns
        self.assertFalse(self.ticket_db.exists())


if __name__ == "__main__":
    unittest.main()
