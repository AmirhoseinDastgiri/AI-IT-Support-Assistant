"""Tests for the readable ticket cards in the employee chat (app/tool_cards.py).

TKT-000001 is saved in a temporary SQLite file and read back through the real,
unchanged tools (lookup_ticket_status, calculate_sla_deadline_for_ticket), so
the cards show what the tools return. Values the tools do not return are shown
as not recorded / not available. In the app (AppTest), the employee sees no raw
JSON, arguments or code blocks; the raw diagnostics appear only for signed-in IT.
No network access.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_tool_cards -v
"""

import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

from app import demo_auth, tool_cards, ui_text
from main import assistant
from main.sla_tool import calculate_sla_deadline
from tickets import ticket_tool
from tickets.ticket_sla_tool import calculate_sla_deadline_for_ticket
from tickets.ticket_store import TicketStore
from tests.test_app_ticket_ocr import no_network, no_network_ex

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
CREATED = "2026-12-16T09:32:04+01:00"  # a Wednesday; P3 first response is due 8 hours later


def lookup(ticket_id):
    return {"name": "lookup_ticket_status", "args": {"ticket_id": ticket_id},
            "result": ticket_tool.lookup_ticket_status.invoke({"ticket_id": ticket_id})}


def ticket_sla(ticket_id):
    return {"name": "calculate_sla_deadline_for_ticket", "args": {"ticket_id": ticket_id},
            "result": calculate_sla_deadline_for_ticket.invoke({"ticket_id": ticket_id})}


def rows(card):
    return dict(card.rows)


class TempTickets(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        with TicketStore(self.db) as store:
            self.first = store.create_ticket("VPN", "VPN drops", "P3")  # TKT-000001
            self.pending = store.create_ticket("Printer", "Prints blank pages", None, priority_pending=True)
            store._conn.execute("UPDATE tickets SET created_at = ? WHERE seq = 1", (CREATED,))
            store._conn.commit()


class TicketCardTest(TempTickets):
    def test_tkt_000001_status_card(self):
        self.assertEqual(self.first, "TKT-000001")
        [card] = tool_cards.cards([lookup("TKT-000001")], "en")
        self.assertEqual((card.kind, card.title), ("ticket", "Ticket TKT-000001"))
        self.assertEqual(rows(card), {
            "Ticket ID": "TKT-000001", "Status": "Open", "Priority": "P3",
            "Created": "Wednesday, 16 Dec 2026, 09:32 (Berlin time)",
            "Last update": "Not recorded",  # the store keeps no update time: nothing is made up
            "First response due": "Wednesday, 16 Dec 2026, 17:32 (Berlin time)",
        })

    def test_the_sla_is_the_sla_tools_own_result(self):
        due = json.loads(calculate_sla_deadline.invoke({"priority": "P3", "created_at": CREATED}))["due_at"]
        from_status = rows(tool_cards.cards([lookup("TKT-000001")], "en")[0])["First response due"]
        from_sla_tool = rows(tool_cards.cards([ticket_sla("TKT-000001")], "en")[0])["First response due"]
        both = tool_cards.cards([lookup("TKT-000001"), ticket_sla("TKT-000001")], "en")
        self.assertEqual(len(both), 1)  # one card per ticket
        self.assertEqual(from_status, from_sla_tool)
        self.assertEqual(from_status, tool_cards.when(due, "en"))

    def test_german(self):
        [card] = tool_cards.cards([lookup("tkt-000001")], "de")
        self.assertEqual(rows(card), {
            "Ticket-ID": "TKT-000001", "Status": "Offen", "Priorität": "P3",
            "Erstellt": "Mittwoch, 16.12.2026, 09:32 Uhr (Berliner Zeit)", "Letzte Änderung": "Nicht erfasst",
            "Erste Antwort fällig": "Mittwoch, 16.12.2026, 17:32 Uhr (Berliner Zeit)",
        })

    def test_pending_priority_has_no_deadline(self):
        for calls in ([lookup(self.pending)], [ticket_sla(self.pending)]):
            values = rows(tool_cards.cards(calls, "en")[0])
            self.assertEqual(values["Priority"], "Pending IT review")
            self.assertEqual(values["First response due"], "None yet: IT sets the priority first")

    def test_unknown_ticket(self):
        [card] = tool_cards.cards([lookup("TKT-000404")], "en")
        self.assertEqual((card.kind, card.rows), ("not_found", []))
        self.assertEqual(card.note, "No ticket was found with the ID TKT-000404.")

    def test_fixture_keeps_its_last_update_and_gets_no_invented_sla(self):
        values = rows(tool_cards.cards([lookup("TEST-1001")], "en")[0])
        self.assertEqual(values["Last update"], "10 Dec 2026")
        self.assertEqual(values["Status"], "In Bearbeitung")  # stored text, shown as it is
        self.assertEqual(values["First response due"], "Not available")  # no creation time, so no deadline
        self.assertNotIn("Created", values)

    def test_missing_values_are_never_guessed(self):
        call = {"name": "lookup_ticket_status", "args": {},
                "result": json.dumps({"found": True, "ticket_id": "TKT-000007"})}
        self.assertEqual(rows(tool_cards.cards([call], "en")[0]), {
            "Ticket ID": "TKT-000007", "Status": "Not recorded", "Priority": "Not recorded",
            "Last update": "Not recorded", "First response due": "Not available"})


class OtherCardsTest(unittest.TestCase):
    def test_sla_and_priority_cards(self):
        sla = {"name": "calculate_sla_deadline", "args": {},
               "result": calculate_sla_deadline.invoke({"priority": "P2", "created_at": "2026-12-18T17:00"})}
        broken = {"name": "calculate_sla_deadline", "args": {}, "result": json.dumps({"error": "bad time"})}
        priority = {"name": "classify_ticket_priority", "args": {},
                    "result": json.dumps({"status": "needs_clarification", "priority": None, "rule_id": None,
                                          "source": None, "missing_fields": ["impact", "urgency"]})}
        decided = {"name": "classify_ticket_priority", "args": {},
                   "result": json.dumps({"status": "classified", "priority": "P3", "rule_id": "M-1",
                                         "source": "matrix", "missing_fields": []})}
        unknown = {"name": "something_else", "args": {}, "result": "{}"}
        sla_card, broken_card, need_card, decided_card = tool_cards.cards(
            [sla, broken, priority, decided, unknown], "de")
        self.assertEqual(rows(sla_card)["Priorität"], "P2")
        self.assertIn("Berliner Zeit", rows(sla_card)["Erste Antwort fällig"])
        self.assertEqual((broken_card.rows, broken_card.note),
                         ([], "Aus diesen Angaben ließ sich keine Frist berechnen."))
        self.assertEqual(rows(need_card)["Noch benötigt"], "wer betroffen ist, wie stark die Arbeit gestört ist")
        self.assertEqual(rows(decided_card), {"Priorität": "P3"})  # no rule IDs or sources for the employee


class CardIsTheAnswerTest(TempTickets):
    def test_only_successful_ticket_and_sla_cards_replace_the_sentence(self):
        found = tool_cards.cards([lookup("TKT-000001")], "en")
        pending = tool_cards.cards([ticket_sla(self.pending)], "en")
        missing = tool_cards.cards([lookup("TKT-000404")], "en")
        mixed = tool_cards.cards([lookup("TKT-000001"), lookup("TKT-000404")], "en")
        sla = tool_cards.cards([{"name": "calculate_sla_deadline", "args": {}, "result": calculate_sla_deadline.invoke(
            {"priority": "P2", "created_at": "2026-12-18T17:00"})}], "en")
        sla_error = tool_cards.cards([{"name": "calculate_sla_deadline", "args": {},
                                       "result": json.dumps({"error": "bad time"})}], "en")
        priority = tool_cards.cards([{"name": "classify_ticket_priority", "args": {}, "result": json.dumps(
            {"status": "classified", "priority": "P3", "missing_fields": []})}], "en")
        self.assertTrue(tool_cards.card_is_the_answer("ticket", found))
        self.assertTrue(tool_cards.card_is_the_answer("sla", found))
        self.assertTrue(tool_cards.card_is_the_answer("sla", pending))  # pending review is a result too
        self.assertTrue(tool_cards.card_is_the_answer("sla", sla))
        self.assertFalse(tool_cards.card_is_the_answer("ticket", missing))  # not found: keep the sentence
        self.assertFalse(tool_cards.card_is_the_answer("ticket", mixed))
        self.assertFalse(tool_cards.card_is_the_answer("sla", sla_error))
        self.assertFalse(tool_cards.card_is_the_answer("sla", []))  # a clarification question has no card
        self.assertFalse(tool_cards.card_is_the_answer("priority", priority))
        self.assertFalse(tool_cards.card_is_the_answer("rag", found))


class FakeAssistant:
    """A ticket-path reply with the real tool results for the asked ticket ID."""

    def __init__(self, collection=None, callbacks=None):
        pass

    def handle_message(self, message):
        if "boom" in message:
            raise RuntimeError("backend down")
        if message == "When is my deadline?":
            return {"path": "sla", "answer": "Bitte nennen Sie die Ticket-ID oder Priorität und Zeitpunkt.",
                    "tool_calls": []}
        if message.startswith("Docs"):
            return {"path": "rag", "answer": "Die Führungskraft stellt den Antrag [1].",
                    "sources": ["EMP-003.1 (v1.0)"], "search_query": message, "retrieved": []}
        ticket_id = message.split()[-1].rstrip("?")
        path = "sla" if message.startswith("SLA") else "ticket"
        calls = [ticket_sla(ticket_id)] if path == "sla" else [lookup(ticket_id), ticket_sla(ticket_id)]
        return {"path": path, "answer": f"Hier ist der Stand zu {ticket_id}.", "tool_calls": calls}


class EmployeeChatTest(TempTickets):
    def setUp(self):
        super().setUp()
        for patcher in (mock.patch.object(assistant, "Assistant", FakeAssistant),
                        mock.patch.object(socket.socket, "connect", no_network),
                        mock.patch.object(socket.socket, "connect_ex", no_network_ex)):
            patcher.start()
            self.addCleanup(patcher.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        self.at = AppTest.from_file(APP, default_timeout=60).run()

    def shown(self):
        return " ".join(e.value for kind in ("markdown", "caption", "text", "info", "error") for e in getattr(self.at, kind))

    def assert_no_raw_json(self):
        self.assertEqual((len(self.at.json), len(self.at.code)), (0, 0))
        text = self.shown()
        for raw in ('{"', '"found"', "ticket_id", "due_at", "holidays_applied", "Arguments",
                    "Tool: ", "lookup_ticket_status", "calculate_sla"):
            self.assertNotIn(raw, text)
        # No diagnostics expander; the screenshot and voice search panels are the page's only expanders.
        panels = {*ui_text.TEXT["shot_search"].values(), *ui_text.TEXT["voice_search"].values()}
        self.assertEqual([e.label for e in self.at.expander if e.label not in panels], [])

    def test_employee_sees_a_card_and_never_raw_json(self):
        self.at.chat_input[0].set_value("Wie ist der Status von TKT-000001?").run()
        self.assertFalse(self.at.exception)
        self.assert_no_raw_json()
        text = self.shown()
        for value in ("**Ticket TKT-000001**", "Status: **Open**", "Priority: **P3**",
                      "Last update: **Not recorded**", "First response due: **Wednesday, 16 Dec 2026, 17:32"):
            self.assertIn(value, text)

        self.at.segmented_control(key="lang").set_value("de").run()  # the history follows the language
        self.assert_no_raw_json()
        self.assertIn("Erste Antwort fällig: **Mittwoch, 16.12.2026, 17:32 Uhr", self.shown())

    def test_unknown_ticket_card(self):
        self.at.chat_input[0].set_value("Status von TKT-000404?").run()
        self.assert_no_raw_json()
        self.assertIn("No ticket was found with the ID TKT-000404.", self.shown())
        self.assertIn("Hier ist der Stand zu TKT-000404.", self.shown())  # not a success: the sentence stays

    def test_the_card_is_the_only_answer_for_status_and_sla_in_both_languages(self):
        for question in ("Wie ist der Status von TKT-000001?", "SLA for TKT-000001?"):
            self.at.chat_input[0].set_value(question).run()
            self.assertFalse(self.at.exception)
        for language, due in (("en", "First response due: **Wednesday, 16 Dec 2026, 17:32"),
                              ("de", "Erste Antwort fällig: **Mittwoch, 16.12.2026, 17:32 Uhr")):
            self.at.segmented_control(key="lang").set_value(language).run()
            text = self.shown()
            self.assertNotIn("Hier ist der Stand", text)  # the model's duplicate sentence is hidden
            self.assertEqual(text.count(due), 2)  # one card per reply
            self.assertIn("Path: Ticket lookup", text)  # each reply still shows its path
            self.assertIn("Path: SLA deadline", text)

    def test_errors_clarifications_and_rag_keep_their_text(self):
        for question in ("When is my deadline?", "boom", "Docs: who requests my access?"):
            self.at.chat_input[0].set_value(question).run()
        text = self.shown()
        self.assertIn("Bitte nennen Sie die Ticket-ID oder Priorität und Zeitpunkt.", text)
        self.assertIn("Die Führungskraft stellt den Antrag [1].", text)
        self.assertIn("EMP-003.1 (v1.0)", text)
        self.assertEqual(len(self.at.error), 1)

    def test_raw_diagnostics_only_for_signed_in_it(self):
        self.at.session_state[demo_auth.SIGNED_IN_KEY] = True  # as set by demo_auth.sign_in()
        self.at.chat_input[0].set_value("Wie ist der Status von TKT-000001?").run()
        self.assertFalse(self.at.exception)
        self.assertEqual([e.label for e in self.at.expander], ["Search with screenshots", "Voice search", "Diagnostics (IT only)"])
        raw = [json.loads(e.proto.body) for e in self.at.json]
        self.assertIn({"found": True, "ticket_id": "TKT-000001", "status": "open", "priority": "P3",
                       "created_at": CREATED}, raw)
        self.assertIn("Status: **Open**", self.shown())  # IT sees the same card as well
        self.assertNotIn("Hier ist der Stand", self.shown())

        self.at.session_state[demo_auth.SIGNED_IN_KEY] = False  # signed out: gone again
        self.at.run()
        self.assert_no_raw_json()


if __name__ == "__main__":
    unittest.main()
