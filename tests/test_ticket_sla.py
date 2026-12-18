"""SLA deadline from a saved TKT- ticket ID, with a temporary SQLite database.

- Tool tests call calculate_sla_deadline_for_ticket directly (no model, no key).
- Chat tests send messages through the Streamlit chat (AppTest, real backend:
  router + tool-calling model). They need OPENROUTER_API_KEY and are skipped
  without it.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_ticket_sla -v
"""

import json
import re
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from tickets import ticket_tool
from main.search_chunks import read_setting
from main.sla_tool import calculate_sla_deadline
from tickets.ticket_sla_tool import calculate_sla_deadline_for_ticket
from tickets.ticket_store import TicketStore

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
HAS_KEY = bool(read_setting("OPENROUTER_API_KEY", required=False))
CREATED = datetime(2026, 12, 18, 17, 0)  # naive: Berlin time
DUE_DATE = re.compile(r"21\.12\.2026|21\. Dezember 2026|21 December 2026|December 21, 2026")


class TempTicketDb(unittest.TestCase):
    """A temporary database with one P2 ticket created on 18.12.2026 17:00 Berlin time."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "tickets.db"
        with TicketStore(self.db) as store:
            self.ticket_id = store.create_ticket(
                "VPN bricht ab", "Die VPN-Verbindung bricht alle zehn Minuten ab.", "P2", CREATED
            )
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self._tmp.cleanup()  # fails on Windows if a connection was left open


class TicketSlaToolTest(TempTicketDb):
    def sla(self, ticket_id):
        return json.loads(calculate_sla_deadline_for_ticket.invoke({"ticket_id": ticket_id}))

    def test_saved_ticket_uses_stored_values_and_existing_calculation(self):
        result = self.sla(self.ticket_id)
        expected = json.loads(calculate_sla_deadline.invoke({"priority": "P2", "created_at": "2026-12-18T17:00"}))
        self.assertEqual(result, {"found": True, "ticket_id": self.ticket_id, **expected})
        self.assertEqual((result["due_weekday"], result["due_local"]), ("Montag", "21.12.2026 09:00"))
        self.assertEqual(result["created_at"], "2026-12-18T17:00:00+01:00")

    def test_unknown_or_unsupported_ids_are_not_found(self):
        for ticket_id in ("TKT-999999", "TKT-abc", "TEST-1001", ""):
            self.assertEqual(self.sla(ticket_id), {"found": False, "ticket_id": ticket_id}, ticket_id)


@unittest.skipUnless(HAS_KEY, "OPENROUTER_API_KEY is not set")
class TicketSlaChatTest(TempTicketDb):
    def ask_chat(self, message):
        at = AppTest.from_file(APP, default_timeout=180).run()
        at.chat_input[0].set_value(message).run()
        self.assertFalse(at.exception)
        reply = at.session_state["messages"][-1]["reply"]
        self.assertNotIn("error", reply)
        shown = " ".join(m.value for m in at.markdown)
        return reply, shown

    def test_deadline_from_saved_id_alone(self):
        reply, shown = self.ask_chat(f"Bis wann muss die erste Antwort auf mein Ticket {self.ticket_id} kommen?")
        self.assertEqual(reply["path"], "sla")
        calls = [c for c in reply["tool_calls"] if c["name"] == "calculate_sla_deadline_for_ticket"]
        self.assertEqual(len(calls), 1, reply["tool_calls"])
        self.assertEqual(calls[0]["args"]["ticket_id"].upper(), self.ticket_id)
        result = json.loads(calls[0]["result"])
        self.assertEqual((result["priority"], result["due_local"]), ("P2", "21.12.2026 09:00"))
        self.assertRegex(reply["answer"], DUE_DATE)  # the model may write the date out
        self.assertIn("09:00", reply["answer"])
        # The employee sees the localized card as the whole answer (tool_cards.card_is_the_answer).
        self.assertIn("First response due: **Monday, 21 Dec 2026, 09:00 (Berlin time)**", shown)
        self.assertNotIn(reply["answer"], shown)

    def test_unknown_id_says_not_found(self):
        reply, shown = self.ask_chat("Bis wann muss die erste Antwort auf mein Ticket TKT-999999 kommen?")
        self.assertEqual(reply["path"], "sla")
        self.assertTrue(reply["tool_calls"], "no tool was called")
        self.assertTrue(all(not json.loads(c["result"]).get("found", True) for c in reply["tool_calls"]))
        answer = reply["answer"].lower()
        self.assertTrue("nicht gefunden" in answer or "kein ticket" in answer, reply["answer"])
        self.assertNotRegex(reply["answer"], DUE_DATE)
        self.assertNotIn("09:00", reply["answer"])
        self.assertIn("TKT-999999", shown)


if __name__ == "__main__":
    unittest.main()
