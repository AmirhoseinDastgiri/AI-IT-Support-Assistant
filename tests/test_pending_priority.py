"""Pending-priority tickets ("Priorität unklar"), with temporary SQLite files.

- Store: save with no priority, reopen, the IT queue, setting the priority
  later, rejected combinations, migration of a database from before this change.
- Tools: lookup_ticket_status and calculate_sla_deadline_for_ticket for a
  pending ticket (no model, no key): no priority, no deadline.
- App (AppTest, no model): Save in New ticket with who is affected Unknown; the
  button shown after a needs_clarification priority reply (fake backend).
- Admin command: exactly one pending entry, IDs and times only.
- Chat tests through the real backend need OPENROUTER_API_KEY and are skipped
  without it.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_pending_priority -v
"""

import io
import json
import re
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

from main import assistant
from tickets import ticket_admin
from tickets import ticket_tool
from tests.priority_form_presets import answer_priority
from main.search_chunks import read_setting
from tickets.ticket_sla_tool import calculate_sla_deadline_for_ticket
from tickets.ticket_store import PRIORITY_PENDING, SCHEMA, TicketStore

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "employee_app.py")
HAS_KEY = bool(read_setting("OPENROUTER_API_KEY", required=False))
CREATED = datetime(2026, 12, 18, 17, 0)  # naive: Berlin time
CREATED_ISO = "2026-12-18T17:00:00+01:00"
TITLE = "Laptop sehr langsam"
DESCRIPTION = "Mein Laptop ist seit gestern extrem langsam. Geheimwort-Zeile 4711."
DUE = re.compile(r"\d{2}\.\d{2}\.\d{4}|\d{1,2}\. (Dezember|Januar)|\d{1,2}:\d{2}")

OLD_SCHEMA = """
CREATE TABLE tickets (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, description TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('P1', 'P2', 'P3', 'P4')),
    created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open');
"""  # plus the unchanged ticket_images table from ticket_store.SCHEMA


class TempDb(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "tickets.db"

    def tearDown(self):
        self._tmp.cleanup()  # fails on Windows if a connection was left open


class PendingStoreTest(TempDb):
    def test_save_reopen_and_queue(self):
        with TicketStore(self.db) as store:
            normal = store.create_ticket("Drucker", "Drucker offline", "P3", CREATED)
            pending = store.create_ticket(TITLE, DESCRIPTION, None, CREATED, priority_pending=True)
        self.assertEqual((normal, pending), ("TKT-000001", "TKT-000002"))  # normal TKT IDs
        with TicketStore(self.db) as store:
            ticket = store.get_ticket(pending)
            queue = store.list_pending_review()
            self.assertEqual(store.get_ticket(normal)["priority_status"], "set")
        self.assertEqual((ticket["priority"], ticket["priority_status"], ticket["created_at"], ticket["status"]),
                         (None, PRIORITY_PENDING, CREATED_ISO, "open"))
        self.assertEqual(queue, [{"ticket_id": pending, "created_at": CREATED_ISO}])

    def test_set_priority_keeps_id_and_creation_time(self):
        with TicketStore(self.db) as store:
            pending = store.create_ticket(TITLE, DESCRIPTION, None, CREATED, priority_pending=True)
            normal = store.create_ticket("Drucker", "Drucker offline", "P3", CREATED)
            self.assertFalse(store.set_priority(normal, "P1"))  # only pending tickets change
            self.assertTrue(store.set_priority(pending.lower(), "p2"))
            self.assertFalse(store.set_priority(pending, "P1"))  # no longer pending
            self.assertFalse(store.set_priority("TKT-999999", "P1"))
            with self.assertRaises(ValueError):
                store.set_priority(normal, "P5")
            ticket = store.get_ticket(pending)
            self.assertEqual(store.list_pending_review(), [])
            self.assertEqual(store.get_ticket(normal)["priority"], "P3")
        self.assertEqual((ticket["ticket_id"], ticket["priority"], ticket["priority_status"], ticket["created_at"]),
                         (pending, "P2", "set", CREATED_ISO))

    def test_rejected_combinations_save_nothing(self):
        with TicketStore(self.db) as store:
            with self.assertRaises(ValueError):
                store.create_ticket(TITLE, DESCRIPTION, "P2", priority_pending=True)
            with self.assertRaises(ValueError):
                store.create_ticket(TITLE, DESCRIPTION, None)  # no priority without the flag
            for priority, status in ((None, "set"), ("P2", PRIORITY_PENDING), ("P2", "other")):
                with self.assertRaises(sqlite3.IntegrityError), store._conn:
                    store._conn.execute(
                        "INSERT INTO tickets (title, description, priority, priority_status, created_at) "
                        "VALUES ('t', 'd', ?, ?, '2026-12-18T17:00:00+01:00')", (priority, status))
            self.assertIsNone(store.get_ticket("TKT-000001"))

    def test_migrates_database_from_before_pending_priorities(self):
        conn = sqlite3.connect(self.db)
        conn.executescript(OLD_SCHEMA + SCHEMA[SCHEMA.index("CREATE TABLE IF NOT EXISTS ticket_images"):])
        conn.execute("INSERT INTO tickets (title, description, priority, created_at) VALUES "
                     "('Alt', 'alter Eintrag', 'P2', ?)", (CREATED_ISO,))
        conn.execute("INSERT INTO tickets (title, description, priority, created_at) VALUES "
                     "('Weg', 'gelöscht', 'P4', ?)", (CREATED_ISO,))
        conn.execute("INSERT INTO ticket_images (ticket_seq, position, filename, mime_type, size_bytes, data) "
                     "VALUES (1, 1, 'a.png', 'image/png', 4, x'89504E47')")
        conn.execute("DELETE FROM tickets WHERE seq = 2")
        conn.commit()
        conn.close()

        with TicketStore(self.db) as store:
            old = store.get_ticket("TKT-000001")
            images = store.get_ticket_images("TKT-000001")
            new = store.create_ticket(TITLE, DESCRIPTION, None, CREATED, priority_pending=True)
        self.assertEqual((old["priority"], old["priority_status"], old["created_at"]), ("P2", "set", CREATED_ISO))
        self.assertEqual(len(images), 1)
        self.assertEqual(new, "TKT-000003")  # the deleted ID 2 is not reused
        with TicketStore(self.db) as store:  # a second open does not migrate again
            self.assertEqual(store.list_pending_review(), [{"ticket_id": new, "created_at": CREATED_ISO}])


class PendingToolsTest(TempDb):
    def setUp(self):
        super().setUp()
        with TicketStore(self.db) as store:
            self.normal = store.create_ticket("Drucker", "Drucker offline", "P2", CREATED)
            self.pending = store.create_ticket(TITLE, DESCRIPTION, None, CREATED, priority_pending=True)
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_lookup_says_pending_without_contents(self):
        result = json.loads(ticket_tool.lookup_ticket_status.invoke({"ticket_id": self.pending}))
        self.assertEqual(result, {"found": True, "ticket_id": self.pending, "status": "open", "priority": None,
                                  "created_at": CREATED_ISO, "priority_status": PRIORITY_PENDING,
                                  "note": ticket_tool.PENDING_NOTE})
        self.assertNotIn("4711", json.dumps(result))

    def test_lookup_of_p1_to_p4_ticket_is_unchanged(self):
        result = json.loads(ticket_tool.lookup_ticket_status.invoke({"ticket_id": self.normal}))
        self.assertEqual(result, {"found": True, "ticket_id": self.normal, "status": "open", "priority": "P2",
                                  "created_at": CREATED_ISO})

    def test_sla_gives_no_deadline_while_pending(self):
        result = json.loads(calculate_sla_deadline_for_ticket.invoke({"ticket_id": self.pending}))
        self.assertEqual((result["found"], result["priority"], result["priority_status"], result["deadline"]),
                         (True, None, PRIORITY_PENDING, None))
        self.assertNotIn("due_local", result)
        normal = json.loads(calculate_sla_deadline_for_ticket.invoke({"ticket_id": self.normal}))
        self.assertEqual(normal["due_local"], "21.12.2026 09:00")  # P2 still calculated

    def test_sla_after_it_sets_the_priority(self):
        with TicketStore(self.db) as store:
            store.set_priority(self.pending, "P2")
        result = json.loads(calculate_sla_deadline_for_ticket.invoke({"ticket_id": self.pending}))
        self.assertEqual((result["priority"], result["due_local"]), ("P2", "21.12.2026 09:00"))


class PendingAdminCommandTest(TempDb):
    def run_admin(self, *args):
        return subprocess.run([sys.executable, "-m", "tickets.ticket_admin", "--db", str(self.db), *args],
                              capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=False)

    def test_one_pending_entry_ids_and_times_only(self):
        with TicketStore(self.db) as store:
            store.create_ticket("Drucker", "Drucker offline", "P3", CREATED)
            pending = store.create_ticket(TITLE, DESCRIPTION, None, CREATED, priority_pending=True)
        done = self.run_admin("pending")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.splitlines(),
                         ["1 ticket(s) pending priority review:", f"{pending}  {CREATED_ISO}"])
        for content in (TITLE, DESCRIPTION, "4711", "Drucker"):
            self.assertNotIn(content, done.stdout + done.stderr)

        done = self.run_admin("set-priority", pending, "p3")
        self.assertEqual((done.returncode, done.stdout.strip()), (0, f"{pending}: priority set to P3."))
        self.assertEqual(self.run_admin("pending").stdout.strip(), "No tickets pending priority review.")
        self.assertEqual(self.run_admin("set-priority", pending, "P1").returncode, 1)

    def test_missing_database_is_not_created(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(ticket_admin.main(["--db", str(self.db), "pending"], out=out), 0)
        self.assertIn("no tickets are pending", out.getvalue())
        self.assertFalse(self.db.exists())


class PendingAppTest(TempDb):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)

    def saved_rows(self):
        if not self.db.exists():
            return []
        with TicketStore(self.db) as store:
            return [store.get_ticket(f"TKT-{n:06d}") for n in range(1, 10) if store.get_ticket(f"TKT-{n:06d}")]

    def save_and_check(self, at):
        self.assertEqual(self.saved_rows(), [])  # nothing before Save
        at.button(key="save_ticket").click().run()
        self.assertFalse(at.exception)
        rows = self.saved_rows()
        self.assertEqual(len(rows), 1)
        ticket_id = at.session_state["new_ticket_id"]
        self.assertEqual(rows[0]["ticket_id"], ticket_id)
        self.assertEqual((rows[0]["priority"], rows[0]["priority_status"]), (None, PRIORITY_PENDING))
        shown = " ".join(m.value for m in at.markdown) + " ".join(m.value for m in at.success)
        self.assertIn(ticket_id, shown)
        self.assertIn("pending IT review", " ".join(m.value for m in at.info))
        self.assertNotIn("due", " ".join(m.value for m in at.info).lower())
        return rows[0]

    def test_save_with_priority_unclear_option(self):
        at = AppTest.from_file(APP, default_timeout=60).run()
        at.button(key="open_new_ticket").click().run()
        at.text_input(key="ticket_title").set_value(TITLE)
        at.text_area(key="ticket_description").set_value(DESCRIPTION)
        answer_priority(at, "pending")  # who is affected: Unknown
        at.run()
        self.assertFalse(at.exception)
        row = self.save_and_check(at)
        self.assertEqual((row["title"], row["description"]), (TITLE, DESCRIPTION))

    def test_needs_clarification_reply_offers_pending_ticket(self):
        message = "Mein Laptop ist seit gestern extrem langsam, bitte Priorität einschätzen."
        clarification = {"status": "needs_clarification", "priority": None, "missing_fields": ["impact"]}
        classified = {"status": "classified", "priority": "P3", "rule_id": "MATRIX"}

        class FakeAssistant:
            def __init__(self, callbacks=None):  # the app passes its AI usage handler
                pass

            def handle_message(self, text):
                result = clarification if "Laptop" in text else classified
                return {"path": "priority", "answer": "Wie viele Personen sind betroffen?", "tool_calls": [
                    {"name": "classify_ticket_priority", "args": {}, "result": json.dumps(result)}]}

        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        with mock.patch.object(assistant, "Assistant", FakeAssistant):
            at = AppTest.from_file(APP, default_timeout=60).run()
            at.chat_input[0].set_value("Drucker offline für alle, Priorität?").run()  # classified: no button
            self.assertEqual([b for b in at.button if b.key.startswith("pending_ticket_")], [])
            at.chat_input[0].set_value(message).run()
            self.assertFalse(at.exception)
            buttons = [b for b in at.button if b.key.startswith("pending_ticket_")]
            self.assertEqual(len(buttons), 1)
            self.assertEqual(self.saved_rows(), [])  # the button alone saves nothing
            buttons[0].click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.text_area(key="ticket_description").value, message)
            self.assertEqual(self.saved_rows(), [])
            at.text_input(key="ticket_title").set_value(TITLE)
            answer_priority(at, "pending")
            at.run()
            row = self.save_and_check(at)
        self.assertEqual(row["description"], message)


@unittest.skipUnless(HAS_KEY, "OPENROUTER_API_KEY is not set")
class PendingChatTest(TempDb):
    def setUp(self):
        super().setUp()
        with TicketStore(self.db) as store:
            self.pending = store.create_ticket(TITLE, DESCRIPTION, None, CREATED, priority_pending=True)
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)

    def ask_chat(self, message):
        at = AppTest.from_file(APP, default_timeout=180).run()
        at.chat_input[0].set_value(message).run()
        self.assertFalse(at.exception)
        reply = at.session_state["messages"][-1]["reply"]
        self.assertNotIn("error", reply)
        return reply

    def test_status_lookup_says_pending(self):
        reply = self.ask_chat(f"Wie ist der Status von meinem Ticket {self.pending}?")
        self.assertEqual(reply["path"], "ticket")
        results = [json.loads(c["result"]) for c in reply["tool_calls"]]
        self.assertTrue(any(r.get("priority_status") == PRIORITY_PENDING for r in results), reply["tool_calls"])
        answer = reply["answer"].lower()
        self.assertTrue(any(word in answer for word in ("prüf", "unklar", "noch nicht", "ausstehend", "offen")),
                        reply["answer"])
        self.assertNotRegex(reply["answer"], r"\bP[1-4]\b")

    def test_sla_question_gives_no_deadline(self):
        reply = self.ask_chat(f"Bis wann muss die erste Antwort auf mein Ticket {self.pending} kommen?")
        self.assertEqual(reply["path"], "sla")
        for call in reply["tool_calls"]:
            self.assertEqual(call["name"], "calculate_sla_deadline_for_ticket", reply["tool_calls"])
        answer_without_created = re.sub(r"18\.\s?(12\.|Dezember)\s?2026|17:00(\s?Uhr)?", "", reply["answer"])
        self.assertNotRegex(answer_without_created, DUE, reply["answer"])


if __name__ == "__main__":
    unittest.main()
