"""Tests for "ticket_admin.py guide-feedback" with temporary SQLite databases.

Three cases: a ticket with guide feedback, a ticket without, and no such ticket.
The command must be read-only: the database file is byte-for-byte unchanged and
an older database does not get the feedback table. The employee chat tools
(lookup_ticket_status, calculate_sla_deadline_for_ticket) never show feedback.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_ticket_admin_feedback -v
"""

import hashlib
import io
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from tickets import ticket_admin
from tickets import ticket_store
from tickets import ticket_tool
from tickets.ticket_sla_tool import calculate_sla_deadline_for_ticket
from tickets.ticket_store import TicketStore

ROOT = Path(__file__).resolve().parents[1]
CREATED = datetime(2026, 12, 18, 9, 0)
STEP = "Automatische Uhrzeit eingeschaltet, Gerät neu gestartet, neu verbunden."
FEEDBACK = {"guide_id": "NET-002", "section_id": "NET-002.2", "version": "1.0",
            "error_code": "RB-VPN-17", "attempted_step": STEP}


class GuideFeedbackCommandTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"
        with TicketStore(self.db) as store:
            self.with_feedback = store.create_ticket("VPN geht nicht", "RB-VPN-17", "P3", CREATED,
                                                     guide_feedback=dict(FEEDBACK))
            self.without = store.create_ticket("Drucker", "Drucker offline", "P4", CREATED)

    def fingerprint(self):
        data = self.db.read_bytes()
        return hashlib.sha256(data).hexdigest(), self.db.stat().st_mtime_ns

    def admin(self, *args):
        """Run the command in-process; return (exit code, output lines). The file must not change."""
        before = self.fingerprint() if self.db.exists() else None
        out = io.StringIO()
        code = ticket_admin.main(["--db", str(self.db), *args], out=out)
        after = self.fingerprint() if self.db.exists() else None
        self.assertEqual(before, after, "the read-only command changed the database file")
        return code, out.getvalue().splitlines()

    def test_ticket_with_feedback(self):
        code, lines = self.admin("guide-feedback", self.with_feedback.lower())  # ID is case-insensitive
        print("\n" + "\n".join(lines))
        self.assertEqual(code, 0)
        self.assertEqual(lines, [
            f"{self.with_feedback}: guide feedback",
            "Error code: RB-VPN-17",
            "Guide:      NET-002, section NET-002.2, version 1.0",
            f"Tried step: {STEP}",
            "Outcome:    still not fixed after trying the step",
        ])

    def test_ticket_without_feedback(self):
        code, lines = self.admin("guide-feedback", self.without)
        self.assertEqual((code, lines), (0, [f"{self.without}: no guide feedback was saved with this ticket."]))

    def test_ticket_does_not_exist(self):
        for ticket_id in ("TKT-000099", "nonsense", "TKT-"):
            code, lines = self.admin("guide-feedback", ticket_id)
            self.assertEqual((code, lines), (1, [f"No ticket with ID {ticket_id.upper()}."]), ticket_id)

    def test_missing_database_is_not_created(self):
        missing = Path(self._tmp.name) / "none" / "tickets.db"
        out = io.StringIO()
        self.assertEqual(ticket_admin.main(["--db", str(missing), "guide-feedback", "TKT-000001"], out=out), 1)
        self.assertEqual(out.getvalue().strip(), "No ticket with ID TKT-000001.")
        self.assertFalse(missing.parent.exists())

    def test_command_line(self):
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        done = subprocess.run([sys.executable, "-m", "tickets.ticket_admin", "--db", str(self.db),
                               "guide-feedback", self.with_feedback],
                              capture_output=True, text=True, encoding="utf-8", cwd=ROOT, env=env, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(f"Tried step: {STEP}", done.stdout)


class ReadOnlyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"

    def tables(self):
        conn = sqlite3.connect(self.db)
        try:
            return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        finally:
            conn.close()

    def test_older_database_is_not_migrated(self):
        conn = sqlite3.connect(self.db)  # tickets and images only, from before guide feedback
        conn.executescript(ticket_store.TICKETS_TABLE + ";" + ticket_store.SCHEMA.split(";")[1] + ";")
        conn.execute("INSERT INTO tickets (title, description, priority, created_at) "
                     "VALUES ('Alt', 'alt', 'P2', '2026-12-01T09:00:00+01:00')")
        conn.commit()
        conn.close()
        out = io.StringIO()
        self.assertEqual(ticket_admin.main(["--db", str(self.db), "guide-feedback", "TKT-000001"], out=out), 0)
        self.assertEqual(out.getvalue().strip(), "TKT-000001: no guide feedback was saved with this ticket.")
        self.assertNotIn("ticket_guide_feedback", self.tables())

    def test_read_only_store_refuses_writes(self):
        with TicketStore(self.db) as store:
            store.create_ticket("A", "a", "P1")
        with TicketStore(self.db, read_only=True) as store:
            with self.assertRaises(sqlite3.OperationalError):
                store.create_ticket("B", "b", "P1", guide_feedback=dict(FEEDBACK))
        with self.assertRaises(sqlite3.OperationalError):
            TicketStore(Path(self._tmp.name) / "missing.db", read_only=True)
        self.assertFalse((Path(self._tmp.name) / "missing.db").exists())


class EmployeeChatTest(unittest.TestCase):
    """The chat's ticket tools show status, priority and SLA only, never guide feedback."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        with TicketStore(self.db) as store:
            self.ticket_id = store.create_ticket("VPN geht nicht", "RB-VPN-17", "P3", CREATED,
                                                 guide_feedback=dict(FEEDBACK))

    def test_chat_tools_do_not_show_feedback(self):
        outputs = [ticket_tool.lookup_ticket_status.invoke({"ticket_id": self.ticket_id}),
                   calculate_sla_deadline_for_ticket.invoke({"ticket_id": self.ticket_id})]
        self.assertIn(self.ticket_id, outputs[0])  # the ticket is found
        for output in outputs:
            for value in (STEP, "NET-002", "attempted_step", "still_not_fixed", "guide"):
                self.assertNotIn(value, output)

    def test_chat_modules_never_read_feedback(self):
        for module in ("main/assistant.py", "tickets/ticket_tool.py", "tickets/ticket_sla_tool.py",
                       "main/priority_tool.py", "main/sla_tool.py", "main/answer_question.py"):
            source = (ROOT / module).read_text(encoding="utf-8")
            for name in ("get_guide_feedback", "ticket_guide_feedback"):
                self.assertNotIn(name, source, module)


if __name__ == "__main__":
    unittest.main()
