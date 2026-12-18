"""End-to-end flow for one pending-priority ticket, with a temporary database.

1. Save from the New ticket form (AppTest) with "who is affected" answered Unknown.
2. Look up the TKT ID (lookup_ticket_status and calculate_sla_deadline_for_ticket,
   the tools the chat uses): no priority, no SLA deadline.
3. Find the same ID in the IT review queue (ticket_admin.py pending).
4. Set P2 with ticket_admin.py set-priority.
5. Look up the same ID again: P2, no longer queued, SLA from the original time.

The store's clock is pinned to Fri 18.12.2026 17:00 Berlin only while the form
saves, so the ticket gets that creation time through the app's normal code.
The SLA tool's holiday list is empty. Expected first response: Monday
21.12.2026 09:00 Berlin. No model, API key or network; the real
storage/tickets.db is never touched.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_flow_pending_priority -v
"""

import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from main import sla_tool
from tickets import ticket_store
from tickets import ticket_tool
from tests.priority_form_presets import answer_priority
from tests.test_pending_priority import APP, DESCRIPTION, ROOT, TITLE
from tickets.ticket_sla_tool import calculate_sla_deadline_for_ticket
from tickets.ticket_store import BERLIN, DEFAULT_DB, PRIORITY_PENDING, TicketStore

CREATED = datetime(2026, 12, 18, 17, 0, tzinfo=BERLIN)  # Friday, after business hours
CREATED_ISO = "2026-12-18T17:00:00+01:00"


class PinnedClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return CREATED if tz is None else CREATED.astimezone(tz)


class PendingPriorityFlowTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.real_db_existed = DEFAULT_DB.exists()
        self.results = []

    def step(self, name, check):
        try:
            detail = check()
            self.results.append((name, "PASS", detail))
        except Exception as err:  # noqa: BLE001 - recorded per step, reported at the end
            self.results.append((name, "FAIL", f"{type(err).__name__}: {err}"))

    def admin(self, *args):
        done = subprocess.run([sys.executable, "-m", "tickets.ticket_admin", "--db", str(self.db), *args],
                              capture_output=True, text=True, encoding="utf-8", cwd=ROOT, check=False)
        return done.returncode, done.stdout.strip(), done.stderr.strip()

    def lookup(self, ticket_id):
        return json.loads(ticket_tool.lookup_ticket_status.invoke({"ticket_id": ticket_id}))

    def sla(self, ticket_id):
        return json.loads(calculate_sla_deadline_for_ticket.invoke({"ticket_id": ticket_id}))

    def test_pending_ticket_end_to_end(self):
        state = {}

        def save_from_form():
            assert sla_tool.DEMO_HOLIDAYS == [], sla_tool.DEMO_HOLIDAYS
            with mock.patch.object(ticket_store, "datetime", PinnedClock):
                at = AppTest.from_file(APP, default_timeout=60).run()
                at.button(key="open_new_ticket").click().run()
                at.text_input(key="ticket_title").set_value(TITLE)
                at.text_area(key="ticket_description").set_value(DESCRIPTION)
                answer_priority(at, "pending")
                at.run()
                assert not self.db.exists(), "saved before clicking Save"
                at.button(key="save_ticket").click().run()
            assert not at.exception, at.exception
            ticket_id = at.session_state["new_ticket_id"]
            shown = " ".join(m.value for m in at.success)
            assert ticket_id in shown, shown
            assert "pending IT review" in " ".join(m.value for m in at.info)
            with TicketStore(self.db) as store:
                ticket = store.get_ticket(ticket_id)
            assert ticket["priority"] is None and ticket["priority_status"] == PRIORITY_PENDING, ticket
            assert ticket["created_at"] == CREATED_ISO, ticket["created_at"]
            state["id"] = ticket_id
            return f"{ticket_id} shown after Save; stored priority None, pending_review, created_at {CREATED_ISO}"

        def lookup_pending():
            found = self.lookup(state["id"])
            assert found["found"] and found["priority"] is None, found
            assert found["priority_status"] == PRIORITY_PENDING, found
            due = self.sla(state["id"])
            assert due["deadline"] is None and "due_local" not in due, due
            return f"lookup: priority None, {found['priority_status']}; SLA: deadline None"

        def in_queue():
            code, out, err = self.admin("pending")
            assert code == 0, err
            assert out.splitlines() == ["1 ticket(s) pending priority review:", f"{state['id']}  {CREATED_ISO}"], out
            assert TITLE not in out and DESCRIPTION not in out
            return f"queue lists only {state['id']}  {CREATED_ISO} (no ticket text)"

        def set_p2():
            code, out, err = self.admin("set-priority", state["id"], "P2")
            assert code == 0, err
            assert out == f"{state['id']}: priority set to P2.", out
            return out

        def lookup_after():
            found = self.lookup(state["id"])
            assert found == {"found": True, "ticket_id": state["id"], "status": "open", "priority": "P2",
                             "created_at": CREATED_ISO}, found
            code, out, _ = self.admin("pending")
            assert code == 0 and out == "No tickets pending priority review.", out
            due = self.sla(state["id"])
            assert (due["priority"], due["created_at"]) == ("P2", CREATED_ISO), due
            assert (due["due_weekday"], due["due_local"]) == ("Montag", "21.12.2026 09:00"), due
            return (f"lookup: P2, created_at {CREATED_ISO}; queue empty; "
                    f"SLA due {due['due_weekday']} {due['due_local']}")

        steps = [("1. Save from form with impact Unknown", save_from_form),
                 ("2. Lookup: no priority, no SLA", lookup_pending),
                 ("3. Same ID in IT review queue", in_queue),
                 ("4. Set P2 with ticket_admin.py", set_p2),
                 ("5. Lookup: P2, not queued, SLA from original time", lookup_after)]
        for name, check in steps:
            if self.results and self.results[-1][1] == "FAIL":
                self.results.append((name, "FAIL", "not run: an earlier step failed"))
                continue
            self.step(name, check)

        assert DEFAULT_DB.exists() == self.real_db_existed, "the real ticket database was touched"
        print()
        for name, verdict, detail in self.results:
            print(f"{verdict}  {name}: {detail}")
        self.assertTrue(all(v == "PASS" for _, v, _ in self.results), self.results)


if __name__ == "__main__":
    unittest.main()
