"""AppTest tests for Department: the employee New ticket form and the IT queue.

Temporary SQLite files only; no model or network is used. The department is
chosen by the employee (default Unknown) and never changes priority or SLA.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_app_department -v
"""

import os
import re
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from tickets import ticket_store
from tickets import ticket_tool
from tests.priority_form_presets import answer_priority
from tests.test_it_demo_app import signed_in_it_page
from tickets.ticket_store import TicketStore

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "employee_app.py")
TICKET_ID = re.compile(r"TKT-\d{6}")


class EmployeeFormTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)

    def open_form(self, lang="en"):
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["lang"] = lang
        at.run()
        at.button(key="open_new_ticket").click().run()
        self.assertFalse(at.exception)
        return at

    def save(self, at, department=None):
        at.text_input(key="ticket_title").set_value("CRM-Zugang fehlt")
        at.text_area(key="ticket_description").set_value("Ich kann das CRM nicht öffnen.")
        if department:
            at.segmented_control(key="ticket_department").set_value(department)
        answer_priority(at, "P2")
        at.run()
        at.button(key="save_ticket").click().run()
        self.assertFalse(at.exception)
        ticket_id = TICKET_ID.search(at.success[0].value).group(0)
        with TicketStore(self.db, read_only=True) as store:
            return store.get_ticket(ticket_id)

    def test_options_in_english_and_german(self):
        for lang, label, options in (
                ("en", "Department", ["Sales", "Marketing", "HR", "Unknown"]),
                ("de", "Abteilung", ["Vertrieb", "Marketing", "Personalabteilung (HR)", "Unbekannt"])):
            at = self.open_form(lang)
            control = at.segmented_control(key="ticket_department")
            self.assertEqual((control.label, control.options), (label, options), lang)
            self.assertEqual(control.value, "unknown")  # neutral default, nothing inferred

    def test_save_sales_ticket(self):
        at = self.open_form()
        ticket = self.save(at, "sales")
        self.assertEqual((ticket["department"], ticket["priority"]), ("sales", "P2"))  # priority from the answers
        self.assertIn("Department: Sales", [c.value for c in at.caption])
        self.assertNotIn("sales", ticket["ticket_id"].lower())

    def test_untouched_is_saved_as_unknown(self):
        ticket = self.save(self.open_form())
        self.assertEqual(ticket["department"], "unknown")

    def test_status_tool_does_not_show_department(self):
        with TicketStore(self.db) as store:
            ticket_id = store.create_ticket("A", "a", "P3", department="hr")
        result = ticket_tool.lookup_ticket_status.invoke({"ticket_id": ticket_id})
        self.assertNotIn("department", result)  # the employee chat output is unchanged


class ItQueueDepartmentTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"
        env = mock.patch.dict(os.environ, {ticket_store.DB_ENV: str(self.db)})
        env.start()
        self.addCleanup(env.stop)

    def seed_older_then_new(self):
        """One ticket from before departments, then the database is opened (migrated) for new ones."""
        conn = sqlite3.connect(self.db)
        conn.executescript(ticket_store.TICKETS_TABLE.replace(ticket_store.DEPARTMENT_COLUMN + ",", ""))
        conn.execute("INSERT INTO tickets (title, description, priority, created_at) VALUES ('Alt', 'alt', 'P3', ?)",
                     ((datetime.now(ticket_store.BERLIN) - timedelta(minutes=5)).isoformat(timespec="seconds"),))
        conn.commit()
        conn.close()
        now = datetime.now(ticket_store.BERLIN)
        with TicketStore(self.db) as store:
            store.create_ticket("CRM", "crm", "P2", now, department="sales")                       # 2
            store.create_ticket("Kampagne", "x", "P1", now, department="marketing")                # 3
            store.create_ticket("Gehalt", "x", None, now, priority_pending=True, department="sales")  # 4
            store.create_ticket("Urlaub", "x", "P4", now, department="hr")                         # 5

    def page(self, department=None):
        at = signed_in_it_page()
        if department:
            at.query_params["department"] = department
        at.run()
        self.assertFalse(at.exception)
        return at

    def entry_text(self, at, prefix, ticket_id):
        return " ".join(m.value for m in at.get_by_key(f"{prefix}_{ticket_id}").markdown)

    def test_badges_and_older_ticket_is_unknown(self):
        self.seed_older_then_new()
        at = self.page()
        self.assertEqual([b.key for b in at.sidebar.button],
                         ["open_TKT-000003", "open_TKT-000002", "open_TKT-000001", "open_TKT-000005", "open_TKT-000004"])
        for prefix, ticket_id, label in (("queue", "TKT-000001", "Unknown"), ("queue", "TKT-000002", "Sales"),
                                         ("queue", "TKT-000003", "Marketing"), ("queue", "TKT-000005", "HR"),
                                         ("awaiting", "TKT-000004", "Sales")):
            self.assertIn(label, self.entry_text(at, prefix, ticket_id), ticket_id)

    def test_filter_by_department(self):
        self.seed_older_then_new()
        at = self.page()
        at.segmented_control(key="department").set_value("Sales").run()
        self.assertEqual([b.key for b in at.sidebar.button], ["open_TKT-000002", "open_TKT-000004"])
        self.assertEqual(self.page("Sales").sidebar.button[0].key, "open_TKT-000002")  # ?department=Sales
        self.assertEqual(len(self.page("sales").sidebar.button), 5)  # not a label: no filter, nothing hidden

        at = self.page("Unknown")  # opened by URL; the older ticket counts as Unknown
        self.assertEqual([b.key for b in at.sidebar.button], ["open_TKT-000001"])
        self.assertIn("None in this department.", [c.value for c in at.sidebar.caption])

        at = self.page("Marketing")
        at.button(key="open_TKT-000003").click().run()  # the filter stays, the detail opens
        self.assertEqual(at.main.subheader[0].value, "TKT-000003")
        self.assertIn("**Department:** Marketing", at.get_by_key("ticket_fields").markdown[0].value)
        self.assertEqual({m.label: m.value for m in at.main.metric}["Priority"], "P1")

    def test_read_only_view_of_an_older_database(self):
        conn = sqlite3.connect(self.db)
        conn.executescript(ticket_store.TICKETS_TABLE.replace(ticket_store.DEPARTMENT_COLUMN + ",", ""))
        conn.execute("INSERT INTO tickets (title, description, priority, created_at) "
                     "VALUES ('Alt', 'alt', 'P3', '2026-12-16T09:00:00+01:00')")
        conn.commit()
        conn.close()
        at = self.page()
        self.assertIn("Unknown", self.entry_text(at, "queue", "TKT-000001"))
        conn = sqlite3.connect(self.db)
        try:  # the IT page did not migrate the file
            self.assertNotIn("department", [r[1] for r in conn.execute("PRAGMA table_info(tickets)")])
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
