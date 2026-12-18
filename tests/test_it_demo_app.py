"""AppTest tests for the IT demo page (it_demo_app.py) on a temporary SQLite database.

The database is chosen with IT_SUPPORT_TICKET_DB, the setting the employee app
also reads. Every non-loopback connection fails the test (no model is called),
and the database file must be byte-for-byte unchanged after each view.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_it_demo_app -v
"""

import hashlib
import os
import socket
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from app import demo_auth
from tickets import ticket_store
from tests.test_app_ticket_ocr import no_network, no_network_ex
from tests.test_usage_log import seed_mock_usage
from tickets.ticket_store import TicketStore

ROOT = Path(__file__).resolve().parents[1]
IT_APP = str(ROOT / "app" / "it_demo_app.py")


def signed_in_it_page():
    """The IT page as after the demo IT sign-in (the server-side flag demo_auth.sign_in sets).
    The sign-in itself is tested in test_demo_app.py."""
    at = AppTest.from_file(IT_APP, default_timeout=60)
    at.session_state[demo_auth.SIGNED_IN_KEY] = True
    return at
CREATED = datetime(2026, 12, 18, 17, 0)  # Friday 17:00 Berlin
STEP = "Automatische Uhrzeit eingeschaltet und neu verbunden."
FEEDBACK = {"guide_id": "NET-002", "section_id": "NET-002.2", "version": "1.0",
            "error_code": "RB-VPN-17", "attempted_step": STEP}


class ItPageBase(unittest.TestCase):
    """Temporary database chosen through IT_SUPPORT_TICKET_DB; no tests of its own."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "demo" / "tickets.db"
        env = mock.patch.dict(os.environ, {ticket_store.DB_ENV: str(self.db)})
        env.start()
        self.addCleanup(env.stop)

    def seed(self):
        with TicketStore(self.db) as store:
            self.with_feedback = store.create_ticket("VPN geht nicht", "RB-VPN-17", "P2", CREATED,
                                                     guide_feedback=dict(FEEDBACK))
            self.plain = store.create_ticket("Drucker", "offline", "P4", CREATED)
            self.pending = store.create_ticket("Laptop", "langsam", None, CREATED, priority_pending=True)

    def fingerprint(self):
        return (hashlib.sha256(self.db.read_bytes()).hexdigest(), self.db.stat().st_mtime_ns) \
            if self.db.exists() else None

    def view(self, ticket_id):
        before = self.fingerprint()
        with mock.patch.object(socket.socket, "connect", no_network), \
             mock.patch.object(socket.socket, "connect_ex", no_network_ex):
            at = signed_in_it_page()
            at.query_params["ticket"] = ticket_id
            at.run()
        self.assertFalse(at.exception)
        self.assertEqual(self.fingerprint(), before, "the IT view changed the database")
        return at

    def metrics(self, at):
        return {m.label: m.value for m in at.metric}


class ItDemoPageTest(ItPageBase):
    def test_ticket_with_feedback(self):
        self.seed()
        at = self.view(self.with_feedback.lower())  # opened by URL, case-insensitive
        self.assertEqual(at.subheader[0].value, self.with_feedback)
        # P2, Friday 17:00: 1 business hour left on Friday, 1 on Monday 08:00-09:00.
        self.assertEqual(self.metrics(at), {"Status": "Open", "Priority": "P2",
                                            "First response due": "21.12.2026 09:00"})
        box = at.get_by_key("guide_feedback")
        text = box.markdown[0].value
        for part in ("RB-VPN-17", "NET-002, section NET-002.2, version 1.0",
                     "Still not fixed after trying the step"):
            self.assertIn(part, text)
        self.assertEqual(box.code[0].value, STEP)

    def test_ticket_without_feedback(self):
        self.seed()
        at = self.view(self.plain)
        self.assertEqual(self.metrics(at)["Priority"], "P4")
        self.assertEqual(at.info[0].value, "No guide feedback was saved with this ticket.")

    def test_pending_priority_has_no_deadline(self):
        self.seed()
        at = self.view(self.pending)
        self.assertEqual(self.metrics(at), {"Status": "Open", "Priority": "Pending IT review",
                                            "First response due": "No deadline"})

    def test_unknown_or_malformed_id(self):
        self.seed()
        for ticket_id in ("TKT-000099", "hello"):
            at = self.view(ticket_id)
            self.assertEqual(at.error[0].value, f"No ticket with ID {ticket_id.upper()}.")
            self.assertEqual(len(at.metric), 0)

    def test_missing_database_is_not_created(self):
        at = self.view("TKT-000001")
        self.assertEqual(at.error[0].value, "No ticket with ID TKT-000001.")
        self.assertFalse(self.db.parent.exists())

    def test_empty_id_asks_for_one(self):
        at = signed_in_it_page().run()
        self.assertFalse(at.exception)
        self.assertIn("Enter a ticket ID", at.info[0].value)

    def test_both_apps_use_the_same_setting(self):
        import importlib

        from tickets import ticket_tool
        self.assertEqual(ticket_store.configured_db(), self.db)
        try:
            self.assertEqual(importlib.reload(ticket_tool).TICKET_DB, self.db)
        finally:
            os.environ.pop(ticket_store.DB_ENV)
            importlib.reload(ticket_tool)  # back to the default for other tests
            os.environ[ticket_store.DB_ENV] = str(self.db)


class ItQueuePageTest(ItPageBase):
    """The sidebar queue against the real clock: times are chosen so overdue is certain."""

    def seed_queue(self):
        now = datetime.now(ticket_store.BERLIN)
        with TicketStore(self.db) as store:
            ids = [store.create_ticket("t", "synthetic", "P4", now - timedelta(days=30)),        # 1 overdue
                   store.create_ticket("t", "synthetic", "P1", now - timedelta(minutes=1)),      # 2 due in ~29 min
                   store.create_ticket("t", "synthetic", None, now - timedelta(hours=3),
                                       priority_pending=True),                                    # 3 awaiting
                   store.create_ticket("t", "synthetic", "P3", now, guide_feedback=dict(FEEDBACK)),  # 4
                   store.create_ticket("t", "synthetic", "P1", now - timedelta(hours=2))]        # 5 overdue
        return ids

    def open_page(self):
        before = self.fingerprint()
        with mock.patch.object(socket.socket, "connect", no_network), \
             mock.patch.object(socket.socket, "connect_ex", no_network_ex):
            at = signed_in_it_page().run()
        self.assertFalse(at.exception)
        self.assertEqual(self.fingerprint(), before)
        return at

    def test_queue_order_overdue_and_awaiting(self):
        self.seed_queue()
        at = self.open_page()
        keys = [b.key for b in at.sidebar.button]
        print(f"\nSidebar buttons: {keys}")
        self.assertEqual(keys, ["open_TKT-000005", "open_TKT-000002", "open_TKT-000004", "open_TKT-000001",
                                "open_TKT-000003"])  # P1 earliest due, P1, P3, P4, then awaiting
        for ticket_id, overdue in (("TKT-000005", True), ("TKT-000002", False), ("TKT-000004", False),
                                   ("TKT-000001", True)):
            text = " ".join(m.value for m in at.get_by_key(f"queue_{ticket_id}").markdown)
            self.assertEqual("Overdue" in text, overdue, f"{ticket_id}: {text}")
        awaiting = " ".join(m.value for m in at.get_by_key("awaiting_TKT-000003").markdown)
        self.assertIn("created", awaiting)
        self.assertNotIn("due", awaiting)
        self.assertIn("Enter a ticket ID", at.info[0].value)  # no detail until one is chosen

    def test_click_opens_the_detail_view(self):
        self.seed_queue()
        at = self.open_page()
        before = self.fingerprint()
        at.button(key="open_TKT-000004").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(self.fingerprint(), before)
        self.assertEqual(at.main.subheader[0].value, "TKT-000004")
        self.assertEqual(at.query_params["ticket"], "TKT-000004")  # shareable URL
        self.assertEqual(self.metrics(at)["Priority"], "P3")
        self.assertEqual(at.get_by_key("guide_feedback").code[0].value, STEP)
        self.assertEqual(at.sidebar.button(key="open_TKT-000004").proto.type, "primary")  # marked as open

        at.button(key="open_TKT-000003").click().run()  # an awaiting-priority entry
        self.assertEqual(self.metrics(at)["Priority"], "Pending IT review")

    def test_missing_database_shows_empty_queue_and_creates_nothing(self):
        at = self.open_page()
        self.assertIn("No ticket database yet.", [c.value for c in at.sidebar.caption])
        self.assertFalse(self.db.parent.exists())


class ItUsageViewsTest(ItPageBase):
    """The two AI usage views on mocked usage (two tickets, two Berlin dates)."""

    def setUp(self):
        super().setUp()
        self.seed()  # TKT-000001 (with feedback), TKT-000002, TKT-000003 (pending)
        self.usage_db = self.db.parent / "ai_usage.db"
        seed_mock_usage(self.usage_db)

    def usage_metrics(self, at, key):
        return {m.label: m.value for m in at.get_by_key(f"{key}_metrics").metric}

    def usage_fingerprint(self):
        return hashlib.sha256(self.usage_db.read_bytes()).hexdigest(), self.usage_db.stat().st_mtime_ns

    def test_ticket_detail_usage(self):
        before = self.usage_fingerprint()
        at = self.view("TKT-000001")
        self.assertEqual(self.usage_fingerprint(), before)  # read-only
        metrics = self.usage_metrics(at, "ticket_usage")
        self.assertEqual(metrics, {"Requests": "2", "Model calls": "6", "Cost (USD)": "Incomplete"})
        self.assertIn("1 call(s) reported no cost", at.warning[0].value)
        self.assertIn("Known cost: $0.000340", at.warning[0].value)
        models = at.get_by_key("ticket_usage_models").dataframe[0].value
        self.assertEqual(models.to_dict("records"), [{
            "Model": "openai/gpt-4o-mini", "Calls": 6, "Input tokens": 2510, "Output tokens": 120,
            "Cost (USD)": "missing for 1 call(s); known $0.000340"}])

        at = self.view("TKT-000002")
        self.assertEqual(self.usage_metrics(at, "ticket_usage"),
                         {"Requests": "1", "Model calls": "3", "Cost (USD)": "$0.000200"})
        self.assertFalse(at.warning)

        at = self.view(self.pending)  # TKT-000003: nothing linked
        self.assertIn("No assistant requests are linked to this ticket.", [i.value for i in at.info])

    def test_daily_rag_tab(self):
        at = self.view("TKT-000002")
        days = at.get_by_key("rag_days").dataframe[0].value.to_dict("records")
        self.assertEqual([(d["Berlin date"], d["Requests"], d["Model calls"]) for d in days],
                         [("2026-12-16", 1, 4), ("2026-12-15", 2, 7)])
        self.assertEqual(days[0]["Cost (USD)"], "$0.000320")
        self.assertIn("incomplete", days[1]["Cost (USD)"])

        self.assertEqual(at.selectbox(key="rag_day").value, "2026-12-16")
        self.assertIn("No index building recorded on 2026-12-16.", [c.value for c in at.caption])
        at.selectbox(key="rag_day").select("2026-12-15").run()
        self.assertFalse(at.exception)
        self.assertEqual(self.usage_metrics(at, "rag_usage"),
                         {"Requests": "2", "Model calls": "7", "Cost (USD)": "Incomplete"})
        rows = at.get_by_key("rag_usage_models").dataframe[0].value.to_dict("records")
        rag_models = {r["Model"]: r for r in rows}
        self.assertEqual(rag_models["openai/text-embedding-3-small"]["Cost (USD)"],
                         "missing for 1 call(s); known $0.000000")
        self.assertEqual(rag_models["openai/gpt-4o-mini"]["Calls"], 5)
        indexing = [i.value for i in at.info if i.value.startswith("Index building")]
        self.assertEqual(indexing, ["Index building during requests on 2026-12-15: 1 embedding call(s), "
                                    "5000 input tokens, cost $0.000100. Not included in the totals above."])

    def test_missing_usage_log_is_not_created(self):
        self.usage_db.unlink()
        at = self.view("TKT-000001")
        self.assertIn("No assistant requests are linked to this ticket.", [i.value for i in at.info])
        self.assertIn("No RAG requests recorded yet.", [i.value for i in at.info])
        self.assertFalse(self.usage_db.exists())


class EmployeeAppSeparationTest(unittest.TestCase):
    def test_employee_app_does_not_include_the_it_page(self):
        self.assertNotIn("it_demo_app", (ROOT / "app" / "employee_app.py").read_text(encoding="utf-8"))
        self.assertFalse((ROOT / "app" / "pages").exists())  # no auto-discovered multipage entry
        at = AppTest.from_file(str(ROOT / "app" / "employee_app.py"), default_timeout=60).run()
        self.assertFalse(at.exception)
        self.assertNotIn("IT ticket view", " ".join(t.value for t in at.title))
        self.assertEqual(len(at.metric), 0)


if __name__ == "__main__":
    unittest.main()
