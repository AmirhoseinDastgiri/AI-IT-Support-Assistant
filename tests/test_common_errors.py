"""Integration checks for the IT-only common error report."""
from datetime import datetime, timedelta

from main.sla import BERLIN
from tests.test_it_demo_app import FEEDBACK, ItPageBase
from tickets.ticket_store import TicketStore


class CommonErrorsTest(ItPageBase):
    def test_counts_exact_codes_once_per_ticket_and_respects_window(self):
        now = datetime.now(BERLIN).replace(microsecond=0)
        with TicketStore(self.db) as store:
            store.create_ticket("RB-VPN-17 RB-VPN-17", "RB-VPN-17 confidential note", "P3",
                                now - timedelta(minutes=2), guide_feedback=FEEDBACK)
            store.create_ticket("RB-VPN-17", "RB-VPN-99", "P3", now - timedelta(days=1))
            store.create_ticket("RB-VPN-99", "No guide", "P3", now - timedelta(days=2))
            store.create_ticket("RB-VPN-17", "Outside the window", "P3", now - timedelta(days=30))
            store.create_ticket("RB-VPN-99", "Future ticket", "P3", now + timedelta(days=1))
            store.create_ticket("RB-PRT-55", "Only one ticket", "P3", now - timedelta(minutes=1))
        with TicketStore(self.db, read_only=True) as store:
            self.assertEqual(store.common_error_counts(now), [
                ("RB-VPN-17", 2, {("NET-002", "NET-002.2", "1.0"): 1}),
                ("RB-VPN-99", 2, {}),
            ])

        view = self.view("")
        tab = next(t for t in view.tabs if t.label == "Common errors")
        rows = tab.dataframe[0].value.to_dict("records")
        self.assertEqual([r["Tickets"] for r in rows], [2, 2])
        self.assertEqual(rows[0]["Suggested next step"], "Review the reported guide versions")
        self.assertEqual(rows[0]["Current verified guide"], "NET-002 / NET-002.2 v1.0")
        self.assertEqual(rows[1]["Suggested next step"],
                         "Investigate and consider creating or approving a guide")
        self.assertNotIn("confidential note", str(rows))

    def test_missing_database_does_not_create_one(self):
        view = self.view("")
        tab = next(t for t in view.tabs if t.label == "Common errors")
        self.assertEqual(tab.info[0].value, "No recurring error codes recorded yet.")
        self.assertFalse(self.db.exists())
