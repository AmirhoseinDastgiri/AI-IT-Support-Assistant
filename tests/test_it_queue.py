"""Tests for the IT open-ticket queue: it_queue.build_queue (fixed clock) and
TicketStore.list_open_tickets on a temporary SQLite database. Synthetic data only.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_it_queue -v
"""

import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from tickets.it_queue import build_queue, filter_department
from main.sla import BERLIN
from tickets.ticket_store import TicketStore

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=BERLIN)  # Wednesday 12:00


def berlin(day, hour, minute=0):
    return datetime(2026, 12, day, hour, minute, tzinfo=BERLIN)


# (title, priority or None for awaiting, created) -> saved in this order, IDs TKT-000001...
TICKETS = [
    ("p3-today", "P3", berlin(16, 9)),            # 01: due Wed 17:00           not overdue
    ("p2-mon", "P2", berlin(14, 9)),              # 02: due Mon 11:00           overdue
    ("p1-now", "P1", berlin(16, 11, 50)),         # 03: due Wed 12:20           not overdue
    ("p4-old", "P4", berlin(10, 9)),              # 04: due Mon 14 09:00        overdue
    ("p2-sat-noon", "P2", berlin(12, 12)),        # 05: Sat -> due Mon 14 10:00 overdue
    ("p1-old", "P1", berlin(16, 10)),             # 06: due Wed 10:30           overdue
    ("p2-sat-morning", "P2", berlin(12, 10)),     # 07: Sat -> due Mon 14 10:00 overdue (tie with 05)
    ("awaiting-new", None, berlin(16, 8)),        # 08
    ("p2-today", "P2", berlin(16, 11)),           # 09: due Wed 13:00           not overdue
    ("awaiting-old", None, berlin(15, 16)),       # 10
    ("p3-due-now", "P3", berlin(15, 14)),         # 11: due Wed 12:00 = now     not overdue (not before now)
]

EXPECTED_QUEUE = [
    ("TKT-000006", "P1", "2026-12-16 10:30", True),
    ("TKT-000003", "P1", "2026-12-16 12:20", False),
    ("TKT-000007", "P2", "2026-12-14 10:00", True),   # same due time as 05: earlier creation first
    ("TKT-000005", "P2", "2026-12-14 10:00", True),
    ("TKT-000002", "P2", "2026-12-14 11:00", True),
    ("TKT-000009", "P2", "2026-12-16 13:00", False),
    ("TKT-000011", "P3", "2026-12-16 12:00", False),
    ("TKT-000001", "P3", "2026-12-16 17:00", False),
    ("TKT-000004", "P4", "2026-12-14 09:00", True),
]


def seed(store):
    for title, priority, created in TICKETS:
        store.create_ticket(title, "synthetic", priority, created, priority_pending=priority is None)


class BuildQueueTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"
        with TicketStore(self.db) as store:
            seed(store)

    def rows(self):
        with TicketStore(self.db, read_only=True) as store:
            return store.list_open_tickets()

    def test_order_due_times_and_overdue(self):
        queue, _ = build_queue(self.rows(), NOW)
        got = [(e.ticket_id, e.priority, f"{e.due_at:%Y-%m-%d %H:%M}", e.overdue) for e in queue]
        self.assertEqual(got, EXPECTED_QUEUE)

    def test_awaiting_priority_is_separate_oldest_first(self):
        queue, awaiting = build_queue(self.rows(), NOW)
        self.assertEqual([e.ticket_id for e in awaiting], ["TKT-000010", "TKT-000008"])
        self.assertTrue(all(e.due_at is None and not e.overdue for e in awaiting))
        self.assertFalse({e.ticket_id for e in awaiting} & {e.ticket_id for e in queue})

    def test_order_does_not_depend_on_input_order(self):
        rows = self.rows()
        self.assertEqual(build_queue(rows, NOW), build_queue(list(reversed(rows)), NOW))

    def test_open_list_is_ids_and_times_only_and_skips_closed(self):
        conn = sqlite3.connect(self.db)
        conn.execute("UPDATE tickets SET status = 'closed' WHERE seq = 6")
        conn.commit()
        conn.close()
        rows = self.rows()
        self.assertNotIn("TKT-000006", [r["ticket_id"] for r in rows])
        self.assertEqual(set(rows[0]), {"ticket_id", "priority", "priority_status", "created_at", "department"})
        queue, _ = build_queue(rows, NOW)
        self.assertEqual(queue[0].ticket_id, "TKT-000003")

    def test_department_filter_keeps_the_order(self):
        rows = self.rows()
        departments = {"TKT-000006": "sales", "TKT-000007": "sales", "TKT-000004": "sales", "TKT-000010": "sales",
                       "TKT-000003": "hr"}
        for row in rows:
            row["department"] = departments.get(row["ticket_id"], "unknown")
        queue, awaiting = build_queue(rows, NOW)
        all_ids = [e.ticket_id for e in queue]
        self.assertEqual(all_ids, [e[0] for e in EXPECTED_QUEUE])  # department never changes the order
        sales = [e.ticket_id for e in filter_department(queue, "sales")]
        self.assertEqual(sales, ["TKT-000006", "TKT-000007", "TKT-000004"])
        self.assertEqual([e.ticket_id for e in filter_department(awaiting, "sales")], ["TKT-000010"])
        self.assertEqual([e.ticket_id for e in filter_department(queue, "marketing")], [])
        self.assertEqual(filter_department(queue, None), queue)
        unknown = [e.ticket_id for e in filter_department(queue, "unknown")]
        self.assertEqual(unknown, ["TKT-000005", "TKT-000002", "TKT-000009", "TKT-000011", "TKT-000001"])

    def test_rows_without_department_are_unknown(self):
        rows = [{k: v for k, v in row.items() if k != "department"} for row in self.rows()]
        queue, awaiting = build_queue(rows, NOW)
        self.assertEqual({e.department for e in queue + awaiting}, {"unknown"})

    def test_empty(self):
        self.assertEqual(build_queue([], NOW), ([], []))


if __name__ == "__main__":
    unittest.main()
