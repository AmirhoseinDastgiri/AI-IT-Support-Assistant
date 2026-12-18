"""Tests for ticket_store.py with a temporary SQLite database (never storage/tickets.db).

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_ticket_store -v
"""

import io
import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from PIL import Image

from tickets import ticket_store
from tickets.ticket_store import MAX_IMAGE_BYTES, TicketStore


def make_image(fmt, color):
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buffer, format=fmt)
    return buffer.getvalue()


PNG = make_image("PNG", "red")
JPEG = make_image("JPEG", "blue")


class TicketStoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "tickets.db"

    def tearDown(self):
        self._tmp.cleanup()  # fails on Windows if a connection were left open

    def test_create_close_reopen_find_by_id(self):
        created = datetime(2026, 12, 18, 17, 0)  # naive: read as Berlin time
        store = TicketStore(self.db)
        ticket_id = store.create_ticket(
            "Drucker druckt nicht", "Im 2. Stock druckt der Drucker für mehrere Kollegen nicht.", "P3", created
        )
        store.close()

        with TicketStore(self.db) as reopened:
            ticket = reopened.get_ticket(ticket_id)
        self.assertEqual(ticket, {
            "ticket_id": ticket_id,
            "title": "Drucker druckt nicht",
            "description": "Im 2. Stock druckt der Drucker für mehrere Kollegen nicht.",
            "priority": "P3",
            "priority_status": "set",
            "created_at": "2026-12-18T17:00:00+01:00",
            "status": "open",
            "department": "unknown",  # not chosen: the neutral default
        })

    def test_ids_are_unique_across_reopen(self):
        with TicketStore(self.db) as store:
            first = store.create_ticket("A", "a", "P1")
            second = store.create_ticket("B", "b", "P2")
        with TicketStore(self.db) as store:
            third = store.create_ticket("C", "c", "P4")
            self.assertEqual(len({first, second, third}), 3)
            self.assertEqual(store.get_ticket(second)["title"], "B")

    def test_default_creation_time_is_berlin_now(self):
        with TicketStore(self.db) as store:
            ticket = store.get_ticket(store.create_ticket("A", "a", "p2"))
        created = datetime.fromisoformat(ticket["created_at"])
        self.assertIn(created.utcoffset().total_seconds(), (3600, 7200))
        self.assertLess(abs((datetime.now().astimezone() - created).total_seconds()), 60)
        self.assertEqual(ticket["priority"], "P2")

    def test_lookup_is_case_insensitive_and_unknown_id_is_none(self):
        with TicketStore(self.db) as store:
            ticket_id = store.create_ticket("A", "a", "P1")
            self.assertEqual(store.get_ticket(ticket_id.lower())["ticket_id"], ticket_id)
            for unknown in ("TKT-999999", "TEST-1001", "", None, "TKT-"):
                self.assertIsNone(store.get_ticket(unknown), unknown)

    def test_invalid_input_is_rejected_and_not_saved(self):
        with TicketStore(self.db) as store:
            for args in (("", "a", "P1"), ("A", "  ", "P1"), ("A", "a", "P5"), ("A", "a", None)):
                with self.assertRaises(ValueError, msg=args):
                    store.create_ticket(*args)
            self.assertEqual(store._conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0], 0)

    def count(self, store, table):
        return store._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def test_two_images_read_back_under_ticket_id_after_reopen(self):
        with TicketStore(self.db) as store:
            other = store.create_ticket("Other", "o", "P4", images=[("other.png", PNG)])
            ticket_id = store.create_ticket(
                "Drucker", "Papierstau", "P3", images=[("a.png", PNG), ("C:\\Users\\x\\b.jpeg", JPEG)]
            )
        with TicketStore(self.db) as store:
            images = store.get_ticket_images(ticket_id)
            self.assertEqual(len(store.get_ticket_images(other)), 1)
            self.assertEqual(store.get_ticket_images("TKT-999999"), [])
            self.assertNotIn("images", store.get_ticket(ticket_id))
        self.assertEqual(
            [(i["filename"], i["mime_type"], i["size_bytes"], i["data"]) for i in images],
            [("a.png", "image/png", len(PNG), PNG), ("b.jpeg", "image/jpeg", len(JPEG), JPEG)],
        )

    def test_invalid_images_save_nothing(self):
        too_big = PNG + b"\0" * (MAX_IMAGE_BYTES - len(PNG) + 1)
        exactly_max = PNG + b"\0" * (MAX_IMAGE_BYTES - len(PNG))
        with TicketStore(self.db) as store:
            for images, problem in (
                ([("x.png", PNG)] * 6, "at most 5 images"),
                ([("big.png", too_big)], "big.png is larger than 5 MiB"),
                ([("fake.png", b"GIF89a....")], "fake.png is not a PNG or JPEG image"),
            ):
                with self.assertRaisesRegex(ValueError, problem):
                    store.create_ticket("A", "a", "P1", images=images)
            self.assertEqual((self.count(store, "tickets"), self.count(store, "ticket_images")), (0, 0))
            five = store.create_ticket("A", "a", "P1", images=[("max.png", exactly_max)] + [("x.png", PNG)] * 4)
            self.assertEqual(len(store.get_ticket_images(five)), 5)

    def test_ticket_and_images_are_one_transaction(self):
        # Skip the Python check so the database rejects the second image row
        # (mime_type NULL) after the ticket row was inserted: all must roll back.
        with TicketStore(self.db) as store, mock.patch.object(ticket_store, "check_images", return_value=[]):
            with self.assertRaises(Exception):
                store.create_ticket("A", "a", "P1", images=[("ok.png", PNG), ("bad.png", b"not an image")])
            self.assertEqual((self.count(store, "tickets"), self.count(store, "ticket_images")), (0, 0))


FEEDBACK = {"guide_id": "NET-002", "section_id": "NET-002.2", "version": "1.0", "error_code": "RB-VPN-17",
            "attempted_step": "Automatische Uhrzeit eingeschaltet, neu verbunden."}


class GuideFeedbackStoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"

    def test_feedback_survives_reopen_and_ticket_fields_are_unchanged(self):
        with TicketStore(self.db) as store:
            with_feedback = store.create_ticket("VPN", "RB-VPN-17", "P3", guide_feedback=dict(FEEDBACK))
            without = store.create_ticket("Drucker", "offline", "P4")
        with TicketStore(self.db) as store:  # a new connection
            self.assertEqual(store.get_guide_feedback(with_feedback), {**FEEDBACK, "still_not_fixed": True})
            self.assertIsNone(store.get_guide_feedback(without))
            self.assertIsNone(store.get_guide_feedback("TKT-999999"))
            self.assertIsNone(store.get_guide_feedback("nonsense"))
            ticket = store.get_ticket(with_feedback)
        self.assertEqual(set(ticket), {"ticket_id", *ticket_store.FIELDS})  # get_ticket keeps its keys
        self.assertEqual(ticket["priority"], "P3")

    def test_invalid_feedback_saves_nothing(self):
        bad = [{**FEEDBACK, "attempted_step": "   "}, {**FEEDBACK, "version": ""},
               {k: v for k, v in FEEDBACK.items() if k != "section_id"},
               {**FEEDBACK, "attempted_step": "x" * (ticket_store.MAX_STEP_CHARS + 1)}]
        with TicketStore(self.db) as store:
            for feedback in bad:
                with self.assertRaises(ValueError):
                    store.create_ticket("VPN", "RB-VPN-17", "P3", guide_feedback=feedback)
            self.assertEqual(store._conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0], 0)

    def test_older_database_gets_the_feedback_table(self):
        import sqlite3
        conn = sqlite3.connect(self.db)  # tickets and images only, as before this change
        conn.executescript(ticket_store.TICKETS_TABLE + ";" + ticket_store.SCHEMA.split(";")[1] + ";")
        conn.execute("INSERT INTO tickets (title, description, priority, created_at) "
                     "VALUES ('Alt', 'alt', 'P2', '2026-12-01T09:00:00+01:00')")
        conn.commit()
        conn.close()
        with TicketStore(self.db) as store:
            self.assertIsNone(store.get_guide_feedback("TKT-000001"))
            new_id = store.create_ticket("VPN", "RB-VPN-17", "P3", guide_feedback=dict(FEEDBACK))
            self.assertEqual(store.get_guide_feedback(new_id)["section_id"], "NET-002.2")
            self.assertEqual(store.get_ticket("TKT-000001")["title"], "Alt")


class DepartmentStoreTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"

    def test_department_is_stored_apart_from_the_id(self):
        with TicketStore(self.db) as store:
            sales = store.create_ticket("A", "a", "P3", department="Sales")  # case-insensitive input
            default = store.create_ticket("B", "b", "P4")
        with TicketStore(self.db, read_only=True) as store:
            self.assertEqual(store.get_ticket(sales)["department"], "sales")
            self.assertEqual(store.get_ticket(default)["department"], "unknown")
            self.assertEqual([r["department"] for r in store.list_open_tickets()], ["sales", "unknown"])
        self.assertRegex(sales, r"^TKT-\d{6}$")  # the ID carries no department

    def test_invalid_department_saves_nothing(self):
        with TicketStore(self.db) as store:
            for department in ("finance", "Vertrieb", "  "):
                if department.strip():
                    with self.assertRaises(ValueError):
                        store.create_ticket("A", "a", "P3", department=department)
            self.assertEqual(store._conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0], 0)
            store.create_ticket("A", "a", "P3", department="  ")  # blank: unknown
            with self.assertRaises(sqlite3.IntegrityError):  # the database checks it too
                store._conn.execute("UPDATE tickets SET department = 'finance'")

    def older_database(self):
        conn = sqlite3.connect(self.db)  # tickets as they were before departments
        conn.executescript(ticket_store.TICKETS_TABLE.replace(ticket_store.DEPARTMENT_COLUMN + ",", ""))
        conn.execute("INSERT INTO tickets (title, description, priority, created_at) "
                     "VALUES ('Alt', 'alt', 'P2', '2026-12-01T09:00:00+01:00')")
        conn.commit()
        conn.close()

    def columns(self):
        conn = sqlite3.connect(self.db)
        try:
            return [row[1] for row in conn.execute("PRAGMA table_info(tickets)")]
        finally:
            conn.close()

    def test_older_tickets_read_as_unknown_without_migrating(self):
        self.older_database()
        with TicketStore(self.db, read_only=True) as store:
            self.assertEqual(store.get_ticket("TKT-000001")["department"], "unknown")
            self.assertEqual(store.list_open_tickets()[0]["department"], "unknown")
        self.assertNotIn("department", self.columns())

    def test_older_database_is_migrated_on_open(self):
        self.older_database()
        with TicketStore(self.db) as store:
            self.assertEqual(store.get_ticket("TKT-000001")["department"], "unknown")
            self.assertEqual(store.get_ticket("TKT-000001")["priority"], "P2")  # unchanged
            new_id = store.create_ticket("Neu", "neu", "P1", department="hr")
            self.assertEqual(store.get_ticket(new_id)["department"], "hr")
        self.assertIn("department", self.columns())


if __name__ == "__main__":
    unittest.main()
