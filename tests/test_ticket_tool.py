"""Tests for lookup_ticket_status: TKT- IDs from a temporary SQLite database,
TEST- IDs from the JSON fixture. Calls the tool directly; no model, no API key.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_ticket_tool -v
"""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

from tickets import ticket_tool
from tickets.ticket_store import TicketStore


def lookup(ticket_id):
    return json.loads(ticket_tool.lookup_ticket_status.invoke({"ticket_id": ticket_id}))


class LookupTicketStatusTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "tickets.db"
        with TicketStore(self.db) as store:
            self.saved_id = store.create_ticket(
                "VPN bricht ab", "Die VPN-Verbindung bricht alle zehn Minuten ab.", "P2",
                datetime(2026, 12, 18, 17, 0),
            )
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self._tmp.cleanup()  # fails on Windows if the tool left a connection open

    def test_saved_tkt_id(self):
        self.assertEqual(lookup(self.saved_id), {
            "found": True,
            "ticket_id": self.saved_id,
            "status": "open",
            "priority": "P2",
            "created_at": "2026-12-18T17:00:00+01:00",
        })
        self.assertTrue(lookup(f"  {self.saved_id.lower()} ")["found"])

    def test_missing_tkt_id(self):
        self.assertEqual(lookup("TKT-999999"), {"found": False, "ticket_id": "TKT-999999"})

    def test_existing_test_1001_uses_json_fixture(self):
        result = lookup("TEST-1001")
        self.assertEqual(result, {"found": True, **ticket_tool.TICKETS["TEST-1001"]})
        self.assertEqual(result["status"], "In Bearbeitung")

    def test_invalid_or_unknown_ids_are_not_found(self):
        for ticket_id in ("TEST-9999", "TKT-", "TKT-abc", "INC-1", "1", "", "   "):
            self.assertEqual(lookup(ticket_id), {"found": False, "ticket_id": ticket_id}, ticket_id)

    def test_missing_database_is_not_created(self):
        absent = Path(self._tmp.name) / "absent" / "tickets.db"
        with mock.patch.object(ticket_tool, "TICKET_DB", absent):
            self.assertFalse(lookup(self.saved_id)["found"])
        self.assertFalse(absent.parent.exists())


if __name__ == "__main__":
    unittest.main()
