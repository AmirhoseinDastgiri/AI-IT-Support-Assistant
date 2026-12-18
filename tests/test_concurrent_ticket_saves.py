"""Five simultaneous ticket saves through five independent Streamlit AppTest
sessions, sharing one temporary SQLite database.

Each session runs in its own process: AppTest keeps one process-wide mock
runtime and tears it down after every run, so several AppTests in threads of
one process interfere with each other ("Runtime hasn't been created!", lost
widget state). Separate processes keep the sessions independent and give each
its own SQLite connection, as concurrent server sessions would have.

Each process opens New ticket and fills in a distinct synthetic ticket. All five
then wait at a shared barrier and click Save ticket together.
Checked: five successful saves, five unique IDs, exactly five rows, the right
title/description/priority under each ID, and each user sees their own ID.
Recorded per session: SQLite errors raised inside TicketStore.create_ticket
(for example "database is locked"), "ticket save failed" log lines, errors
shown to the user, and the timing of each create_ticket call. create_ticket is
only wrapped to observe; app code is unchanged. No model, API key or network;
the real storage/tickets.db is not used.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_concurrent_ticket_saves -v
"""

import logging
import multiprocessing
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "employee_app.py")
SESSIONS = 5
TICKETS = [
    (f"Synthetischer Test {n}", f"Synthetische Beschreibung Nummer {n}: Gerät RB-TEST-{n:02d} meldet Fehler {n * 11}.",
     ["P1", "P2", "P3", "P4", "P2"][n - 1])
    for n in range(1, SESSIONS + 1)
]


class ErrorLogCapture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.ERROR)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def run_session(n, db, barrier, results):
    """One independent AppTest session in its own process."""
    from streamlit.testing.v1 import AppTest

    from tickets import ticket_tool
    from tests.priority_form_presets import answer_priority
    from tickets.ticket_store import TicketStore

    title, description, priority = TICKETS[n]
    out = {"session": n + 1, "store_errors": [], "create_window": None}
    original_create = TicketStore.create_ticket

    def observed_create(store, *args, **kwargs):
        start = time.time()
        try:
            return original_create(store, *args, **kwargs)
        except Exception as err:
            out["store_errors"].append(f"{type(err).__name__}: {err}")
            raise
        finally:
            out["create_window"] = (start, time.time())

    capture = ErrorLogCapture()
    logging.getLogger().addHandler(capture)
    try:
        with mock.patch.object(ticket_tool, "TICKET_DB", Path(db)), \
             mock.patch.object(TicketStore, "create_ticket", observed_create):
            at = AppTest.from_file(APP, default_timeout=120).run()
            at.button(key="open_new_ticket").click().run()
            at.text_input(key="ticket_title").set_value(title)
            at.text_area(key="ticket_description").set_value(description)
            answer_priority(at, priority)  # answers that the policy classifies as this priority
            at.run()
            out["prepared"] = not at.exception and at.text_input(key="ticket_title").value == title
            barrier.wait()  # all five sessions click Save together
            out["clicked_at"] = time.time()
            at.button(key="save_ticket").click().run()
            out["exception"] = [str(e.value) for e in at.exception] if at.exception else []
            out["user_errors"] = [e.value for e in at.error]
            out["ticket_id"] = at.session_state["new_ticket_id"] if "new_ticket_id" in at.session_state else None
            out["shown"] = " ".join(s.value for s in at.success)
    except Exception as err:  # noqa: BLE001 - recorded for the report
        out["process_error"] = f"{type(err).__name__}: {err}"
        barrier.abort()
    out["save_failed_logs"] = [m for m in capture.messages if "ticket save failed" in m]
    results.put(out)


class ConcurrentSavesTest(unittest.TestCase):
    def test_five_simultaneous_saves(self):
        from tickets.ticket_store import DEFAULT_DB, TicketStore

        real_db_existed = DEFAULT_DB.exists()
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "tickets.db"
            ctx = multiprocessing.get_context("spawn")
            barrier, results = ctx.Barrier(SESSIONS, timeout=180), ctx.Queue()
            procs = [ctx.Process(target=run_session, args=(n, str(db), barrier, results)) for n in range(SESSIONS)]
            for p in procs:
                p.start()
            outcomes = sorted((results.get(timeout=300) for _ in procs), key=lambda o: o["session"])
            for p in procs:
                p.join(timeout=60)

            # Report first, then assert.
            print()
            for o in outcomes:
                print(f"session {o['session']}: id={o.get('ticket_id')} "
                      f"shown={'yes' if o.get('ticket_id') and o['ticket_id'] in o.get('shown', '') else 'no'} "
                      f"user_errors={o.get('user_errors')} store_errors={o['store_errors']} "
                      f"save_failed_logs={o['save_failed_logs']} exception={o.get('exception')} "
                      f"process_error={o.get('process_error')}")
            clicks = [o["clicked_at"] for o in outcomes if "clicked_at" in o]
            if clicks:
                t0 = min(clicks)
                print(f"click spread {1000 * (max(clicks) - t0):.1f} ms; create_ticket windows (ms from first click): "
                      + ", ".join(f"{o.get('ticket_id')} {1000 * (o['create_window'][0] - t0):.1f}-"
                                  f"{1000 * (o['create_window'][1] - t0):.1f}"
                                  for o in sorted(outcomes, key=lambda o: (o["create_window"] or (0,))[0])
                                  if o["create_window"]))

            self.assertEqual([o.get("process_error") for o in outcomes], [None] * SESSIONS)
            self.assertTrue(all(o.get("prepared") for o in outcomes), "a form was not filled in before Save")
            self.assertEqual([o["store_errors"] for o in outcomes], [[]] * SESSIONS, "SQLite error during a save")
            self.assertEqual([o["save_failed_logs"] for o in outcomes], [[]] * SESSIONS)
            self.assertEqual([o["user_errors"] for o in outcomes], [[]] * SESSIONS, "user-facing error")
            self.assertEqual([o["exception"] for o in outcomes], [[]] * SESSIONS)

            ids = [o["ticket_id"] for o in outcomes]
            self.assertTrue(all(ids), ids)
            self.assertEqual(len(set(ids)), SESSIONS, ids)
            for o in outcomes:
                self.assertIn(o["ticket_id"], o["shown"])  # each user sees their own new ID

            conn = sqlite3.connect(db)
            try:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0], SESSIONS)
            finally:
                conn.close()
            with TicketStore(db) as store:
                for n, o in enumerate(outcomes):
                    ticket = store.get_ticket(o["ticket_id"])
                    self.assertEqual((ticket["title"], ticket["description"], ticket["priority"], ticket["status"]),
                                     (*TICKETS[n], "open"), o["ticket_id"])
        self.assertEqual(DEFAULT_DB.exists(), real_db_existed, "the real ticket database was touched")


if __name__ == "__main__":
    unittest.main()
