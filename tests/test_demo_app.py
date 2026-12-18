"""Tests for the single local demo app (app/demo_app.py) and its demo IT sign-in (app/demo_auth.py).

AppTest runs the real entry point with both real pages on a temporary SQLite file
that stands in for the synthetic demo database. The IT password is random per
test run and only its hash is given to the app, as on a real server; no password
or hash is stored in the repository. No network access.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_demo_app -v
"""

import os
import re
import secrets
import socket
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock

import streamlit as st
from streamlit import config
from streamlit.errors import StreamlitAPIException
from streamlit.util import calc_hash
from streamlit.testing.v1 import AppTest

from app import demo_auth
from tests.test_app_ticket_ocr import no_network, no_network_ex
from tickets import ticket_store, ticket_tool
from tickets.ticket_store import TicketStore
from usage.usage_log import UsageStore

ROOT = Path(__file__).resolve().parents[1]
DEMO_APP = str(ROOT / "app" / "demo_app.py")
IT_APP = str(ROOT / "app" / "it_demo_app.py")
EMPLOYEE_TITLE, IT_TITLE = "IT support assistant", "IT ticket view"
IT_READERS = [(TicketStore, "list_open_tickets"), (TicketStore, "get_ticket"), (TicketStore, "get_guide_feedback"),
              (UsageStore, "ticket_rows"), (UsageStore, "rag_rows")]


class DemoAuthTest(unittest.TestCase):
    def test_hash_round_trip_and_wrong_password(self):
        password = secrets.token_urlsafe(16)
        stored = demo_auth.make_hash(password, iterations=demo_auth.MIN_ITERATIONS)
        self.assertTrue(stored.startswith("pbkdf2_sha256$"))
        self.assertNotIn(password, stored)
        self.assertTrue(demo_auth.verify(password, stored))
        self.assertFalse(demo_auth.verify(password + "x", stored))
        self.assertFalse(demo_auth.verify("", stored))

    def test_salt_is_random(self):
        self.assertNotEqual(demo_auth.make_hash("same password", iterations=demo_auth.MIN_ITERATIONS),
                            demo_auth.make_hash("same password", iterations=demo_auth.MIN_ITERATIONS))

    def test_unusable_hashes_are_rejected(self):
        good = demo_auth.make_hash("x" * 12, iterations=demo_auth.MIN_ITERATIONS)
        weak = demo_auth.make_hash("x" * 12, iterations=1000)
        for bad in ("", "plaintext-password", weak, good.replace("pbkdf2_sha256", "md5"), good.rsplit("$", 1)[0]):
            with self.assertRaises(ValueError, msg=bad):
                demo_auth.parse_hash(bad)

    def test_no_default_password(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(demo_auth.configured_hash())
            self.assertEqual(demo_auth.sign_in_status(), "off")
        with mock.patch.dict(os.environ, {demo_auth.HASH_ENV: "not-a-hash"}):
            self.assertEqual(demo_auth.sign_in_status(), "broken")

    def test_no_hash_in_the_repository(self):
        pattern = re.compile(r"pbkdf2_sha256\$\d+\$")
        skip = {"venv", ".venv", ".git", "index", "storage", "data", "reports", "__pycache__", ".ruff_cache"}
        for path in ROOT.rglob("*"):
            if skip & set(path.relative_to(ROOT).parts) or not path.is_file() or path.name == ".env":
                continue
            if path.suffix in {".py", ".md", ".toml", ".txt", ".json", ".example", ".yml", ".yaml"}:
                self.assertIsNone(pattern.search(path.read_text(encoding="utf-8", errors="ignore")), path)

    def test_loopback_addresses(self):
        for address in ("127.0.0.1", "localhost", "::1", "127.0.0.2"):
            self.assertTrue(demo_auth.is_loopback(address), address)
        for address in ("", None, "0.0.0.0", "::", "192.168.1.10", "example.org"):
            self.assertFalse(demo_auth.is_loopback(address), address)


class DemoAppBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name) / "demo" / "tickets.db"
        self.db.parent.mkdir()
        with TicketStore(self.db) as store:
            self.ticket_id = store.create_ticket("VPN", "synthetic", "P3", datetime.now(ticket_store.BERLIN))
        self.password = secrets.token_urlsafe(16)  # random per run; only the hash reaches the app
        stored = demo_auth.make_hash(self.password, iterations=demo_auth.MIN_ITERATIONS)
        for patcher in (mock.patch.dict(os.environ, {ticket_store.DB_ENV: str(self.db), demo_auth.HASH_ENV: stored}),
                        mock.patch.object(demo_auth, "DEMO_DB", self.db),
                        mock.patch.object(ticket_tool, "TICKET_DB", self.db),
                        mock.patch.object(socket.socket, "connect", no_network),
                        mock.patch.object(socket.socket, "connect_ex", no_network_ex)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.set_address("127.0.0.1")

    def set_address(self, address):
        old = config.get_option("server.address")
        config.set_option("server.address", address)
        self.addCleanup(config.set_option, "server.address", old)

    def start(self):
        at = AppTest.from_file(DEMO_APP, default_timeout=60).run()
        self.assertFalse(at.exception)
        return at

    def titles(self, at):
        return [title.value for title in at.title]

    def sign_in(self, at, password):
        at.text_input(key="it_password").input(password)
        next(b for b in at.button if b.label == "Sign in").click()
        at.run()
        self.assertFalse(at.exception)
        return at

    def switch_keys(self, at):
        return [key for key in ("view_switch_employee", "view_switch_it") if self.has_key(at, key)]

    def request_it_url(self, at):
        """Ask for the IT page the way a browser does for /it: by the page hash a signed-in session uses
        (st.Page hashes its url_path). AppTest.switch_page() itself refuses pages that are not registered."""
        at._page_hash = calc_hash("it")  # private AppTest field; the public switch_page() cannot do this
        return at

    def has_key(self, at, key):
        try:
            at.get_by_key(key)
            return True
        except KeyError:
            return False

    def assert_employee_view(self, at, signed_in):
        self.assertIn(EMPLOYEE_TITLE, self.titles(at))
        self.assertNotIn(IT_TITLE, self.titles(at))
        flag = at.session_state[demo_auth.SIGNED_IN_KEY] if demo_auth.SIGNED_IN_KEY in at.session_state else False
        self.assertEqual(flag, signed_in)
        if signed_in:
            self.assertEqual(self.switch_keys(at), ["view_switch_employee"])
        else:
            self.assertEqual(self.switch_keys(at), [])
            self.assertTrue(self.has_key(at, "it_password"))

    def no_it_reads(self):
        """Patch every IT data reader; the returned mocks must stay uncalled."""
        mocks = []
        for owner, name in IT_READERS:
            patcher = mock.patch.object(owner, name, autospec=True, side_effect=AssertionError(f"IT read: {name}"))
            mocks.append(patcher.start())
            self.addCleanup(patcher.stop)
        return mocks


class DemoAppTest(DemoAppBase):
    def test_default_is_employee_without_switch(self):
        at = self.start()
        self.assert_employee_view(at, signed_in=False)

    def test_wrong_password(self):
        readers = self.no_it_reads()
        at = self.start()
        for wrong in (self.password + "x", "", self.password[:-1]):
            self.sign_in(at, wrong)
            self.assertIn("Wrong password.", [e.value for e in at.error])
            self.assert_employee_view(at, signed_in=False)
        self.request_it_url(at).run()  # and the IT URL still does not open
        self.assertFalse(at.exception)
        self.assert_employee_view(at, signed_in=False)
        for reader in readers:
            reader.assert_not_called()

    def test_direct_it_url_is_blocked_before_any_it_read(self):
        readers = self.no_it_reads()
        at = self.start()
        at.query_params["ticket"] = self.ticket_id
        at.query_params["view"] = "it"  # neither the URL nor a query value is proof of the role
        self.request_it_url(at).run()
        self.assertFalse(at.exception)
        self.assert_employee_view(at, signed_in=False)
        self.assertNotIn(self.ticket_id, " ".join(m.value for m in at.markdown))
        for reader in readers:
            reader.assert_not_called()

    def test_it_page_started_on_its_own_blocks_before_any_it_read(self):
        readers = self.no_it_reads()
        at = AppTest.from_file(IT_APP, default_timeout=60)
        at.query_params["ticket"] = self.ticket_id
        at.run()
        self.assertFalse(at.exception)
        self.assertIn("IT sign-in required", at.error[0].value)
        self.assertNotIn(IT_TITLE, self.titles(at))
        for reader in readers:
            reader.assert_not_called()

    def test_it_can_switch_back_and_forth(self):
        at = self.sign_in(self.start(), self.password)
        self.assertEqual([e.value for e in at.error], [])
        self.assert_employee_view(at, signed_in=True)  # signed in, still Employee by default

        self.request_it_url(at).run()  # control: the same direct request opens IT once signed in
        self.assertFalse(at.exception)
        self.assertIn(IT_TITLE, self.titles(at))
        at.segmented_control(key="view_switch_it").set_value("employee").run()
        self.assert_employee_view(at, signed_in=True)

        for _ in range(2):
            at.segmented_control(key="view_switch_employee").set_value("it").run()
            self.assertFalse(at.exception)
            self.assertIn(IT_TITLE, self.titles(at))
            self.assertNotIn(EMPLOYEE_TITLE, self.titles(at))
            self.assertEqual(self.switch_keys(at), ["view_switch_it"])
            self.assertTrue(self.has_key(at, f"open_{self.ticket_id}"))  # the IT queue reads the demo DB

            at.segmented_control(key="view_switch_it").set_value("employee").run()
            self.assertFalse(at.exception)
            self.assert_employee_view(at, signed_in=True)

    def test_logout_returns_to_employee_and_hides_the_switch(self):
        at = self.sign_in(self.start(), self.password)
        at.segmented_control(key="view_switch_employee").set_value("it").run()
        at.text_input(key="ticket").input(self.ticket_id).run()
        self.assertIn(IT_TITLE, self.titles(at))

        at.button(key="it_sign_out").click().run()
        self.assertFalse(at.exception)
        self.assert_employee_view(at, signed_in=False)
        self.assertNotIn("ticket", at.session_state)
        self.assertNotIn("ticket", at.query_params)

        readers = self.no_it_reads()  # after logout the IT URL is blocked again
        self.request_it_url(at).run()
        self.assertFalse(at.exception)
        self.assert_employee_view(at, signed_in=False)
        for reader in readers:
            reader.assert_not_called()


class SignOutQueryParamsTest(unittest.TestCase):
    """Regression: in the browser, signing out from the IT view crashed with "Cannot clear query
    parameters - the following are bound to widgets: 'ticket'". AppTest doesn't enforce widget-bound
    URL values, so this uses a stand-in that refuses them the way Streamlit does."""

    class BoundParams(dict):
        BOUND = {"ticket"}

        def clear(self):
            raise StreamlitAPIException("Cannot clear query parameters - the following are bound to widgets")

        def __delitem__(self, name):
            if name in self.BOUND:
                raise StreamlitAPIException(f"{name} is bound to a widget")
            super().__delitem__(name)

    def test_sign_out_keeps_bound_values_for_the_page_switch_and_removes_the_rest(self):
        params = self.BoundParams(ticket="TKT-000001", view="it", department="Sales")
        session = {demo_auth.SIGNED_IN_KEY: True, "ticket": "TKT-000001", "department": "Sales", "other": 1}
        with mock.patch.object(st, "query_params", params), mock.patch.object(st, "session_state", session):
            demo_auth.sign_out()  # no exception
        self.assertEqual(dict(params), {"ticket": "TKT-000001"})  # st.switch_page drops it with the IT page
        self.assertEqual(session, {"other": 1})


class DemoAppSetupTest(DemoAppBase):
    def test_sign_in_off_without_a_configured_hash(self):
        os.environ.pop(demo_auth.HASH_ENV)
        at = self.start()
        self.assertIn("IT sign-in is not set up on this server.", [c.value for c in at.caption])
        self.assertFalse(self.has_key(at, "it_password"))
        self.assertIn(EMPLOYEE_TITLE, self.titles(at))

    def test_broken_hash_never_signs_in(self):
        os.environ[demo_auth.HASH_ENV] = self.password  # a plain password is not accepted as a hash
        at = self.start()
        self.assertIn("IT sign-in is not set up correctly on this server.", [c.value for c in at.caption])
        self.assertFalse(self.has_key(at, "it_password"))

    def test_refuses_to_listen_beyond_localhost(self):
        readers = self.no_it_reads()
        for address in ("", "0.0.0.0"):
            self.set_address(address)
            at = self.start()
            self.assertIn("localhost only", at.error[0].value)
            self.assertEqual(self.titles(at), [])
            for reader in readers:
                reader.assert_not_called()

    def test_refuses_another_database(self):
        os.environ[ticket_store.DB_ENV] = str(self.db.with_name("other.db"))
        at = self.start()
        self.assertIn("only the synthetic demo database", at.error[0].value)
        self.assertEqual(self.titles(at), [])
        self.assertFalse(self.db.with_name("other.db").exists())


if __name__ == "__main__":
    unittest.main()
