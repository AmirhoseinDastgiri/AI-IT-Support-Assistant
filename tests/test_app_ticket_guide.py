"""AppTest tests for the approved guide shown below the screenshot OCR text.

Synthetic screenshots only: RB-VPN-17 (approved guide NET-002.2), RB-VPN-99
(unknown) and RB-NET-32 (in the corpus but not approved; used for a conflict).
OCR runs locally once per image, only on "Read screenshot text"; every
non-loopback connection fails the test. Tickets go to a temporary SQLite file.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_app_ticket_guide -v
"""

import dataclasses
import re
import socket
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import streamlit as st
from streamlit.testing.v1 import AppTest

from tickets import guide_lookup
from tickets import local_ocr
from tickets import ticket_tool
from tests.priority_form_presets import answer_priority
from tests.test_app_ticket_ocr import no_network, no_network_ex, synthetic_vpn_screenshot
from tests.test_guide_lookup import SECTION_TEXT, synthetic_code_screenshot
from tickets.ticket_store import TicketStore

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
TICKET_ID = re.compile(r"TKT-\d{6}")


def keys_in_page_order(node):
    """Element and container keys, depth first, in the order they appear on the page."""
    keys = []
    key = getattr(node, "key", None)
    if isinstance(key, str):
        keys.append(key)
    children = getattr(node, "children", None)
    if isinstance(children, dict):
        for child in children.values():
            keys.extend(keys_in_page_order(child))
    return keys


class GuideDialogTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.db = Path(self._tmp.name) / "tickets.db"
        db_patch = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        db_patch.start()
        self.addCleanup(db_patch.stop)
        ocr_patch = mock.patch.object(local_ocr, "read_text", wraps=local_ocr.read_text)
        self.ocr = ocr_patch.start()  # counts every OCR run
        self.addCleanup(ocr_patch.stop)
        st.cache_data.clear()  # each test does its own guide lookup
        local_ocr.get_engine()  # load the local models before the network is blocked

    def open_with(self, *uploads):
        self.at = AppTest.from_file(APP, default_timeout=120).run()
        self.at.button(key="open_new_ticket").click().run()
        uploader = self.at.file_uploader(key="ticket_images")
        for name, data in uploads:
            uploader.upload(name, data)
        self.at.run()
        self.assertFalse(self.at.exception)
        self.click_offline("read_screenshot_text")
        self.assertEqual(self.ocr.call_count, len(uploads))

    def click_offline(self, key):
        with mock.patch.object(socket.socket, "connect", no_network), \
             mock.patch.object(socket.socket, "connect_ex", no_network_ex):
            self.at.button(key=key).click().run(timeout=120)
        self.assertFalse(self.at.exception)

    def guide_keys(self):
        try:
            return [self.at.get_by_key("approved_guide")]
        except KeyError:
            return []

    def save(self):
        """Fill the form, Save ticket, and return the saved ticket. OCR must not run again."""
        calls = self.ocr.call_count
        self.at.text_input(key="ticket_title").set_value("VPN geht nicht")
        self.at.text_area(key="ticket_description").set_value("Fehlermeldung beim Verbinden.")
        answer_priority(self.at, "P2")
        self.at.run()
        self.click_offline("save_ticket")
        self.assertEqual(self.ocr.call_count, calls)  # reruns reuse the OCR result
        match = TICKET_ID.search(self.at.success[0].value)
        self.assertIsNotNone(match, self.at.success[0].value)
        with TicketStore(self.db) as store:
            return store.get_ticket(match.group(0))


class ApprovedGuideTest(GuideDialogTest):
    def test_rb_vpn_17_shows_guide_below_ocr_text(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        self.assertIn("RB-VPN-17", self.at.get_by_key("image_preview_1").code[0].value)

        guide = self.at.get_by_key("approved_guide")
        shown = [m.value for m in guide.markdown]
        source = guide.caption[0].value
        print(f"\nGuide shown:\n{chr(10).join(shown)}\n{source}")
        self.assertEqual(shown, ["**Approved guide for RB-VPN-17**", SECTION_TEXT])
        self.assertEqual(source, "Source: NET-002 – VPN-Einrichtung und Fehlerbehebung "
                                 "(data/corpus/pdf/NET-002.pdf) · Section: NET-002.2 — Fehler RB-VPN-17 "
                                 "· Version: 1.0")

        # Below the OCR text: the guide comes after the image preview in the dialog.
        order = keys_in_page_order(self.at._tree)
        self.assertLess(order.index("image_preview_1"), order.index("approved_guide"))
        self.assertLess(order.index("approved_guide"), order.index("save_ticket"))

        # The guide stays across reruns without a second OCR run, and saving still works.
        self.click_offline("use_screenshot_text")
        self.assertEqual(len(self.guide_keys()), 1)
        ticket = self.save()
        self.assertEqual((ticket["title"], ticket["priority"]), ("VPN geht nicht", "P2"))


class NoGuideTest(GuideDialogTest):
    def test_unknown_code_shows_no_guide_and_saves(self):
        self.open_with(("vpn_error.png", synthetic_code_screenshot("RB-VPN-99")))
        self.assertIn("RB-VPN-99", self.at.get_by_key("image_preview_1").code[0].value)
        self.assertEqual(self.guide_keys(), [])
        self.assertNotIn("Approved guide", " ".join(m.value for m in self.at.markdown))
        ticket = self.save()
        self.assertEqual(ticket["priority"], "P2")

    def test_conflicting_codes_show_no_guide_and_save(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()),
                       ("wifi_error.png", synthetic_code_screenshot("RB-NET-32")))
        self.assertIn("RB-NET-32", self.at.get_by_key("image_preview_2").code[0].value)
        self.assertEqual(self.guide_keys(), [])  # RB-VPN-17 alone would match; two codes conflict
        self.save()

    def test_lookup_error_shows_no_guide_and_saves(self):
        with mock.patch.object(guide_lookup, "guide_for_codes", side_effect=RuntimeError("boom")):
            self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
            self.assertEqual(self.guide_keys(), [])
            self.assertFalse(self.at.error)
            self.save()


STEP = "Automatische Uhrzeit eingeschaltet und neu verbunden."
EXPECTED_FEEDBACK = {"guide_id": "NET-002", "section_id": "NET-002.2", "version": "1.0",
                     "error_code": "RB-VPN-17", "attempted_step": STEP, "still_not_fixed": True}
CHAT_MARKER = "CHAT-ONLY-7f3a: mein Passwort ist geheim"


def all_stored_text(db):
    """Every value in every table of the ticket database, as text."""
    conn = sqlite3.connect(db)
    try:
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return " ".join(str(value) for table in tables
                        for row in conn.execute(f"SELECT * FROM {table}") for value in row)
    finally:
        conn.close()


class GuideFeedbackTest(GuideDialogTest):
    def tried(self, step=STEP):
        self.at.checkbox(key="guide_tried").check().run()
        self.assertEqual(self.at.text_area(key="guide_step").label, "Which step did you try?")
        if step is not None:
            self.at.text_area(key="guide_step").set_value(step).run()
        self.assertFalse(self.at.exception)

    def test_option_is_under_the_guide_and_step_shows_when_ticked(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        guide = self.at.get_by_key("approved_guide")
        self.assertEqual(guide.checkbox[0].label, "I tried it; still not fixed")
        self.assertFalse(guide.checkbox[0].value)
        self.assertEqual(len(guide.text_area), 0)  # the step field only after ticking
        self.tried(step=None)
        self.assertEqual(len(self.at.get_by_key("approved_guide").text_area), 1)

    def test_german_labels(self):
        self.at = AppTest.from_file(APP, default_timeout=120)
        self.at.session_state["lang"] = "de"
        self.at.run()
        self.at.button(key="open_new_ticket").click().run()
        self.at.file_uploader(key="ticket_images").upload("vpn_error.png", synthetic_vpn_screenshot())
        self.at.run()
        self.click_offline("read_screenshot_text")
        guide = self.at.get_by_key("approved_guide")
        self.assertEqual(guide.markdown[0].value, "**Freigegebene Anleitung für RB-VPN-17**")
        self.assertEqual(guide.checkbox[0].label, "Ich habe es versucht; das Problem besteht weiterhin")
        self.at.checkbox(key="guide_tried").check().run()
        self.assertEqual(self.at.text_area(key="guide_step").label, "Welchen Schritt haben Sie versucht?")

    def test_confirmed_attempt_survives_reopening_the_ticket(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        self.at.session_state["messages"] = [{"id": "m1", "role": "user", "content": CHAT_MARKER}]
        self.tried()
        ticket = self.save()
        ticket_id = ticket["ticket_id"]
        self.assertIn("NET-002.2 (version 1.0)", self.at.info[-1].value)
        self.assertEqual(ticket["priority"], "P2")  # Priority as answered, unaffected

        # Reopen: a new app session, then the ticket by ID over a new connection.
        reopened = AppTest.from_file(APP, default_timeout=120).run()
        self.assertFalse(reopened.exception)
        self.assertEqual(reopened.session_state["messages"], [])
        with TicketStore(self.db) as store:
            feedback = store.get_guide_feedback(ticket_id)
            again = store.get_ticket(ticket_id)
        print(f"\nReopened {ticket_id}: {feedback}")
        self.assertEqual(feedback, EXPECTED_FEEDBACK)
        self.assertEqual(again, ticket)
        self.assertNotIn(CHAT_MARKER, all_stored_text(self.db))  # the chat is never saved

    def test_ticked_without_step_is_not_saved(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        self.tried(step="   ")
        self.at.text_input(key="ticket_title").set_value("VPN geht nicht")
        self.at.text_area(key="ticket_description").set_value("Fehlermeldung beim Verbinden.")
        answer_priority(self.at, "P2")
        self.at.run()
        self.click_offline("save_ticket")
        self.assertIn("Please write which step of the guide you tried", self.at.error[0].value)
        self.assertFalse(self.at.success)
        self.assertFalse(self.db.exists())

    def test_not_ticked_saves_no_feedback(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        self.at.checkbox(key="guide_tried").check().run()
        self.at.text_area(key="guide_step").set_value(STEP).run()
        self.at.checkbox(key="guide_tried").uncheck().run()
        ticket = self.save()
        with TicketStore(self.db) as store:
            self.assertIsNone(store.get_guide_feedback(ticket["ticket_id"]))

    def test_feedback_is_cleared_when_the_guide_changes(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        self.tried()
        original = guide_lookup.recommend_guide("RB-VPN-17")
        newer = dataclasses.replace(original, version="1.1")
        st.cache_data.clear()
        with mock.patch.object(guide_lookup, "guide_for_codes", return_value=newer):
            self.at.text_input(key="ticket_title").set_value("VPN").run()  # a dialog rerun
        guide = self.at.get_by_key("approved_guide")
        self.assertIn("Version: 1.1", guide.caption[0].value)
        self.assertFalse(guide.checkbox[0].value)  # the attempt was for version 1.0
        self.assertEqual(len(guide.text_area), 0)
        self.assertNotIn("guide_step", self.at.session_state)

    def test_feedback_is_cleared_when_the_guide_goes_away(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        self.tried()
        self.at.file_uploader(key="ticket_images").upload("wifi_error.png", synthetic_code_screenshot("RB-NET-32"))
        self.at.run()
        self.click_offline("read_screenshot_text")  # two codes now conflict: no guide
        self.assertEqual(self.guide_keys(), [])
        self.assertNotIn("guide_tried", self.at.session_state)
        ticket = self.save()
        with TicketStore(self.db) as store:
            self.assertIsNone(store.get_guide_feedback(ticket["ticket_id"]))


if __name__ == "__main__":
    unittest.main()
