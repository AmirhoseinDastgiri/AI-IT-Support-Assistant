"""AppTest tests for the New ticket dialog in app.py, with a temporary SQLite file.

The app saves to ticket_tool.TICKET_DB; the tests point it at a temporary file.
No model or API key is needed: the chat backend is never called.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_app_ticket_form -v
"""

import io
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image
from streamlit.testing.v1 import AppTest

from tickets import ticket_tool
from tests.priority_form_presets import answer_priority
from tickets.ticket_store import MAX_IMAGE_BYTES, TicketStore

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
TITLE = "Monitor flackert"
DESCRIPTION = "Der Monitor am Arbeitsplatz 3.14 flackert seit heute Morgen."


def make_image(fmt, color, size=(32, 24)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format=fmt)
    return buffer.getvalue()


PNG = make_image("PNG", "red")
JPEG = make_image("JPEG", "blue")


def ticket_count(db):
    if not db.exists():
        return 0
    conn = sqlite3.connect(db)
    try:
        return conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    finally:
        conn.close()


class NewTicketFormTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "tickets.db"
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.at = AppTest.from_file(APP, default_timeout=60).run()
        self.assertFalse(self.at.exception)

    def tearDown(self):
        self._tmp.cleanup()  # fails on Windows if the app left a connection open

    def open_dialog(self):
        self.at.button(key="open_new_ticket").click().run()
        self.assertFalse(self.at.exception)

    def fill(self, title=TITLE, description=DESCRIPTION, priority="P3"):
        self.at.text_input(key="ticket_title").set_value(title)
        self.at.text_area(key="ticket_description").set_value(description)
        if priority is not None:
            answer_priority(self.at, priority)  # preset of priority-question answers
        self.at.run()
        self.assertFalse(self.at.exception)

    def upload(self, files):
        uploader = self.at.file_uploader(key="ticket_images")
        for name, data in files:
            uploader.upload(name, data)
        self.at.run()
        self.assertFalse(self.at.exception)

    def save(self):
        self.at.button(key="save_ticket").click().run()
        self.assertFalse(self.at.exception)

    def preview_captions(self):
        """Captions of the previewed images (one st.image call with a list)."""
        return [caption for node in self.at.get("image") for caption in node.captions]

    def shown_id(self):
        match = re.search(r"TKT-\d{6}", self.at.success[0].value)
        self.assertIsNotNone(match, self.at.success[0].value)
        return match.group(0)

    def test_no_save_before_click_then_one_ticket_with_two_images(self):
        self.open_dialog()
        self.fill()
        self.upload([("screen.png", PNG), ("photo.jpg", JPEG)])
        # Filled in, two images previewed: nothing on disk yet.
        self.assertEqual(self.preview_captions(), ["screen.png", "photo.jpg"])
        self.assertFalse(self.at.error)
        self.assertFalse(self.db.exists())

        self.save()
        self.assertEqual(ticket_count(self.db), 1)
        ticket_id = self.shown_id()
        with TicketStore(self.db) as store:
            ticket = store.get_ticket(ticket_id)
            images = store.get_ticket_images(ticket_id)
        self.assertEqual((ticket["title"], ticket["priority"], ticket["status"]), (TITLE, "P3", "open"))
        self.assertEqual(
            [(i["filename"], i["mime_type"], i["size_bytes"], i["data"]) for i in images],
            [("screen.png", "image/png", len(PNG), PNG), ("photo.jpg", "image/jpeg", len(JPEG), JPEG)],
        )
        # The form is gone after saving, so it cannot be saved twice.
        # Only "New ticket" is left (plus the screenshot search panel's own Search button).
        self.assertEqual([b.key for b in self.at.button], ["open_new_ticket", "search_screenshot_text",
                                                       "voice_new"])  # Voice panel: pinned New voice
        # The ticket lookup returns status data, never image data.
        lookup = ticket_tool.lookup_ticket_status.invoke({"ticket_id": ticket_id})
        self.assertIn('"found": true', lookup)
        self.assertNotIn("image", lookup)

    def test_ticket_without_images_still_saves(self):
        self.open_dialog()
        self.fill()
        self.save()
        ticket_id = self.shown_id()
        with TicketStore(self.db) as store:
            self.assertIsNotNone(store.get_ticket(ticket_id))
            self.assertEqual(store.get_ticket_images(ticket_id), [])

    def test_more_than_five_images_are_rejected(self):
        self.open_dialog()
        self.fill()
        self.upload([(f"shot{n}.png", PNG) for n in range(6)])
        self.assertIn("at most 5 images", self.at.error[0].value)
        self.assertEqual(self.preview_captions(), [])
        self.save()
        self.assertFalse(self.db.exists())
        self.assertFalse(self.at.success)

    def test_image_over_5_mib_is_rejected(self):
        self.open_dialog()
        self.fill()
        too_big = PNG + b"\0" * (MAX_IMAGE_BYTES - len(PNG) + 1)  # 5 MiB + 1 byte
        self.upload([("ok.png", PNG), ("huge.png", too_big)])
        self.assertIn("huge.png is larger than 5 MiB", self.at.error[0].value)
        self.save()
        self.assertFalse(self.db.exists())

    def test_non_image_with_png_name_is_rejected(self):
        self.open_dialog()
        self.fill()
        self.upload([("fake.png", b"not an image")])
        self.assertIn("fake.png is not a PNG or JPEG image", self.at.error[0].value)
        self.save()
        self.assertFalse(self.db.exists())

    def test_rerun_without_click_saves_nothing(self):
        self.open_dialog()
        self.fill()
        self.upload([("screen.png", PNG)])
        self.at.run()
        self.assertFalse(self.db.exists())

    def test_incomplete_form_is_not_saved(self):
        self.open_dialog()
        self.fill(title="   ", priority=None)
        self.save()
        self.assertFalse(self.db.exists())
        self.assertEqual(self.at.error[0].value, "Please fill in: title.")
        self.assertFalse(self.at.success)

    def test_chat_is_unchanged(self):
        self.assertEqual(len(self.at.chat_input), 1)
        self.assertEqual(self.at.chat_input[0].placeholder, "Ask the IT support assistant")
        self.assertEqual(self.at.session_state["messages"], [])
        self.at.chat_input[0].set_value("   ").run()  # blank input: rejected, backend not called
        self.assertEqual(self.at.error[0].value, "Please enter a question.")
        self.assertFalse(self.db.exists())


if __name__ == "__main__":
    unittest.main()
