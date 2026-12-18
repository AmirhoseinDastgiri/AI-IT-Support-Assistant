"""AppTest tests for "Read screenshot text" in the New ticket dialog.

Uses a synthetic VPN error screenshot showing RB-VPN-17 and a blank image. OCR
runs locally (RapidOCR); connections to any non-loopback address
fail the test while it runs. The ticket store points at a temporary file that must stay absent.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_app_ticket_ocr -v
"""

import io
import re
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw, ImageFont
from streamlit.testing.v1 import AppTest

from tickets import local_ocr
from tickets import ticket_tool
from tests.priority_form_presets import PRESETS, answer_priority, priority_answers
from tickets.ticket_priority_form import QUESTIONS

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
CODE = re.compile(r"\bRB-[A-Z]+-\d+\b")
TITLE = "VPN geht nicht"
DESCRIPTION = "Seit heute Morgen kommt beim Verbinden eine Fehlermeldung."


def font(size, bold=False):
    for path in (Path("C:/Windows/Fonts") / ("segoeuib.ttf" if bold else "segoeui.ttf"),
                 Path("C:/Windows/Fonts/arial.ttf")):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


def synthetic_vpn_screenshot():
    """A made-up VPN client error window showing the code RB-VPN-17."""
    img = Image.new("RGB", (900, 520), (32, 60, 96))
    draw = ImageDraw.Draw(img)
    draw.rectangle((150, 90, 750, 400), fill=(245, 245, 245), outline=(120, 120, 120))
    draw.rectangle((150, 90, 750, 126), fill=(0, 95, 184))
    draw.text((164, 97), "Rheinbridge VPN Client (Test)", font=font(18, bold=True), fill="white")
    draw.text((260, 160), "Verbindung fehlgeschlagen", font=font(24, bold=True), fill=(30, 30, 30))
    draw.text((260, 204), "Fehlercode: RB-VPN-17", font=font(22), fill=(30, 30, 30))
    draw.text((260, 240), "Bitte wende dich an den IT-Support.", font=font(18), fill=(70, 70, 70))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def blank_image():
    buffer = io.BytesIO()
    Image.new("RGB", (400, 300), (240, 240, 240)).save(buffer, format="JPEG")
    return buffer.getvalue()


REAL_CONNECT = socket.socket.connect
REAL_CONNECT_EX = socket.socket.connect_ex
LOOPBACK = ("127.0.0.1", "::1", "localhost")


def is_loopback(address):
    return isinstance(address, tuple) and address[0] in LOOPBACK


def no_network(sock, address, *args):
    """Allow only loopback (AppTest's own event loop uses a local socket pair on
    Windows); any connection to another host fails the test."""
    if not is_loopback(address):
        raise AssertionError(f"network access attempted: {address}")
    return REAL_CONNECT(sock, address, *args)


def no_network_ex(sock, address, *args):
    if not is_loopback(address):
        raise AssertionError(f"network access attempted: {address}")
    return REAL_CONNECT_EX(sock, address, *args)


P2_ANSWERS = tuple(PRESETS["P2"][q.key] for q in QUESTIONS)
NO_ANSWERS = (None,) * len(QUESTIONS)


class ScreenshotDialogTest(unittest.TestCase):
    """Dialog open with the two images uploaded; fields left blank."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "tickets.db"
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        local_ocr.get_engine()  # load the local models before the network is blocked
        self.at = AppTest.from_file(APP, default_timeout=120).run()
        self.at.button(key="open_new_ticket").click().run()
        uploader = self.at.file_uploader(key="ticket_images")
        uploader.upload("vpn_error.png", synthetic_vpn_screenshot())
        uploader.upload("blank.jpg", blank_image())
        self.at.run()
        self.assertFalse(self.at.exception)

    def tearDown(self):
        self._tmp.cleanup()

    def fill(self, title=TITLE, description=DESCRIPTION, priority="P2"):
        if title is not None:
            self.at.text_input(key="ticket_title").set_value(title)
        if description is not None:
            self.at.text_area(key="ticket_description").set_value(description)
        if priority is not None:
            answer_priority(self.at, priority)
        self.at.run()
        self.assertFalse(self.at.exception)

    def click_offline(self, key):
        """Click a dialog button with every non-loopback connection failing the test."""
        with mock.patch.object(socket.socket, "connect", no_network), \
             mock.patch.object(socket.socket, "connect_ex", no_network_ex):
            self.at.button(key=key).click().run(timeout=120)
        self.assertFalse(self.at.exception)

    def read_text(self):
        self.click_offline("read_screenshot_text")

    def preview(self, number):
        return self.at.get_by_key(f"image_preview_{number}")

    def fields(self):
        return (self.at.text_input(key="ticket_title").value,
                self.at.text_area(key="ticket_description").value,
                priority_answers(self.at))


class ReadScreenshotTextTest(ScreenshotDialogTest):

    def test_synthetic_screenshot_shows_rb_vpn_17(self):
        self.assertEqual(len(self.at.code), 0)  # no text before the click
        self.read_text()

        text = self.preview(1).code[0].value
        print(f"\nText read from vpn_error.png:\n{text}")
        self.assertEqual(CODE.findall(text), ["RB-VPN-17"])
        self.assertEqual(self.preview(1).caption[0].value, "Text read locally from this image:")

        # The blank image says so instead of guessing.
        self.assertEqual(len(self.preview(2).code), 0)
        self.assertEqual(self.preview(2).info[0].value, "No readable text found in this image.")

    def test_reading_text_changes_no_field_and_saves_nothing(self):
        self.fill()
        self.read_text()
        self.assertEqual(self.fields(), (TITLE, DESCRIPTION, P2_ANSWERS))
        self.assertFalse(self.at.success)
        self.assertFalse(self.db.exists())

    def test_ocr_failure_shows_short_error(self):
        with mock.patch.object(local_ocr, "read_text", side_effect=RuntimeError("boom")):
            self.read_text()
        for number in (1, 2):
            self.assertEqual(self.preview(number).error[0].value, "Could not read text from this image.")
        self.assertFalse(self.db.exists())


class UseScreenshotTextTest(ScreenshotDialogTest):
    def test_button_appears_only_after_text_is_shown(self):
        self.assertNotIn("use_screenshot_text", [b.key for b in self.at.button])
        self.read_text()
        self.assertIn("use_screenshot_text", [b.key for b in self.at.button])

    def test_vpn_draft_includes_rb_vpn_17(self):
        self.read_text()
        shown = self.preview(1).code[0].value
        self.click_offline("use_screenshot_text")
        title, description, priority = self.fields()
        print(f"\nDraft title: {title}\nDraft description:\n{description}")
        self.assertEqual(title, "Fehlermeldung RB-VPN-17")
        self.assertEqual(CODE.findall(title), ["RB-VPN-17"])
        self.assertIn("Fehlercode laut Screenshot: RB-VPN-17", description)
        self.assertIn(shown, description)  # the displayed OCR text, unchanged
        self.assertNotIn("blank.jpg", description)  # no text there, nothing added
        self.assertEqual(priority, NO_ANSWERS)  # never guessed
        self.assertIn("Filled from screenshot text: title and description.", self.at.info[-1].value)
        self.assertFalse(self.at.success)
        self.assertFalse(self.db.exists())

    def test_user_edits_are_preserved(self):
        self.fill(title="Mein eigener Titel", description=None, priority=None)
        self.read_text()
        self.click_offline("use_screenshot_text")
        title, description, priority = self.fields()
        self.assertEqual(title, "Mein eigener Titel")
        self.assertIn("RB-VPN-17", description)
        self.assertEqual(priority, NO_ANSWERS)
        self.assertIn("Kept your text in: title.", self.at.info[-1].value)

        # A later edit to the filled description is kept on a second click.
        self.at.text_area(key="ticket_description").set_value("Von mir geändert.").run()
        self.click_offline("use_screenshot_text")
        self.assertEqual(self.fields()[:2], ("Mein eigener Titel", "Von mir geändert."))
        self.assertIn("Kept your text in: title and description.", self.at.info[-1].value)
        self.assertFalse(self.db.exists())

    def test_filled_fields_and_priority_are_untouched(self):
        self.fill()
        self.read_text()
        self.click_offline("use_screenshot_text")
        self.assertEqual(self.fields(), (TITLE, DESCRIPTION, P2_ANSWERS))
        self.assertFalse(self.db.exists())


class LocalOcrTest(unittest.TestCase):
    def test_only_bytes_are_accepted(self):
        with self.assertRaises(TypeError):  # a str could be fetched as a URL by the engine
            local_ocr.read_text("https://example.invalid/screenshot.png")


if __name__ == "__main__":
    unittest.main()
