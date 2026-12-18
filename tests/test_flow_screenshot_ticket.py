"""End-to-end flow: screenshot -> local OCR -> draft -> P3 -> Save -> ask the chat.

Uses a synthetic VPN error screenshot and a temporary SQLite database
(ticket_tool.TICKET_DB is patched). Steps:

1. Open New ticket, upload the screenshot, Read screenshot text (local OCR,
   every non-loopback connection fails the test), Use screenshot text,
   choose P3, click Save ticket and capture the ticket ID shown.
2. Reopen the app (a new AppTest session) and ask the chat for that ticket's
   status. This step uses the real router and tool-calling model, so it needs
   OPENROUTER_API_KEY; without it the test is skipped.
3. Check the saved ticket and its linked image by ID with a new TicketStore.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_flow_screenshot_ticket -v
"""

import json
import re
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from tickets import local_ocr
from tickets import ticket_tool
from tests.priority_form_presets import answer_priority, priority_answers
from main.search_chunks import read_setting
from tests.test_app_ticket_ocr import no_network, no_network_ex, synthetic_vpn_screenshot
from tickets.ticket_store import TicketStore

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
HAS_KEY = bool(read_setting("OPENROUTER_API_KEY", required=False))
TICKET_ID = re.compile(r"TKT-\d{6}")


def log(text):
    sys.stderr.write(text + "\n")


@unittest.skipUnless(HAS_KEY, "OPENROUTER_API_KEY is not set (needed for the chat step)")
class ScreenshotToTicketFlowTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "tickets.db"
        patcher = mock.patch.object(ticket_tool, "TICKET_DB", self.db)
        patcher.start()
        self.addCleanup(patcher.stop)
        local_ocr.get_engine()  # load the local models before the network is blocked
        self.screenshot = synthetic_vpn_screenshot()

    def tearDown(self):
        self._tmp.cleanup()

    def click_offline(self, at, key):
        with mock.patch.object(socket.socket, "connect", no_network), \
             mock.patch.object(socket.socket, "connect_ex", no_network_ex):
            at.button(key=key).click().run(timeout=120)
        self.assertFalse(at.exception)

    def create_ticket_from_screenshot(self):
        at = AppTest.from_file(APP, default_timeout=120).run()
        at.button(key="open_new_ticket").click().run()
        at.file_uploader(key="ticket_images").upload("vpn_error.png", self.screenshot)
        at.run()
        self.assertFalse(at.exception)

        self.click_offline(at, "read_screenshot_text")
        ocr_text = at.get_by_key("image_preview_1").code[0].value
        self.assertIn("RB-VPN-17", ocr_text)
        log(f"\n[1] OCR text:\n{ocr_text}")

        self.click_offline(at, "use_screenshot_text")
        title = at.text_input(key="ticket_title").value
        description = at.text_area(key="ticket_description").value
        self.assertEqual(title, "Fehlermeldung RB-VPN-17")
        self.assertEqual(set(priority_answers(at)), {None})  # not guessed
        log(f"[2] Draft title: {title}")

        answer_priority(at, "P3")
        at.run()
        self.assertFalse(self.db.exists())  # nothing written before Save
        self.click_offline(at, "save_ticket")
        shown = at.success[0].value
        match = TICKET_ID.search(shown)
        self.assertIsNotNone(match, shown)
        log(f"[3] Shown after Save: {shown}")
        return match.group(0), title, description

    def ask_status_in_new_session(self, ticket_id):
        at = AppTest.from_file(APP, default_timeout=180).run()  # reopened app: new session
        self.assertEqual(at.session_state["messages"], [])
        at.chat_input[0].set_value(f"Wie ist der aktuelle Status von meinem Ticket {ticket_id}?").run()
        self.assertFalse(at.exception)
        reply = at.session_state["messages"][-1]["reply"]
        self.assertNotIn("error", reply)
        shown = " ".join(m.value for m in at.markdown)
        return reply, shown

    def test_screenshot_to_ticket_to_status(self):
        ticket_id, title, description = self.create_ticket_from_screenshot()

        reply, shown = self.ask_status_in_new_session(ticket_id)
        log(f"[4] Chat path: {reply['path']}")
        for call in reply["tool_calls"]:
            log(f"    Tool: {call['name']} {json.dumps(call['args'])} -> {call['result']}")
        log(f"    Answer: {reply['answer']}")
        self.assertEqual(reply["path"], "ticket")
        self.assertEqual(len(reply["tool_calls"]), 1)
        call = reply["tool_calls"][0]
        self.assertEqual((call["name"], call["args"]["ticket_id"].upper()), ("lookup_ticket_status", ticket_id))
        result = json.loads(call["result"])
        self.assertEqual((result["found"], result["status"], result["priority"]), (True, "open", "P3"))
        self.assertIn(ticket_id, reply["answer"])
        self.assertIn(ticket_id, shown)

        with TicketStore(self.db) as store:  # a new connection, by ID only
            ticket = store.get_ticket(ticket_id)
            images = store.get_ticket_images(ticket_id)
        self.assertEqual(
            {k: ticket[k] for k in ("ticket_id", "title", "description", "priority", "status")},
            {"ticket_id": ticket_id, "title": title, "description": description, "priority": "P3",
             "status": "open"},
        )
        self.assertEqual(len(images), 1)
        image = images[0]
        self.assertEqual((image["filename"], image["mime_type"], image["data"]),
                         ("vpn_error.png", "image/png", self.screenshot))
        log(f"[5] Stored {ticket_id}: status={ticket['status']}, priority={ticket['priority']}, "
            f"created_at={ticket['created_at']}, image={image['filename']} "
            f"({image['mime_type']}, {image['size_bytes']} bytes, identical to the upload)")


if __name__ == "__main__":
    unittest.main()
