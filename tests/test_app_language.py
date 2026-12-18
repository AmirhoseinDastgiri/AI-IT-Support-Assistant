"""English / Deutsch selector and the translated New ticket form (AppTest, no model).

- Default English, kept per session; the selector at the top sets the form's language.
- Switching inside the open dialog, English -> Deutsch -> English, keeps the
  title, description, every priority answer and the attached image.
- Validation, the screenshot-draft notice (local OCR, no network) and the pending confirmation in German.
- Stored values and the policy result are the same in both languages.
- The shared dictionary has both languages for every entry, with the same placeholders.

Run from the repository root:
    venv\\Scripts\\python.exe -m unittest tests.test_app_language -v
"""

import re
import socket
import string
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import langchain_openai
from streamlit.testing.v1 import AppTest

from main import priority_tool
from tickets import ticket_priority_form
from tickets import ticket_tool
from app import ui_text
from tests.priority_form_presets import PRESETS, answer_priority, priority_answers
from tests.test_app_ticket_form import PNG
from tests.test_app_ticket_ocr import no_network, no_network_ex, synthetic_vpn_screenshot
from tickets.ticket_priority_form import QUESTIONS
from tickets.ticket_store import PRIORITY_PENDING, PRIORITY_SET, TicketStore

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
TITLE = "Drucker im 2. OG druckt nicht"
DESCRIPTION = "Synthetischer Test: Der Drucker im 2. OG zeigt einen Papierstau, obwohl kein Papier klemmt."


def no_model(*args, **kwargs):
    raise AssertionError("a language model was called")


class LanguageTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "tickets.db"
        for patcher in (mock.patch.object(ticket_tool, "TICKET_DB", self.db),
                        mock.patch.object(langchain_openai.ChatOpenAI, "__init__", no_model)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.classify = mock.Mock(wraps=priority_tool.classify)
        spy = mock.patch.object(ticket_priority_form, "classify", self.classify)
        spy.start()
        self.addCleanup(spy.stop)
        self.at = AppTest.from_file(APP, default_timeout=60).run()
        self.assertFalse(self.at.exception)

    def tearDown(self):
        self._tmp.cleanup()

    def run_ok(self):
        self.at.run()
        self.assertFalse(self.at.exception)

    def open_dialog(self):
        self.at.button(key="open_new_ticket").click()
        self.run_ok()

    def fill(self, preset="P2", image=True):
        self.at.text_input(key="ticket_title").set_value(TITLE)
        self.at.text_area(key="ticket_description").set_value(DESCRIPTION)
        if image:
            self.at.file_uploader(key="ticket_images").upload("screen.png", PNG)
        answer_priority(self.at, preset)
        self.run_ok()

    def switch_in_dialog(self, lang):
        self.at.segmented_control(key="lang_in_dialog").set_value(lang)
        self.run_ok()

    def form_input(self):
        images = [caption for node in self.at.get("image") for caption in node.captions]
        return (self.at.text_input(key="ticket_title").value, self.at.text_area(key="ticket_description").value,
                priority_answers(self.at), images)

    def form_texts(self):
        return {"title": self.at.text_input(key="ticket_title").label,
                "impact": self.at.radio(key="prio_impact").label,
                "impact_options": list(self.at.radio(key="prio_impact").options),
                "save": self.at.button(key="save_ticket").label,
                "lang_in_dialog": self.at.segmented_control(key="lang_in_dialog").value}

    def save(self):
        self.at.button(key="save_ticket").click()
        self.run_ok()

    def saved_ticket(self):
        ticket_id = re.search(r"TKT-\d{6}", self.at.success[0].value).group(0)
        with TicketStore(self.db) as store:
            return store.get_ticket(ticket_id), store.get_ticket_images(ticket_id)

    # --- tests -------------------------------------------------------------

    def test_default_is_english_and_kept_per_session(self):
        self.assertEqual(self.at.segmented_control(key="lang").value, "en")
        self.assertEqual(self.at.session_state["lang"], "en")
        self.assertEqual(self.at.button(key="open_new_ticket").label, "New ticket")
        self.at.segmented_control(key="lang").set_value("de")
        self.run_ok()
        self.assertEqual(self.at.button(key="open_new_ticket").label, "Neues Ticket")
        self.run_ok()  # later reruns of the same session keep it
        self.assertEqual(self.at.session_state["lang"], "de")
        self.open_dialog()
        self.assertEqual(self.form_texts()["title"], "Titel")
        self.assertEqual(self.form_texts()["lang_in_dialog"], "de")
        # A new session starts in English again.
        other = AppTest.from_file(APP, default_timeout=60).run()
        self.assertEqual(other.segmented_control(key="lang").value, "en")

    def test_switching_both_ways_keeps_all_input(self):
        self.open_dialog()
        self.fill("P2")
        before = self.form_input()
        self.assertEqual(before[:2], (TITLE, DESCRIPTION))
        self.assertEqual(before[2], tuple(PRESETS["P2"][q.key] for q in QUESTIONS))
        self.assertEqual(before[3], ["screen.png"])
        english = self.form_texts()
        self.assertEqual((english["title"], english["impact"], english["save"]),
                         ("Title", "Who is affected?", "Save ticket"))

        self.switch_in_dialog("de")
        self.assertEqual(self.form_input(), before)  # nothing lost
        german = self.form_texts()
        self.assertEqual((german["title"], german["impact"], german["save"], german["lang_in_dialog"]),
                         ("Titel", "Wer ist betroffen?", "Ticket speichern", "de"))
        self.assertEqual(german["impact_options"],
                         ["Nur ich", "Mehrere Personen oder ein Team", "Das ganze Unternehmen", "Unbekannt"])
        self.assertEqual(self.at.segmented_control(key="lang").value, "de")  # the top selector follows
        self.assertEqual(self.at.session_state["prio_impact"], "Several people or a team")  # stable value

        self.switch_in_dialog("en")
        self.assertEqual(self.form_input(), before)
        self.assertEqual(self.form_texts(), english)
        self.assertEqual(self.at.segmented_control(key="lang").value, "en")
        self.assertFalse(self.db.exists())  # switching never saves

        # The kept input still saves, with the same values as without a switch.
        self.save()
        ticket, images = self.saved_ticket()
        self.assertEqual((ticket["title"], ticket["description"], ticket["priority"], ticket["priority_status"]),
                         (TITLE, DESCRIPTION, "P2", PRIORITY_SET))
        self.assertEqual([i["filename"] for i in images], ["screen.png"])

    def test_german_validation_messages(self):
        self.at.segmented_control(key="lang").set_value("de")
        self.run_ok()
        self.open_dialog()
        self.at.text_area(key="ticket_description").set_value(DESCRIPTION)
        self.run_ok()
        self.save()
        self.assertEqual(self.at.error[0].value, "Bitte ausfüllen: Titel.")
        self.at.text_input(key="ticket_title").set_value(TITLE)
        answers = dict(PRESETS["P2"])
        del answers["prio_impact"]
        answer_priority(self.at, answers)
        self.run_ok()
        self.save()
        self.assertEqual(self.at.error[0].value,
                         "Bitte beantworten Sie alle Fragen zur Priorität (wählen Sie „Unbekannt“, wenn Sie "
                         "unsicher sind): Wer ist betroffen?")
        self.at.file_uploader(key="ticket_images").upload("notes.png", b"not an image")
        self.run_ok()
        self.assertEqual(self.at.error[0].value, "Bilder nicht akzeptiert: notes.png ist kein PNG- oder JPEG-Bild.")
        self.classify.assert_not_called()
        self.assertFalse(self.db.exists())

    def test_german_pending_confirmation_and_same_stored_values(self):
        self.at.segmented_control(key="lang").set_value("de")
        self.run_ok()
        self.open_dialog()
        self.fill("pending")  # who is affected: Unbekannt
        self.save()
        self.classify.assert_not_called()  # an applicable Unknown never reaches classify
        ticket, images = self.saved_ticket()
        self.assertEqual((ticket["title"], ticket["priority"], ticket["priority_status"]),
                         (TITLE, None, PRIORITY_PENDING))
        self.assertEqual(len(images), 1)
        self.assertTrue(self.at.success[0].value.startswith("Ticket gespeichert. Ticket-ID: **TKT-"))
        self.assertEqual(self.at.info[0].value, ui_text.TEXT["pending_saved"]["de"])
        captions = [c.value for c in self.at.caption]
        self.assertIn("Es fehlen Angaben dazu, wer betroffen ist; daher legt die IT die Priorität fest.", captions)

        # Switching the confirmation back to English rewords it, nothing else changes.
        self.switch_in_dialog("en")
        self.assertIn("pending IT review", self.at.info[0].value)
        self.assertIn("More information is needed about who is affected, so IT will set the priority.",
                      [c.value for c in self.at.caption])
        with TicketStore(self.db) as store:
            self.assertEqual(len(store.list_pending_review()), 1)

    def test_german_draft_notice(self):
        self.at.segmented_control(key="lang").set_value("de")
        self.run_ok()
        self.open_dialog()
        self.at.text_area(key="ticket_description").set_value(DESCRIPTION)
        self.at.file_uploader(key="ticket_images").upload("vpn_error.png", synthetic_vpn_screenshot())
        self.run_ok()
        with mock.patch.object(socket.socket, "connect", no_network), \
             mock.patch.object(socket.socket, "connect_ex", no_network_ex):
            self.at.button(key="read_screenshot_text").click().run(timeout=120)
            self.assertEqual(self.at.button(key="use_screenshot_text").label, "Screenshot-Text übernehmen")
            self.at.button(key="use_screenshot_text").click().run(timeout=120)
        self.assertFalse(self.at.exception)
        self.assertEqual(self.at.info[-1].value,
                         "Aus dem Screenshot-Text ausgefüllt: Titel. Ihr Text wurde beibehalten in: Beschreibung. "
                         "Bitte prüfen Sie den Entwurf und beantworten Sie die Fragen zur Priorität selbst.")
        self.assertEqual(self.at.text_area(key="ticket_description").value, DESCRIPTION)  # kept
        self.assertEqual(set(priority_answers(self.at)), {None})  # no priority answer guessed
        self.assertFalse(self.db.exists())


class DictionaryTest(unittest.TestCase):
    def test_every_entry_has_both_languages_and_the_same_placeholders(self):
        def fields(text):
            return sorted(name for _, name, _, _ in string.Formatter().parse(text) if name)

        for key, entry in ui_text.TEXT.items():
            self.assertEqual(set(entry), set(ui_text.LANGUAGES), key)
            self.assertEqual(bool(entry["en"]), bool(entry["de"]), key)  # help text: both or neither
            self.assertEqual(fields(entry["en"]), fields(entry["de"]), key)

    def test_english_question_text_is_the_stable_form_text(self):
        for q in QUESTIONS:
            self.assertEqual(ui_text.t(f"{q.key}_label", "en"), q.label)
            for answer in q.labels:
                self.assertEqual(ui_text.translate_answer(answer, "en"), answer)

    def test_pending_reason(self):
        missing = {"status": "needs_clarification", "missing_fields": ["impact", "urgency"]}
        self.assertEqual(ui_text.pending_reason(missing, "en"),
                         "More information is needed about who is affected and how much it disrupts work, "
                         "so IT will set the priority.")
        self.assertEqual(ui_text.pending_reason(missing, "de"),
                         "Es fehlen Angaben dazu, wer betroffen ist und wie stark die Arbeit beeinträchtigt ist; "
                         "daher legt die IT die Priorität fest.")
        conflict = {"status": "needs_clarification", "conflicts": ["x"]}
        self.assertEqual(ui_text.pending_reason(conflict, "de"),
                         "Einige Ihrer Antworten widersprechen sich, daher prüft die IT sie.")


if __name__ == "__main__":
    unittest.main()
