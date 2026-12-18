"""The IT ticket detail view: all saved fields, inline screenshots and the
IT-only "Get AI suggestion" button (it_demo_app.py, ai_hint.py).

Synthetic tickets only. The model is a recording mock that replaces
ai_hint.make_llm; a real ChatOpenAI and every non-loopback connection fail the
test. OCR is the real local RapidOCR on a synthetic screenshot. The database
must stay byte-for-byte unchanged, also after the button is clicked.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_it_ticket_detail -v
"""

import base64
import hashlib
import json
import os
import re
import socket
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

import langchain_openai
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from app import demo_auth
from tests.test_app_ticket_ocr import blank_image, no_network, no_network_ex, synthetic_vpn_screenshot
from tests.test_it_demo_app import CREATED, FEEDBACK, IT_APP, ROOT, STEP, ItPageBase, signed_in_it_page
from tickets import ai_hint, ai_hint_frozen, local_ocr
from tickets.ticket_store import TicketStore

TITLE = "VPN verbindet nicht"
DESCRIPTION = "Seit heute früh bricht die VPN-Verbindung beim Anmelden ab. Synthetischer Test."


def no_model(*args, **kwargs):
    raise AssertionError("a real language model was created")


class RecordingModel:
    """Stands in for the chat model: records every call and returns a fixed reply."""

    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.reply if isinstance(self.reply, str) else json.dumps(self.reply))


SUPPORTED = {
    "evidence": [{"source": "Error code the employee confirmed", "quote": "RB-VPN-17"},
                 {"source": "Ticket description", "quote": "bricht die VPN-Verbindung beim Anmelden ab"}],
    "sufficient": True,
    "possible_cause": "The VPN client rejects the sign-in with error RB-VPN-17, possibly a clock mismatch.",
    "next_check": "Compare the laptop clock with the VPN gateway time and check the client log for RB-VPN-17.",
}


class ItTicketDetailTest(ItPageBase):
    def setUp(self):
        super().setUp()
        self.screenshot, self.blank = synthetic_vpn_screenshot(), blank_image()
        with TicketStore(self.db) as store:
            self.ticket = store.create_ticket(TITLE, DESCRIPTION, "P2", CREATED, department="sales",
                                              images=[("vpn_fehler.png", self.screenshot),
                                                      ("leer.jpg", self.blank)],
                                              guide_feedback=dict(FEEDBACK))
            self.pending = store.create_ticket("Laptop langsam", "Startet sehr langsam.", None, CREATED,
                                               priority_pending=True)

    def offline(self, model=None, make_llm=None):
        """Network blocked, real ChatOpenAI blocked, make_llm replaced (by a mock returning model)."""
        stack = ExitStack()
        stack.enter_context(mock.patch.object(socket.socket, "connect", no_network))
        stack.enter_context(mock.patch.object(socket.socket, "connect_ex", no_network_ex))
        stack.enter_context(mock.patch.object(langchain_openai.ChatOpenAI, "__init__", no_model))
        self.make_llm = make_llm or mock.Mock(return_value=model)
        stack.enter_context(mock.patch.object(ai_hint, "make_llm", self.make_llm))
        self.read_text = mock.Mock(wraps=local_ocr.read_text)
        stack.enter_context(mock.patch.object(local_ocr, "read_text", self.read_text))
        return stack

    def open(self, ticket_id, model=None, make_llm=None):
        before = self.fingerprint()
        with self.offline(model, make_llm):
            at = signed_in_it_page()
            at.query_params["ticket"] = ticket_id
            at.run()
        self.assertFalse(at.exception)
        self.assertEqual(self.fingerprint(), before)
        return at

    def click_hint(self, at, model=None, make_llm=None):
        before = self.fingerprint()
        with self.offline(model, make_llm):
            at.button(key="get_ai_hint").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(self.fingerprint(), before, "the AI suggestion changed the database")
        return at

    # -- fields and screenshots -------------------------------------------------

    def test_all_saved_fields_are_shown(self):
        at = self.open(self.ticket)
        fields = at.get_by_key("ticket_fields")
        self.assertEqual([c.value for c in fields.code], [TITLE, DESCRIPTION])
        facts = fields.markdown[0].value
        for part in ("**Department:** Sales", "**Status:** Open", "**Priority:** P2", "**Priority status:** Set",
                     "**Created:** 18.12.2026 17:00 (Friday), Europe/Berlin",
                     "**SLA:** First response due 21.12.2026 09:00 (Montag), Europe/Berlin",
                     "2026-12-21T09:00:00+01:00"):
            self.assertIn(part, facts)
        self.assertEqual(self.metrics(at), {"Status": "Open", "Priority": "P2",
                                            "First response due": "21.12.2026 09:00"})
        box = at.get_by_key("guide_feedback")
        self.assertIn("RB-VPN-17", box.markdown[0].value)
        self.assertEqual(box.code[0].value, STEP)

    def test_pending_ticket_fields(self):
        facts = self.open(self.pending).get_by_key("ticket_fields").markdown[0].value
        self.assertIn("**Priority:** none yet", facts)
        self.assertIn("**Priority status:** Pending IT review", facts)
        self.assertIn("**SLA:** No SLA clock: the priority is pending IT review.", facts)
        self.assertIn("**Department:** Unknown", facts)

    def test_screenshots_inline_in_upload_order(self):
        at = self.open(self.ticket)
        images = [node.proto.imgs[0] for node in at.get_by_key("screenshots").get("image")]
        self.assertEqual([i.caption.split(" (")[0] for i in images], ["1. vpn_fehler.png", "2. leer.jpg"])
        self.assertEqual([i.alt for i in images],
                         [f"Screenshot {n} that the employee attached to ticket {self.ticket}" for n in (1, 2)])
        self.assertTrue(all(i.url for i in images))

    def test_ticket_without_screenshots(self):
        at = self.open(self.pending)
        self.assertIn("No screenshots were saved with this ticket.", [i.value for i in at.info])
        self.assertEqual(len(at.get("image")), 0)

    # -- AI suggestion ----------------------------------------------------------

    def test_no_model_call_or_ocr_on_page_load(self):
        model = RecordingModel(SUPPORTED)
        at = self.open(self.ticket, model)
        self.make_llm.assert_not_called()
        self.assertEqual(model.calls, [])
        self.read_text.assert_not_called()  # OCR also waits for the click
        self.assertEqual(at.button(key="get_ai_hint").label, "Get AI suggestion")
        with self.assertRaises(KeyError):
            at.get_by_key("ai_hint")
        # Reruns from other widgets (here: opening another ticket) call nothing either.
        with self.offline(model):
            at.text_input(key="ticket").set_value(self.pending).run()
        self.assertFalse(at.exception)
        self.make_llm.assert_not_called()
        self.assertEqual(model.calls, [])

    def test_hint_uses_text_and_local_ocr_never_images(self):
        model = RecordingModel(SUPPORTED)
        at = self.click_hint(self.open(self.ticket), model)

        self.assertEqual(len(model.calls), 1)
        system, human = model.calls[0]
        self.assertTrue(all(isinstance(m.content, str) for m in (system, human)))  # no image parts
        sent = json.loads(human.content)
        self.assertEqual(list(sent["ticket_text"]), ["Ticket title", "Ticket description",
                                                     "Error code the employee confirmed",
                                                     "Step the employee says they tried"])
        self.assertEqual(sent["ticket_text"]["Ticket title"], TITLE)
        ocr = sent["ocr_lines"]  # only screenshot 1 has text; the blank image gives no line
        self.assertTrue(ocr and all(re.fullmatch(r"S1-L\d+", line_id) for line_id in ocr), ocr)
        self.assertTrue(any("RB-VPN-17" in line for line in ocr.values()))  # read locally from the screenshot
        everything = system.content + human.content
        for image in (self.screenshot, self.blank):
            self.assertNotIn(base64.b64encode(image[:48]).decode()[:40], everything)
        self.assertNotIn("data:image", everything)
        self.assertEqual(self.read_text.call_count, 2)  # both screenshots, on this machine

        box = at.get_by_key("ai_hint")
        texts = [m.value for m in box.markdown]
        self.assertIn(":orange-badge[:material/warning: Unverified AI hint]", texts)
        self.assertEqual([c.value for c in box.code], ["RB-VPN-17", "bricht die VPN-Verbindung beim Anmelden ab"])
        self.assertIn("**Possible cause**", texts)
        self.assertIn("**Next check to try**", texts)
        self.assertTrue(any("gateway time" in t for t in texts))
        self.assertFalse(box.warning)
        self.assertIn("No images were sent", box.caption[-1].value)
        # Priority and SLA as before.
        self.assertEqual(self.metrics(at), {"Status": "Open", "Priority": "P2",
                                            "First response due": "21.12.2026 09:00"})

    def test_hint_is_kept_for_its_ticket_only(self):
        model = RecordingModel(SUPPORTED)
        at = self.click_hint(self.open(self.ticket), model)
        with self.offline(model):
            at.run()  # a plain rerun: the hint stays, no second call
            self.assertTrue(at.get_by_key("ai_hint"))
            at.text_input(key="ticket").set_value(self.pending).run()
        self.assertEqual(len(model.calls), 1)
        with self.assertRaises(KeyError):
            at.get_by_key("ai_hint")

    def test_invented_quotes_mean_insufficient_evidence(self):
        model = RecordingModel({
            "evidence": [{"source": "Ticket description", "quote": "Zertifikat abgelaufen am 01.12."}],
            "sufficient": True, "possible_cause": "An expired certificate.",
            "next_check": "Ask the employee for the full error text."})
        box = self.click_hint(self.open(self.ticket), model).get_by_key("ai_hint")
        self.assertIn("Not enough evidence", box.warning[0].value)
        texts = [m.value for m in box.markdown]
        self.assertNotIn("**Possible cause**", texts)
        self.assertFalse(any("certificate" in t for t in texts))
        self.assertEqual(len(box.code), 0)
        self.assertIn("1 quote(s) from the model do not occur in the ticket", " ".join(c.value for c in box.caption))
        self.assertIn("Ask the employee for the full error text\\.", texts)

    def test_model_says_insufficient(self):
        model = RecordingModel({"evidence": [{"source": "Ticket title", "quote": "langsam"}],
                                "sufficient": False, "possible_cause": "Too many startup programs.",
                                "next_check": "Ask which programs start automatically."})
        box = self.click_hint(self.open(self.pending), model).get_by_key("ai_hint")
        self.assertIn("Not enough evidence", box.warning[0].value)
        self.assertNotIn("**Possible cause**", [m.value for m in box.markdown])
        self.assertEqual([c.value for c in box.code], ["langsam"])
        sent = json.loads(model.calls[0][1].content)
        self.assertEqual(list(sent["ticket_text"]), ["Ticket title", "Ticket description"])  # no feedback
        self.assertEqual(sent["ocr_lines"], {})  # no screenshots

    def test_errors_are_shown_briefly(self):
        for make_llm, message in (
                (mock.Mock(side_effect=ai_hint.HintError("AI suggestions are not set up: x")),
                 "AI suggestions are not set up: x"),
                (mock.Mock(return_value=RecordingModel("not json")), "The AI answer could not be read. Try again."),
                (mock.Mock(side_effect=RuntimeError("secret detail")), "The AI suggestion failed. Try again later.")):
            at = self.click_hint(self.open(self.ticket), make_llm=make_llm)
            self.assertEqual(at.error[0].value, message)
            with self.assertRaises(KeyError):
                at.get_by_key("ai_hint")

    def test_ocr_failure_still_gives_a_text_hint(self):
        model = RecordingModel(SUPPORTED)
        at = self.open(self.ticket)
        with self.offline(model), mock.patch.object(local_ocr, "read_text", side_effect=RuntimeError("boom")):
            at.button(key="get_ai_hint").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(json.loads(model.calls[0][1].content)["ocr_lines"], {})
        box = at.get_by_key("ai_hint")
        self.assertIn("OCR failed for screenshot\\(s\\) 1, 2", box.caption[-1].value)
        # The quote is still evidence, but from the saved error code, not from a screenshot.
        labels = [c.value for c in box.caption]
        self.assertIn("Error code the employee confirmed", labels)
        self.assertFalse(any(label.startswith("Screenshot 1") for label in labels))

    def test_signed_out_page_has_no_button_and_calls_nothing(self):
        with self.offline(RecordingModel(SUPPORTED)):
            at = AppTest.from_file(IT_APP, default_timeout=60)
            at.query_params["ticket"] = self.ticket
            at.run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.button), 0)
        self.assertIn("IT sign-in required", at.error[0].value)
        self.make_llm.assert_not_called()

    def test_signing_out_after_load_removes_the_button(self):
        model = RecordingModel(SUPPORTED)
        at = self.open(self.ticket)
        at.session_state[demo_auth.SIGNED_IN_KEY] = False  # signed out between load and click
        with self.offline(model):
            at.run()
        self.assertEqual(len(at.button), 0)
        self.assertEqual(model.calls, [])


FROZEN_V1_SHA256 = "ea751db0421b4a214743b561ff2eae857c6d21c5e21837118255c32378c0e9f2"  # baseline eval 0940
FROZEN_V2_SHA256 = "96edae542ae26edc50c8d4411c82308cddbc10ed1e6470cf54d9ab8b75e99bd4"  # conflict_v1 eval 1010
HAIKU = "anthropic/claude-haiku-4.5"
CHAT_MODEL = "openai/gpt-4o-mini"


class FakeChatOpenAI:
    """Replaces langchain_openai.ChatOpenAI: records how it was built and every call."""
    instances = []

    def __init__(self, **kwargs):
        self.kwargs, self.calls = kwargs, []
        FakeChatOpenAI.instances.append(self)

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=json.dumps(SUPPORTED))


class HintSettingsMixin:
    """Settings from a clean environment only: the real .env is hidden, the key is a dummy."""

    def isolate_settings(self, **env):
        from main import search_chunks

        values = {"OPENROUTER_API_KEY": "sk-test-dummy", "OPENROUTER_CHAT_MODEL": CHAT_MODEL, **env}
        cleaned = {k: v for k, v in os.environ.items() if k not in ("IT_HINT_MODEL", "OPENROUTER_API_KEY",
                                                                     "OPENROUTER_CHAT_MODEL")}
        for patcher in (mock.patch.dict(os.environ, {**cleaned, **{k: v for k, v in values.items() if v}},
                                        clear=True),
                        mock.patch.object(search_chunks, "ENV_FILE", Path(tempfile.gettempdir()) / "no-such.env"),
                        mock.patch.object(langchain_openai, "ChatOpenAI", FakeChatOpenAI)):
            patcher.start()
            self.addCleanup(patcher.stop)
        FakeChatOpenAI.instances = []


class HintModelSelectionTest(HintSettingsMixin, unittest.TestCase):
    def test_default_is_haiku_not_the_chat_model(self):
        self.isolate_settings()
        llm = ai_hint.make_llm()
        self.assertEqual(llm.kwargs["model"], HAIKU)
        self.assertEqual(llm.kwargs["api_key"], "sk-test-dummy")
        self.assertEqual(llm.kwargs["temperature"], 0)
        self.assertEqual(llm.calls, [])  # building the model calls nothing

    def test_it_hint_model_setting_wins(self):
        self.isolate_settings(IT_HINT_MODEL="example/other-model")
        self.assertEqual(ai_hint.make_llm().kwargs["model"], "example/other-model")
        self.assertEqual(os.environ["OPENROUTER_CHAT_MODEL"], CHAT_MODEL)  # the chat setting is untouched

    def test_missing_key_builds_no_model(self):
        self.isolate_settings(OPENROUTER_API_KEY="")
        with self.assertRaises(ai_hint.HintError):
            ai_hint.make_llm()
        self.assertEqual(FakeChatOpenAI.instances, [])

    def test_employee_chat_and_rag_do_not_read_it_hint_model(self):
        for path in [*(ROOT / "main").glob("*.py"), ROOT / "tickets" / "ticket_tool.py", ROOT / "app" / "employee_app.py"]:
            self.assertNotIn("IT_HINT_MODEL", path.read_text(encoding="utf-8"), path.name)
        self.assertNotIn('read_setting("OPENROUTER_CHAT_MODEL"',
                         (ROOT / "tickets" / "ai_hint.py").read_text(encoding="utf-8"))  # mentioned in docs only

    def test_eval_prompts_stay_frozen(self):
        import it_hint_eval
        import it_hint_prompt_eval

        sha = lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()  # noqa: E731
        self.assertEqual(sha(ai_hint_frozen.PROMPT_V1_BASE), FROZEN_V1_SHA256)
        self.assertEqual(sha(ai_hint_frozen.PROMPT_V2_CONFLICT), FROZEN_V2_SHA256)
        self.assertEqual(it_hint_prompt_eval.VARIANT_PROMPT, ai_hint_frozen.PROMPT_V2_CONFLICT)
        self.assertIs(it_hint_eval.ai_hint, ai_hint_frozen)  # both evals use the frozen copy
        self.assertIs(it_hint_prompt_eval.ai_hint, ai_hint_frozen)
        # The frozen user message is still {label: text} with OCR text as one source.
        sources = ai_hint_frozen.collect_sources({"title": "T", "description": "D"}, None, {1: ["A", "B"]})
        self.assertEqual(json.loads(ai_hint_frozen.build_messages(sources)[1].content),
                         {"Ticket title": "T", "Ticket description": "D",
                          "Screenshot 1 (text read by local OCR)": "A\nB"})

    def test_production_prompt_has_its_own_version_and_keeps_the_conflict_rule(self):
        self.assertEqual(ai_hint.PROMPT_VERSION, "v3_ocr_line_ids")
        self.assertNotIn(ai_hint.SYSTEM_PROMPT, (ai_hint_frozen.PROMPT_V1_BASE, ai_hint_frozen.PROMPT_V2_CONFLICT))
        self.assertIn(ai_hint_frozen.CONFLICT_RULE.strip(), ai_hint.SYSTEM_PROMPT)  # tested wording, unchanged
        self.assertIn("cite only the line ID", ai_hint.SYSTEM_PROMPT)
        self.assertIn("The ticket title alone is never enough", ai_hint.SYSTEM_PROMPT)
        hint_input = ai_hint.collect_input({"title": "x", "description": "y"}, None, {})
        self.assertEqual(ai_hint.build_messages(hint_input)[0].content, ai_hint.SYSTEM_PROMPT)


class HintButtonUsesHaikuTest(HintSettingsMixin, ItPageBase):
    """The page with the real make_llm and a fake ChatOpenAI: which model, and when."""

    def setUp(self):
        super().setUp()
        self.isolate_settings()
        with TicketStore(self.db) as store:
            self.ticket = store.create_ticket(TITLE, DESCRIPTION, "P2", CREATED)

    def run_offline(self, step):
        before = self.fingerprint()
        with mock.patch.object(socket.socket, "connect", no_network), \
             mock.patch.object(socket.socket, "connect_ex", no_network_ex):
            at = step()
        self.assertFalse(at.exception)
        self.assertEqual(self.fingerprint(), before)
        return at

    def test_no_model_before_click_then_haiku_once(self):
        def load():
            at = signed_in_it_page()
            at.query_params["ticket"] = self.ticket
            return at.run()

        at = self.run_offline(load)
        self.assertEqual(FakeChatOpenAI.instances, [], "a model was built before the click")
        self.run_offline(lambda: at.run())  # a plain rerun builds none either
        self.assertEqual(FakeChatOpenAI.instances, [])

        self.run_offline(lambda: at.button(key="get_ai_hint").click().run())
        self.assertEqual(len(FakeChatOpenAI.instances), 1)
        llm = FakeChatOpenAI.instances[0]
        self.assertEqual(llm.kwargs["model"], HAIKU)
        self.assertEqual(len(llm.calls), 1)
        system, human = llm.calls[0]
        self.assertEqual(system.content, ai_hint.SYSTEM_PROMPT)
        self.assertIn("Uncertainty: if the sources contradict each other", system.content)
        self.assertEqual(json.loads(human.content), {"ticket_text": {"Ticket title": TITLE,
                                                                     "Ticket description": DESCRIPTION},
                                                     "ocr_lines": {}})
        self.assertTrue(at.get_by_key("ai_hint"))


GOLD = json.loads((ROOT / "data" / "evaluation" / "it_hint_gold_v1.json").read_text(encoding="utf-8"))
GOLD_CASES = {case["id"]: case for case in GOLD["cases"]}
DISK = GOLD_CASES["de-noisy-ocr-disk"]  # "Spe1cher fast voII", "Laufwerk C: 0,4 GB frel von 237 GB", ...
GARBLED = GOLD_CASES["en-noisy-ocr-garbled"]


def gold_input(case):
    ocr = {int(position): lines for position, lines in case["ocr_lines"].items()}
    return ai_hint.collect_input(case["ticket"], case["feedback"], ocr)


def reply(evidence, sufficient=True, cause="Drive C: is almost full.", next_check="Free up space on drive C:."):
    return json.dumps({"evidence": evidence, "sufficient": sufficient, "possible_cause": cause,
                       "next_check": next_check})


class OcrLineIdTest(unittest.TestCase):
    """parse_reply with prompt v3: OCR cited by stable line ID, ticket text by exact quote."""

    def test_stable_ids_skip_blank_lines(self):
        hint_input = ai_hint.collect_input({"title": "T", "description": "D"}, None,
                                           {2: ["  A ", "", "B"], 1: ["X"], 3: []})
        self.assertEqual([(line.line_id, line.text) for line in hint_input.ocr],
                         [("S1-L1", "X"), ("S2-L1", "A"), ("S2-L2", "B")])
        self.assertEqual(json.loads(ai_hint.build_messages(hint_input)[1].content)["ocr_lines"],
                         {"S1-L1": "X", "S2-L1": "A", "S2-L2": "B"})
        self.assertEqual(hint_input, ai_hint.collect_input({"title": "T", "description": "D"}, None,
                                                           {1: ["X"], 2: ["  A ", "", "B"]}))  # same IDs again

    def test_noisy_disk_case_cites_ids_and_shows_original_lines(self):
        hint = ai_hint.parse_reply(reply([{"ocr_line": "S1-L2"}, {"ocr_line": " s1-l3 "}, {"ocr_line": "S1-L4"},
                                          {"ocr_line": "S1-L3"}]), gold_input(DISK))
        self.assertTrue(hint.sufficient)
        self.assertEqual(hint.possible_cause, "Drive C: is almost full.")
        self.assertEqual([(e.ocr_line, e.quote) for e in hint.evidence],
                         [("S1-L2", "Spe1cher fast voII"), ("S1-L3", "Laufwerk C: 0,4 GB frel von 237 GB"),
                          ("S1-L4", "Datei konnte nlcht gespe1chert werden")])  # verbatim, duplicate removed
        self.assertEqual(hint.evidence[0].source, "Screenshot 1, OCR line 2 (S1-L2)")
        self.assertEqual((hint.rejected_ids, hint.dropped_quotes), (0, 0))

    def test_copied_or_corrected_ocr_text_is_not_evidence(self):
        # The failure seen in the eval: corrected OCR text as quotes. OCR must be cited by ID now.
        hint = ai_hint.parse_reply(reply([{"source": "Screenshot 1", "quote": "Speicher fast voll"},
                                          {"source": "Screenshot 1", "quote": "Spe1cher fast voII"}]),
                                   gold_input(DISK))
        self.assertEqual((hint.evidence, hint.dropped_quotes, hint.sufficient, hint.possible_cause),
                         ((), 2, False, None))

    def test_unknown_ids_are_rejected(self):
        hint = ai_hint.parse_reply(reply([{"ocr_line": "S1-L9"}, {"ocr_line": "S2-L1"}, {"ocr_line": "L3"},
                                          {"ocr_line": 3}, {"ocr_line": "S1-L3"}]), gold_input(DISK))
        self.assertEqual(hint.rejected_ids, 4)
        self.assertEqual([e.ocr_line for e in hint.evidence], ["S1-L3"])  # the one real line still counts
        self.assertTrue(hint.sufficient)
        only_unknown = ai_hint.parse_reply(reply([{"ocr_line": "S1-L9"}]), gold_input(DISK))
        self.assertEqual((only_unknown.evidence, only_unknown.rejected_ids, only_unknown.sufficient,
                          only_unknown.possible_cause), ((), 1, False, None))

    def test_ticket_text_keeps_exact_quotes(self):
        hint = ai_hint.parse_reply(reply([{"source": "Ticket description", "quote": "beim  speichern in excel"},
                                          {"source": "Ticket description", "quote": "Beim Speichern in Word"}]),
                                   gold_input(DISK))
        self.assertEqual([(e.source, e.quote, e.ocr_line) for e in hint.evidence],
                         [("Ticket description", "beim  speichern in excel", None)])
        self.assertEqual(hint.dropped_quotes, 1)

    def test_title_alone_cannot_support_a_cause(self):
        hint = ai_hint.parse_reply(reply([{"source": "Ticket title", "quote": "Speichern geht nicht"}]),
                                   gold_input(DISK))
        self.assertEqual((hint.sufficient, hint.possible_cause, hint.title_only), (False, None, True))
        self.assertEqual(len(hint.evidence), 1)  # still shown as evidence
        with_more = ai_hint.parse_reply(reply([{"source": "Ticket title", "quote": "Speichern geht nicht"},
                                               {"ocr_line": "S1-L3"}]), gold_input(DISK))
        self.assertEqual((with_more.sufficient, with_more.title_only), (True, False))

    def test_unreadable_ocr_and_unreadable_replies(self):
        hint = ai_hint.parse_reply(reply([{"ocr_line": "S1-L2"}], sufficient=False, cause=None,
                                         next_check="Ask for a clearer screenshot of the error."),
                                   gold_input(GARBLED))
        self.assertEqual([e.quote for e in hint.evidence], ["Err0r 0x8??7F"])
        self.assertEqual((hint.sufficient, hint.possible_cause), (False, None))
        for text in ("", "Sure! The cause is", "[1, 2]"):
            with self.assertRaises(ai_hint.HintError):
                ai_hint.parse_reply(text, gold_input(GARBLED))

    def test_malformed_items_and_no_text(self):
        hint = ai_hint.parse_reply(json.dumps({"evidence": ["text", {"quote": ""}, {"quote": 5}],
                                               "sufficient": "yes"}), gold_input(DISK))
        self.assertEqual((hint.evidence, hint.dropped_quotes, hint.sufficient, hint.next_check), ((), 3, False, None))
        with self.assertRaises(ai_hint.HintError):
            ai_hint.suggest(ai_hint.HintInput((), ()), RecordingModel("{}"))


class OcrEvidencePageTest(ItPageBase):
    """The page with mocked OCR and a mocked model: what IT sees for OCR evidence."""

    def open_and_click(self, case, model_reply):
        with TicketStore(self.db) as store:
            ticket_id = store.create_ticket(case["ticket"]["title"], case["ticket"]["description"], "P3", CREATED,
                                            images=[("screenshot.jpg", blank_image())])
        lines = [local_ocr.OcrLine(text, 0.9) for text in case["ocr_lines"]["1"]]
        model = RecordingModel(model_reply)
        before = self.fingerprint()
        with mock.patch.object(socket.socket, "connect", no_network), \
             mock.patch.object(socket.socket, "connect_ex", no_network_ex), \
             mock.patch.object(langchain_openai.ChatOpenAI, "__init__", no_model), \
             mock.patch.object(ai_hint, "make_llm", mock.Mock(return_value=model)), \
             mock.patch.object(local_ocr, "read_text", mock.Mock(return_value=lines)):
            at = signed_in_it_page()
            at.query_params["ticket"] = ticket_id
            at.run()
            self.assertEqual(model.calls, [])  # nothing before the click
            at.button(key="get_ai_hint").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(self.fingerprint(), before)
        self.assertEqual(len(model.calls), 1)
        return at, json.loads(model.calls[0][1].content), at.get_by_key("ai_hint")

    def test_noisy_disk_case(self):
        at, sent, box = self.open_and_click(DISK, reply([{"ocr_line": "S1-L2"}, {"ocr_line": "S1-L3"}]))
        self.assertEqual(sent["ocr_lines"], {"S1-L1": "Mlcrosoft Exce1", "S1-L2": "Spe1cher fast voII",
                                             "S1-L3": "Laufwerk C: 0,4 GB frel von 237 GB",
                                             "S1-L4": "Datei konnte nlcht gespe1chert werden", "S1-L5": "OK"})
        self.assertEqual([c.value for c in box.code], ["Spe1cher fast voII", "Laufwerk C: 0,4 GB frel von 237 GB"])
        captions = [c.value for c in box.caption]
        self.assertIn("Screenshot 1, OCR line 2 \\(S1\\-L2\\)", captions)
        self.assertIn("**Possible cause**", [m.value for m in box.markdown])
        self.assertFalse(box.warning)
        self.assertIn("Screenshot 1\\: 5 OCR line\\(s\\)", captions[-1])

    def test_unknown_ocr_id(self):
        at, _, box = self.open_and_click(DISK, reply([{"ocr_line": "S1-L9"}, {"ocr_line": "S3-L1"}]))
        self.assertIn("Not enough evidence", box.warning[0].value)
        self.assertEqual(len(box.code), 0)
        self.assertNotIn("**Possible cause**", [m.value for m in box.markdown])
        self.assertIn("2 cited OCR line ID(s) do not exist and are not shown.", [c.value for c in box.caption])

    def test_unreadable_ocr_text(self):
        at, sent, box = self.open_and_click(GARBLED, reply(
            [{"ocr_line": "S1-L2"}], sufficient=False, cause=None,
            next_check="The screenshot text is unreadable: ask the employee for the exact error message."))
        self.assertEqual(sent["ocr_lines"]["S1-L2"], "Err0r 0x8??7F")
        self.assertIn("Not enough evidence: the ticket text and screenshot text", box.warning[0].value)
        self.assertEqual([c.value for c in box.code], ["Err0r 0x8??7F"])  # shown exactly as OCR read it
        self.assertNotIn("**Possible cause**", [m.value for m in box.markdown])
        self.assertTrue(any("exact error message" in m.value for m in box.markdown))

    def test_title_only_evidence(self):
        at, _, box = self.open_and_click(DISK, reply([{"source": "Ticket title", "quote": "Speichern geht nicht"}]))
        self.assertEqual(box.warning[0].value, "Not enough evidence: the ticket title alone cannot support a cause.")
        self.assertNotIn("**Possible cause**", [m.value for m in box.markdown])


if __name__ == "__main__":
    unittest.main()
