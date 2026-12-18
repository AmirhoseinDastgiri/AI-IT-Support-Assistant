"""Tests for the support office beside the employee chat (app/support_office.py).

The desks (and the people at them in the isometric scene) must follow real
workflow events only: local OCR on an uploaded screenshot (Read screenshot), the
approved-guide lookup on the codes read and a RAG search the assistant really
started for a chat question (Find guide), and a saved ticket (IT). Opening the
form, uploading, typing, switching language, a rerun or a non-RAG chat turn must
not start anything. Synthetic screenshots, a temporary SQLite file, fake
assistants that run real LangChain runnables, and no network access.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_support_office -v
"""

import base64
import re
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import streamlit as st
from langchain_core.runnables import RunnableLambda
from streamlit.testing.v1 import AppTest

from app import office_scene, support_office
from main import assistant
from main.search_chunks import REWRITE_TAG
from tickets import ticket_tool
from tests.test_app_ticket_ocr import no_network, no_network_ex
from tests.test_app_ticket_form import PNG
from tests.test_app_ticket_guide import GuideDialogTest
from tests.test_app_ticket_ocr import synthetic_vpn_screenshot
from tests.test_guide_lookup import synthetic_code_screenshot

T0 = 1_000_000.0


def states(page: str) -> dict:
    return dict(re.findall(r'<li[^>]*data-desk="(\w+)" data-state="(\w+)"', page))


def scenes(page: str) -> dict:
    """The two scene pictures in the office HTML, decoded: {"moving": svg, "still": svg}."""
    found = re.findall(r'<img class="rb-scene rb-scene--(\w+)" src="data:image/svg\+xml;base64,([^"]+)" alt="([^"]*)"',
                       page)
    return {kind: base64.b64decode(data).decode("utf-8") for kind, data, _ in found}


def station_classes(svg: str) -> dict:
    return dict((desk, cls) for cls, desk in re.findall(r'<g class="station (\w+)" data-desk="(\w+)"', svg))


class OfficeHtmlTest(unittest.TestCase):
    def test_all_desks_wait_without_events(self):
        page = support_office.office_html({}, "en", now=T0)
        self.assertEqual(states(page), {"screenshot": "idle", "guide": "idle", "it": "idle"})
        self.assertNotIn('class="rb-desk rb-desk--active"', page)
        self.assertEqual(page.count("Nothing to do yet."), 3)
        for label in ("Support office", "Read screenshot", "Find guide", "Waiting"):
            self.assertIn(label, page)

    def test_an_event_animates_for_a_while_then_stays_done(self):
        session = {}
        support_office.record(session, "guide", "office_guide_found", now=T0, section="NET-002.2", version="1.0",
                              code="RB-VPN-17")
        events = support_office.events(session)
        active = support_office.office_html(events, "en", now=T0 + 1)
        done = support_office.office_html(events, "en", now=T0 + support_office.ACTIVE_SECONDS + 0.1)
        self.assertEqual(states(active)["guide"], "active")
        self.assertEqual(states(done)["guide"], "done")
        self.assertEqual(states(done)["screenshot"], "idle")
        text = "Approved guide <span class=\"rb-code\">NET-002.2</span>, version 1.0, for " \
               "<span class=\"rb-code\">RB-VPN-17</span>."
        self.assertIn(text, active)  # the same text with or without motion
        self.assertIn(text, done)
        self.assertIn("Working", active)
        self.assertIn("Done", done)

    def test_german(self):
        session = {}
        support_office.record(session, "it", "office_ticket_pending", now=T0, ticket_id="TKT-000009")
        page = support_office.office_html(support_office.events(session), "de", now=T0)
        for label in ("Support-Büro", "Screenshot lesen", "Anleitung finden", "In Arbeit", "Wartet",
                      "die IT legt die Priorität fest"):
            self.assertIn(label, page)

    def test_values_are_escaped(self):
        session = {}
        support_office.record(session, "screenshot", "office_read_codes", now=T0, count=1, codes="<b>x</b>")
        page = support_office.office_html(support_office.events(session), "en", now=T0)
        self.assertNotIn("<b>x</b>", page)
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", page)

    def test_busy_event_works_until_replaced(self):
        session = {}
        support_office.record(session, "guide", "office_rag_searching", now=T0, busy=True)
        late = support_office.office_html(support_office.events(session), "en", now=T0 + 60)
        self.assertEqual(states(late)["guide"], "active")  # a RAG search may take long; it is still running
        self.assertIn("Searching the guides for your question", late)
        support_office.record(session, "guide", "office_rag_answered", now=T0 + 61, settled=True, count=2)
        page = support_office.office_html(support_office.events(session), "de", now=T0 + 61)  # done at once
        self.assertEqual(states(page)["guide"], "done")
        self.assertIn("Antwort fertig. Zitierte Quellen: 2.", page)

    def test_one_scene_with_a_person_per_desk(self):
        session = {}
        support_office.record(session, "guide", "office_rag_searching", now=T0, busy=True)
        support_office.record(session, "it", "office_ticket_pending", now=T0 - 60, ticket_id="TKT-000009")
        page = support_office.office_html(support_office.events(session), "de", now=T0)
        pictures = scenes(page)
        self.assertEqual(set(pictures), {"moving", "still"})
        for svg in pictures.values():
            self.assertEqual(station_classes(svg), {"screenshot": "idle", "guide": "act", "it": "done"})
            self.assertGreaterEqual(svg.count('class="pose idle"') + svg.count('class="pose work"'), 3)
            for label in ("Screenshot lesen", "Anleitung finden", "IT"):
                self.assertIn(f">{label}</text>", svg)
        self.assertIn('alt="Büroszene: Screenshot lesen: Wartet; Anleitung finden: In Arbeit; IT: Erledigt"', page)

    def test_only_working_people_move_and_reduced_motion_gets_a_still_picture(self):
        for rule, body in re.findall(r"([^{}]+)\{([^{}]*animation:[^{}]*)\}", office_scene.ANIMATION_CSS):
            self.assertTrue(all(part.strip().startswith(".act ") for part in rule.split(",")), rule)
        session = {}
        support_office.record(session, "guide", "office_rag_searching", now=T0, busy=True)
        pictures = scenes(support_office.office_html(support_office.events(session), "en", now=T0))
        moving, still = pictures["moving"], pictures["still"]
        self.assertIn("@keyframes", moving)
        self.assertNotIn("<style>", still)
        self.assertNotIn("animation", still)
        guide_still = still[still.index('data-desk="guide"'):]
        self.assertIn('class="pose work"', guide_still.split("</g></g>")[0] + "</g>")  # already at the keyboard
        idle = scenes(support_office.office_html({}, "en", now=T0))["moving"]
        self.assertNotIn('class="station act"', idle)  # nobody types without an event
        css = support_office.CSS
        self.assertIn("@media (prefers-reduced-motion: reduce){.rb-scene--moving{display:none;}"
                      ".rb-scene--still{display:block;}", css)
        self.assertIn(".rb-scene--still{display:none;}", css)

    def test_no_inline_svg(self):  # st.html removes inline SVG; the scene is an <img> with a data URI
        self.assertNotIn("<svg", support_office.office_html({}, "en", now=T0))


class OfficeSlotOwnershipTest(unittest.TestCase):
    """Regression: the main script wrote the live office into an element the office fragment had
    created. Streamlit then never treated the chat turn's run as finished, and the chat input
    (submit_mode="disable") stayed locked after the first RAG answer. The slot must belong to the
    main script; the fragment only fills it, last in the run."""

    def test_fragment_never_hands_its_element_to_the_main_script(self):
        import ast
        source = Path(__file__).resolve().parents[1].joinpath("app", "employee_app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        fragment = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "show_support_office")
        names = {node.id for node in ast.walk(ast.Module(body=fragment.body, type_ignores=[])) if isinstance(node, ast.Name)}
        self.assertNotIn("OFFICE", names)
        last = tree.body[-1]
        self.assertIsInstance(last, ast.With)  # with OFFICE["slot"]: show_support_office()
        self.assertEqual(ast.unparse(last.items[0].context_expr), "OFFICE['slot']")
        self.assertEqual(ast.unparse(last.body[0]), "show_support_office()")


class RagHandlerTest(unittest.TestCase):
    """The callback reports the start of a RAG search: the run tagged REWRITE_TAG."""

    def rewriter(self):
        return RunnableLambda(lambda text: text.upper()).with_config(tags=[REWRITE_TAG],
                                                                     callbacks=[support_office.RAG_HANDLER])

    def test_fires_once_for_the_tagged_rewrite(self):
        calls = []
        with support_office.watch_rag(lambda: calls.append("start")) as watch:
            self.assertFalse(watch.started)
            self.rewriter().invoke("vpn")
            self.rewriter().invoke("vpn again")
        self.assertTrue(watch.started)
        self.assertEqual(calls, ["start"])

    def test_untagged_runs_and_runs_outside_a_watch_do_nothing(self):
        calls = []
        untagged = RunnableLambda(lambda text: text).with_config(callbacks=[support_office.RAG_HANDLER])
        with support_office.watch_rag(lambda: calls.append("start")) as watch:
            untagged.invoke("ticket status")
        self.rewriter().invoke("no watch")
        self.assertFalse(watch.started)
        self.assertEqual(calls, [])


class FakeAssistant:
    """Stands in for assistant.Assistant. A RAG turn runs a real LangChain runnable tagged
    REWRITE_TAG with the app's callbacks, like Assistant.run_rag, and notes what the office
    showed at that moment; other turns run an untagged runnable."""

    seen_during_search = []

    def __init__(self, collection=None, callbacks=None):
        self.callbacks = callbacks

    def handle_message(self, message):
        if message.startswith("route fails"):
            raise RuntimeError("router down")
        if not message.startswith("guide"):
            RunnableLambda(lambda text: text).with_config(callbacks=self.callbacks).invoke(message)
            return {"path": "ticket_status", "answer": "TKT-000001 is open.", "tool_calls": []}
        rewriter = RunnableLambda(lambda text: text).with_config(tags=[REWRITE_TAG], callbacks=self.callbacks)
        search_query = rewriter.invoke(message)
        guide = dict(st.session_state.get("support_office", {})).get("guide")
        FakeAssistant.seen_during_search.append(dict(guide) if guide else None)
        if "fails" in message:
            raise RuntimeError("answer model down")
        return {"path": "rag", "answer": "Ask your manager.", "search_query": search_query,
                "sources": ["HR-001.3 (v1.0)", "NET-002.2 (v1.0)"], "retrieved": []}


class OfficeChatTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        FakeAssistant.seen_during_search = []
        for patcher in (mock.patch.object(ticket_tool, "TICKET_DB", Path(self._tmp.name) / "tickets.db"),
                        mock.patch.object(assistant, "Assistant", FakeAssistant),
                        mock.patch.object(socket.socket, "connect", no_network),
                        mock.patch.object(socket.socket, "connect_ex", no_network_ex)):
            patcher.start()
            self.addCleanup(patcher.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        from tests.test_app_ticket_guide import APP
        self.at = AppTest.from_file(APP, default_timeout=60).run()

    def ask(self, question):
        self.at.chat_input[0].set_value(question).run()
        self.assertFalse(self.at.exception)
        return dict(self.at.session_state["support_office"]) if "support_office" in self.at.session_state else {}

    def office_html(self):
        return " ".join(element.proto.body for element in self.at.get_by_key("support_office").get("html"))

    def test_rag_search_makes_the_guide_specialist_work_until_the_answer(self):
        office = self.ask("guide: who requests my new access?")
        self.assertEqual(len(FakeAssistant.seen_during_search), 1)
        during = FakeAssistant.seen_during_search[0]
        self.assertEqual((during["status"], during.get("busy")), ("office_rag_searching", True))
        self.assertEqual(set(office), {"guide"})
        self.assertEqual((office["guide"]["status"], office["guide"]["values"]), ("office_rag_answered", {"count": 2}))
        self.assertNotIn("busy", office["guide"])
        self.assertTrue(office["guide"]["settled"])
        page = self.office_html()  # redrawn in the same run, after the answer
        self.assertIn("Answer ready. Sources cited: 2.", page)
        self.assertEqual(states(page)["guide"], "done")  # the specialist stops typing with the answer
        self.assertEqual(states(page)["screenshot"], "idle")
        self.assertNotIn("who requests my new access", page)  # the question is not shown in the office

    def test_other_routes_and_routing_errors_leave_the_office_alone(self):
        self.assertEqual(self.ask("status of TKT-000001"), {})
        self.assertEqual(self.ask("route fails here"), {})
        self.assertEqual(FakeAssistant.seen_during_search, [])
        self.assertEqual(states(self.office_html()), {"screenshot": "idle", "guide": "idle", "it": "idle"})

    def test_a_search_that_fails_says_so(self):
        office = self.ask("guide search fails")
        self.assertEqual(FakeAssistant.seen_during_search[0]["status"], "office_rag_searching")
        self.assertEqual(office["guide"]["status"], "office_rag_failed")
        self.assertIn("The guide search did not finish.", self.office_html())

    def test_german(self):
        self.at.segmented_control(key="lang").set_value("de").run()
        self.ask("guide: Wer stellt den Antrag?")
        page = self.office_html()
        self.assertIn("Antwort fertig. Zitierte Quellen: 2.", page)
        self.assertIn("Jemand legt los", page)


class OfficeInTheAppTest(GuideDialogTest):
    def office(self):
        return dict(self.at.session_state["support_office"]) if "support_office" in self.at.session_state else {}

    def office_html(self):
        """The office as drawn on the next full run (the next normal app action)."""
        self.at.run()
        self.assertFalse(self.at.exception)
        return self.office_now()

    def office_now(self):
        """The office as drawn by the last run, with no further run."""
        return " ".join(element.proto.body for element in self.at.get_by_key("support_office").get("html"))

    def test_the_office_has_no_server_timer(self):
        import ast
        source = Path(__file__).resolve().parents[1].joinpath("app", "employee_app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        value = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                     and any(getattr(target, "id", "") == "OFFICE_REFRESH_SECONDS" for target in node.targets))
        self.assertIsNone(ast.literal_eval(value))

    def test_a_drawer_event_reaches_the_office_in_the_same_action_and_the_drawer_stays_open(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))  # click Read text, no extra run
        page = self.office_now()
        self.assertEqual(states(page)["screenshot"], "active")
        self.assertEqual(states(page)["guide"], "active")
        self.assertIn("RB-VPN-17", page)
        self.assertEqual(self.at.file_uploader(key="ticket_images").value[0].name, "vpn_error.png")  # input kept
        self.assertEqual(self.ocr.call_count, 1)  # the rerun doesn't read again

    def test_a_saved_ticket_reaches_it_in_the_same_action(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        ticket = self.save()
        page = self.office_now()
        self.assertEqual(states(page)["it"], "active")
        self.assertIn(ticket["ticket_id"], page)
        self.assertIn(ticket["ticket_id"], " ".join(s.value for s in self.at.success))  # the drawer shows the ID
        self.assertFalse(any(b.key == "save_ticket" for b in self.at.button))  # and can't save it twice

    def test_nothing_happens_without_a_real_event(self):
        from streamlit.testing.v1 import AppTest
        from tests.test_app_ticket_guide import APP
        self.at = AppTest.from_file(APP, default_timeout=120).run()
        self.assertEqual(states(self.office_html()), {"screenshot": "idle", "guide": "idle", "it": "idle"})
        self.at.button(key="open_new_ticket").click().run()
        self.at.file_uploader(key="ticket_images").upload("vpn_error.png", synthetic_vpn_screenshot())
        self.at.run()
        self.at.text_input(key="ticket_title").set_value("VPN").run()
        self.at.segmented_control(key="lang_in_dialog").set_value("de").run()
        self.assertFalse(self.at.exception)
        self.assertEqual(self.office(), {})  # opening, uploading, typing and a language switch: no event
        self.assertEqual(self.ocr.call_count, 0)

    def test_ocr_and_guide_lookup_reach_their_desks(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        office = self.office()
        self.assertEqual(set(office), {"screenshot", "guide"})
        self.assertEqual((office["screenshot"]["status"], office["screenshot"]["values"]),
                         ("office_read_codes", {"count": 1, "codes": "RB-VPN-17"}))
        self.assertEqual((office["guide"]["status"], office["guide"]["values"]),
                         ("office_guide_found", {"section": "NET-002.2", "version": "1.0", "code": "RB-VPN-17"}))
        stamps = {desk: event["at"] for desk, event in office.items()}
        self.at.text_input(key="ticket_title").set_value("VPN geht nicht").run()  # a rerun is no event
        self.assertEqual({desk: event["at"] for desk, event in self.office().items()}, stamps)

        page = self.office_html()
        self.assertNotEqual(states(page)["screenshot"], "idle")  # active for a few seconds, then done
        self.assertNotEqual(states(page)["guide"], "idle")
        self.assertEqual(states(page)["it"], "idle")
        self.assertIn("Error code: <span class=\"rb-code\">RB-VPN-17</span>.", page)

    def test_unknown_code_checks_but_finds_no_guide(self):
        self.open_with(("vpn_99.png", synthetic_code_screenshot("RB-VPN-99")))
        office = self.office()
        self.assertEqual(office["screenshot"]["values"], {"count": 1, "codes": "RB-VPN-99"})
        self.assertEqual((office["guide"]["status"], office["guide"]["values"]),
                         ("office_guide_none", {"codes": "RB-VPN-99"}))
        self.assertIn("No approved guide for", self.office_html())

    def test_no_code_leaves_the_guide_desk_waiting(self):
        self.open_with(("blank.png", PNG))
        office = self.office()
        self.assertEqual(office["screenshot"]["status"], "office_read_no_code")
        self.assertNotIn("guide", office)

    def test_saved_ticket_reaches_it(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        ticket = self.save()
        it = self.office()["it"]
        self.assertEqual((it["status"], it["values"]),
                         ("office_ticket_priority", {"ticket_id": ticket["ticket_id"], "priority": "P2"}))
        self.assertIn(ticket["ticket_id"], self.office_html())

    def test_new_ticket_resets_screenshot_and_guide_but_keeps_it(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        ticket = self.save()
        self.at.button(key="open_new_ticket").click().run()
        self.assertEqual(set(self.office()), {"it"})
        self.assertIn(ticket["ticket_id"], self.office_html())

    def test_office_in_german(self):
        self.open_with(("vpn_error.png", synthetic_vpn_screenshot()))
        self.at.segmented_control(key="lang_in_dialog").set_value("de").run()
        self.assertEqual(self.at.session_state["lang"], "de")
        page = self.office_html()
        for label in ("Support-Büro", "Screenshot lesen", "Fehlercode:", "Freigegebene Anleitung"):
            self.assertIn(label, page)


if __name__ == "__main__":
    unittest.main()
