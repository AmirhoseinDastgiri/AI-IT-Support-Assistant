"""New ticket form: priority questions instead of choosing P1-P4.

Two cases, each through the real form (AppTest) with a temporary database:
- Complete form: an incident, several people affected, work seriously
  disrupted, no special situation -> the policy classifier sets P2.
- Unknown case: who is affected is answered Unknown -> the same ticket is saved
  as pending IT review, with no priority and no SLA deadline, and classify is
  not called.
- UnknownNeverClassifiedTest: classify is replaced by a function that fails the
  test; each applicable question answered Unknown in turn (and all at once)
  still saves a pending ticket with its ID and image. An unanswered question
  stays blocked even next to an Unknown. Unknown on a question the policy does
  not use for a general request still reaches classify (P4).

Both keep the required title and description and one attached image. Save
calls priority_tool.classify with the form facts only (checked with a spy);
ChatOpenAI and every non-loopback network connection fail the test, so no
model can be called.

Run from the repository root:
    venv\\Scripts\\python.exe -m unittest tests.test_app_ticket_priority_questions -v
"""

import json
import re
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import langchain_openai
from streamlit.testing.v1 import AppTest

from main import priority_tool
from tickets import ticket_priority_form
from tickets import ticket_tool
from tests.priority_form_presets import PRESETS, answer_priority
from tests.test_app_ticket_form import PNG
from tests.test_app_ticket_ocr import no_network, no_network_ex
from tickets.ticket_sla_tool import calculate_sla_deadline_for_ticket
from tickets.ticket_store import PRIORITY_PENDING, PRIORITY_SET, TicketStore

APP = str(Path(__file__).resolve().parents[1] / "app" / "employee_app.py")
TITLE = "Teamlaufwerk nicht erreichbar"
DESCRIPTION = "Synthetischer Test: Das Teamlaufwerk T: ist seit 10 Uhr nicht erreichbar."
NO_FLAGS = {"suspected_active_compromise": False, "critical_service_outage_no_workaround": False,
            "serious_multi_user_disruption": False, "critical_business_task_blocked": False}


def no_model(*args, **kwargs):
    raise AssertionError("a language model was called")


class FormTestBase(unittest.TestCase):
    """Shared fixture; no tests of its own."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = Path(self._tmp.name) / "tickets.db"
        for patcher in (mock.patch.object(ticket_tool, "TICKET_DB", self.db),
                        mock.patch.object(langchain_openai.ChatOpenAI, "__init__", no_model),
                        mock.patch.object(socket.socket, "connect", no_network),
                        mock.patch.object(socket.socket, "connect_ex", no_network_ex)):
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

    def fill_and_save(self, preset):
        self.at.button(key="open_new_ticket").click().run()
        self.at.text_input(key="ticket_title").set_value(TITLE)
        self.at.text_area(key="ticket_description").set_value(DESCRIPTION)
        self.at.file_uploader(key="ticket_images").upload("screen.png", PNG)
        answer_priority(self.at, preset)
        self.at.run()
        self.assertFalse(self.at.exception)
        self.classify.assert_not_called()  # nothing is classified or saved before Save
        self.assertFalse(self.db.exists())
        self.at.button(key="save_ticket").click().run()
        self.assertFalse(self.at.exception)
        self.assertFalse(self.at.error)
        ticket_id = re.search(r"TKT-\d{6}", self.at.success[0].value).group(0)
        with TicketStore(self.db) as store:
            ticket = store.get_ticket(ticket_id)
            images = store.get_ticket_images(ticket_id)
            queue = [t["ticket_id"] for t in store.list_pending_review()]
        self.assertEqual((ticket["title"], ticket["description"]), (TITLE, DESCRIPTION))
        self.assertEqual([(i["filename"], i["data"]) for i in images], [("screen.png", PNG)])
        sla = json.loads(calculate_sla_deadline_for_ticket.invoke({"ticket_id": ticket_id}))
        info = " ".join(m.value for m in self.at.info)
        call = self.classify.call_args.args[0] if self.classify.called else "not called"
        print(f"\n[{preset if isinstance(preset, str) else 'custom'}] classify: {call}"
              f"\n  shown: {self.at.success[0].value} | {info}"
              f"\n  stored: priority={ticket['priority']}, priority_status={ticket['priority_status']}, "
              f"images={len(images)}; SLA due_local={sla.get("due_local")}, deadline={sla.get("deadline")}")
        return ticket_id, ticket, queue, sla, info


class PriorityQuestionsTest(FormTestBase):
    def test_complete_form_sets_p2_from_the_policy(self):
        ticket_id, ticket, queue, sla, info = self.fill_and_save("P2")
        self.classify.assert_called_once_with(
            {"case_type": "incident", "impact": "multiple_users", "urgency": "high", **NO_FLAGS})
        self.assertEqual((ticket["priority"], ticket["priority_status"]), ("P2", PRIORITY_SET))
        self.assertNotIn(ticket_id, queue)
        self.assertEqual(sla["priority"], "P2")
        self.assertRegex(sla["due_local"], r"^\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}$")
        self.assertIn("Priority: **P2** (rule INCIDENT_MATRIX)", info)

    def test_unknown_impact_saves_pending_with_no_priority_or_sla(self):
        ticket_id, ticket, queue, sla, info = self.fill_and_save("pending")
        self.classify.assert_not_called()  # Unknown: straight to IT review
        self.assertEqual((ticket["priority"], ticket["priority_status"]), (None, PRIORITY_PENDING))
        self.assertEqual(queue, [ticket_id])
        self.assertEqual((sla["priority"], sla["deadline"]), (None, None))
        self.assertNotIn("due_local", sla)
        self.assertIn("pending IT review", info)
        self.assertIn("More information is needed about who is affected",
                      " ".join(c.value for c in self.at.caption))

    def test_unanswered_question_blocks_save(self):
        answers = dict(PRESETS["P2"])
        del answers["prio_impact"]  # neither an answer nor Unknown
        self.at.button(key="open_new_ticket").click().run()
        self.at.text_input(key="ticket_title").set_value(TITLE)
        self.at.text_area(key="ticket_description").set_value(DESCRIPTION)
        answer_priority(self.at, answers)
        self.at.run()
        self.at.button(key="save_ticket").click().run()
        self.assertFalse(self.at.exception)
        self.assertIn("Please answer every priority question (choose Unknown if you are not sure): Who is affected?",
                      self.at.error[0].value)
        self.classify.assert_not_called()
        self.assertFalse(self.db.exists())


class UnknownNeverClassifiedTest(FormTestBase):
    """classify itself fails the test if it is ever called."""

    def setUp(self):
        super().setUp()
        self.classify.side_effect = AssertionError("classify was called")

    def assert_pending_without_classify(self, answers, missing):
        ticket_id, ticket, queue, sla, info = self.fill_and_save(answers)
        self.assertEqual(self.classify.call_count, 0)
        self.assertEqual((ticket["priority"], ticket["priority_status"]), (None, PRIORITY_PENDING))
        self.assertEqual(queue, [ticket_id])  # the same ID is in the IT review queue
        self.assertEqual((sla["priority"], sla["deadline"]), (None, None))
        self.assertIn("pending IT review", info)
        self.assertEqual(self.at.session_state["new_ticket_result"]["missing_fields"], missing)

    def test_each_applicable_unknown_skips_classify(self):
        for q in ticket_priority_form.QUESTIONS:
            with self.subTest(question=q.key):
                self.tearDown()
                self.setUp()  # a fresh app and database for each question
                answers = {**PRESETS["P2"], q.key: ticket_priority_form.UNKNOWN}
                self.assert_pending_without_classify(answers, [q.field])

    def test_all_unknown_skips_classify(self):
        answers = {q.key: ticket_priority_form.UNKNOWN for q in ticket_priority_form.QUESTIONS}
        self.assert_pending_without_classify(answers, [q.field for q in ticket_priority_form.QUESTIONS])

    def test_unanswered_stays_blocked_next_to_unknown(self):
        answers = {**PRESETS["P2"], "prio_urgency": ticket_priority_form.UNKNOWN}
        del answers["prio_impact"]
        self.at.button(key="open_new_ticket").click().run()
        self.at.text_input(key="ticket_title").set_value(TITLE)
        self.at.text_area(key="ticket_description").set_value(DESCRIPTION)
        self.at.file_uploader(key="ticket_images").upload("screen.png", PNG)
        answer_priority(self.at, answers)
        self.at.run()
        self.at.button(key="save_ticket").click().run()
        self.assertFalse(self.at.exception)
        self.assertTrue(self.at.error[0].value.endswith(": Who is affected?"), self.at.error[0].value)
        self.assertFalse(self.at.success)
        self.assertFalse(self.db.exists())
        self.assertEqual(self.classify.call_count, 0)
        # Choosing Unknown unblocks it; still no classify.
        self.at.radio(key="prio_impact").set_value(ticket_priority_form.UNKNOWN)
        self.at.run()
        self.at.button(key="save_ticket").click().run()
        self.assertFalse(self.at.error)
        self.assertEqual(self.classify.call_count, 0)
        with TicketStore(self.db) as store:
            self.assertEqual(len(store.list_pending_review()), 1)


class NotApplicableUnknownTest(FormTestBase):
    def test_unknown_outside_the_general_request_rules_still_classifies(self):
        # The policy uses only the account-misuse question for a general request,
        # so Unknown on the outage question does not hold the ticket back.
        answers = {**PRESETS["P4"], "prio_outage": ticket_priority_form.UNKNOWN}
        ticket_id, ticket, queue, sla, info = self.fill_and_save(answers)
        self.assertEqual(self.classify.call_count, 1)
        self.assertEqual((ticket["priority"], ticket["priority_status"]), ("P4", PRIORITY_SET))
        self.assertIn("Priority: **P4** (rule P4_GENERAL_REQUEST)", info)


if __name__ == "__main__":
    unittest.main()
