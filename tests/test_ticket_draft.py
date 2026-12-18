"""Tests for ticket_draft.build_draft (pure, no OCR engine, no network).

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_ticket_draft -v
"""

import unittest

from tickets.ticket_draft import DESCRIPTION_MAX, TITLE_MAX, build_draft

VPN = ["Rheinbridge VPN Client (Test)", "Verbindung fehlgeschlagen", "Fehlercode: RB-VPN-17",
       "Bitte wende dich an den IT-Support."]


class BuildDraftTest(unittest.TestCase):
    def test_vpn_draft_is_exact(self):
        draft = build_draft([("vpn_error.png", VPN)])
        self.assertEqual(draft.codes, ("RB-VPN-17",))
        self.assertEqual(draft.title, "Fehlermeldung RB-VPN-17")
        self.assertEqual(draft.description, (
            "Fehlercode laut Screenshot: RB-VPN-17\n\n"
            "Text aus dem Screenshot (lokal gelesen, unverändert):\n\n"
            "[vpn_error.png]\n" + "\n".join(VPN)
        ))

    def test_only_exact_codes_are_taken(self):
        draft = build_draft([("a.png", ["RB-VPN-17 und RB-NET-32", "XRB-VPN-17", "RB-VPN-", "rb-vpn-17"]),
                             ("b.png", ["Nochmal RB-VPN-17"])])
        self.assertEqual(draft.codes, ("RB-VPN-17", "RB-NET-32"))
        self.assertEqual(draft.title, "Fehlermeldungen RB-VPN-17, RB-NET-32")
        self.assertTrue(draft.description.startswith("Fehlercodes laut Screenshot: RB-VPN-17, RB-NET-32"))

    def test_without_code_title_quotes_first_line(self):
        draft = build_draft([("a.png", ["  ", "Drucker offline"])])
        self.assertEqual((draft.title, draft.codes), ("Screenshot-Text: Drucker offline", ()))
        self.assertNotIn("Fehlercode", draft.description)

    def test_no_text_gives_no_draft(self):
        self.assertIsNone(build_draft([]))
        self.assertIsNone(build_draft([("blank.jpg", []), ("x.png", ["   "])]))

    def test_no_cause_or_priority_is_added(self):
        draft = build_draft([("vpn_error.png", VPN)])
        added = draft.description
        for line in VPN:
            added = added.replace(line, "")
        for word in ("Ursache", "weil", "Priorität", "P1", "P2", "P3", "P4", "cause", "priority"):
            self.assertNotIn(word, draft.title + added, word)

    def test_lengths_fit_the_form(self):
        draft = build_draft([("a.png", ["x" * 5000])])
        self.assertLessEqual(len(draft.title), TITLE_MAX)
        self.assertLessEqual(len(draft.description), DESCRIPTION_MAX)


if __name__ == "__main__":
    unittest.main()
