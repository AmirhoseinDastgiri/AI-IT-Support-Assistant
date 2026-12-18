"""Tests for guide_lookup: synthetic screenshot -> local OCR -> approved guide section.

Uses the synthetic RB-VPN-17 screenshot from test_app_ticket_ocr and a variant with
an unknown code (RB-VPN-99). OCR runs locally; any non-loopback connection fails the
test. Negative cases use temporary copies of the metadata files.

Run from the repository root: venv\\Scripts\\python.exe -m unittest tests.test_guide_lookup -v
"""

import io
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from tickets import guide_lookup
from tickets import local_ocr
from tickets.guide_lookup import APPROVED_GUIDES, REGISTRY, guides_for_image, recommend_guide
from tests.test_app_ticket_ocr import font, no_network, no_network_ex, synthetic_vpn_screenshot

SECTION_TEXT = "Bei RB-VPN-17 muss zuerst die automatische Uhrzeitsynchronisierung geprüft werden."


def synthetic_unknown_code_screenshot():
    """Same made-up VPN window, but with a code that has no approved guide."""
    return synthetic_code_screenshot("RB-VPN-99")


def synthetic_code_screenshot(code):
    """The made-up VPN error window showing the given code."""
    img = Image.new("RGB", (900, 520), (32, 60, 96))
    draw = ImageDraw.Draw(img)
    draw.rectangle((150, 90, 750, 400), fill=(245, 245, 245), outline=(120, 120, 120))
    draw.rectangle((150, 90, 750, 126), fill=(0, 95, 184))
    draw.text((164, 97), "Rheinbridge VPN Client (Test)", font=font(18, bold=True), fill="white")
    draw.text((260, 160), "Verbindung fehlgeschlagen", font=font(24, bold=True), fill=(30, 30, 30))
    draw.text((260, 204), f"Fehlercode: {code}", font=font(22), fill=(30, 30, 30))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def offline(func, *args):
    with mock.patch.object(socket.socket, "connect", no_network), \
         mock.patch.object(socket.socket, "connect_ex", no_network_ex):
        return func(*args)


class PhotoToGuideTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        local_ocr.get_engine()  # load the local models before the network is blocked

    def test_rb_vpn_17_screenshot_gets_the_verified_guide(self):
        results = offline(guides_for_image, synthetic_vpn_screenshot())
        self.assertEqual([code for code, _ in results], ["RB-VPN-17"])
        guide = results[0][1]
        print("\n" + guide_lookup._describe(*results[0]))
        self.assertIsNotNone(guide)
        self.assertEqual((guide.document_id, guide.section_id, guide.version, guide.path),
                         ("NET-002", "NET-002.2", "1.0", "data/corpus/pdf/NET-002.pdf"))
        self.assertEqual(guide.title, "VPN-Einrichtung und Fehlerbehebung")
        self.assertEqual(guide.heading, "NET-002.2 — Fehler RB-VPN-17")
        self.assertEqual(guide.text, SECTION_TEXT)  # read from the PDF itself

    def test_unknown_code_screenshot_gets_nothing(self):
        results = offline(guides_for_image, synthetic_unknown_code_screenshot())
        print("\n" + guide_lookup._describe(*results[0]))
        self.assertEqual(results, [("RB-VPN-99", None)])


class ExactApprovedMatchTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.approved = json.loads(APPROVED_GUIDES.read_text(encoding="utf-8"))
        self.registry = json.loads(REGISTRY.read_text(encoding="utf-8"))

    def lookup(self, code="RB-VPN-17"):
        tmp = Path(self._tmp.name)
        (tmp / "approved.json").write_text(json.dumps(self.approved), encoding="utf-8")
        (tmp / "registry.json").write_text(json.dumps(self.registry), encoding="utf-8")
        return recommend_guide(code, approved_path=tmp / "approved.json", registry_path=tmp / "registry.json")

    def net_002(self):
        return next(d for d in self.registry if d["id"] == "NET-002")

    def test_baseline_copy_matches(self):
        self.assertIsNotNone(self.lookup())

    def test_only_exact_codes(self):
        for code in ("rb-vpn-17", "RB-VPN-170", "RB-VPN-1", " RB-VPN-17", "Fehlercode: RB-VPN-17", None):
            self.assertIsNone(self.lookup(code), code)

    def test_conflicting_codes_get_nothing(self):
        self.assertIsNotNone(guide_lookup.guide_for_codes(["RB-VPN-17", "RB-VPN-17"]))  # same code twice
        for codes in ([], ["RB-VPN-17", "RB-NET-32"], ["RB-VPN-17", "RB-VPN-99"]):
            self.assertIsNone(guide_lookup.guide_for_codes(codes), codes)

    def test_unknown_codes_get_nothing(self):
        # RB-NET-32 is in the corpus (NET-004.2) but not on the approved list.
        for code in ("RB-VPN-99", "RB-NET-32"):
            self.assertIsNone(self.lookup(code), code)

    def test_not_approved_gets_nothing(self):
        self.approved[0]["status"] = "draft"
        self.assertIsNone(self.lookup())

    def test_duplicate_entry_gets_nothing(self):
        self.approved.append(dict(self.approved[0]))
        self.assertIsNone(self.lookup())

    def test_version_mismatch_gets_nothing(self):
        self.approved[0]["version"] = "1.1"  # registry and PDF say 1.0
        self.assertIsNone(self.lookup())
        self.approved[0]["version"] = "1.0"
        self.net_002()["version"] = "1.1"
        self.assertIsNone(self.lookup())
        self.approved[0]["version"] = "1.1"  # list and registry agree, the PDF still says v1.0
        self.assertIsNone(self.lookup())

    def test_section_not_in_corpus_gets_nothing(self):
        self.approved[0]["section_id"] = "NET-002.3"  # exists, but its heading is not RB-VPN-17
        self.assertIsNone(self.lookup())
        self.approved[0]["section_id"] = "NET-002.9"
        self.assertIsNone(self.lookup())


if __name__ == "__main__":
    unittest.main()
