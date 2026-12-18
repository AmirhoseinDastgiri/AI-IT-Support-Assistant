"""Local photo-to-guide lookup: screenshot -> exact error code -> approved guide section.

Recommends a guide only when every check passes; otherwise it recommends nothing:

1. The code is an exact match of ticket_draft.ERROR_CODE (e.g. RB-VPN-17, case-sensitive).
2. data/metadata/approved_error_guides.json lists that code with status "approved".
3. The document registry has the document, at the approved version, with that section.
4. The corpus file itself, read with the indexer's own loader (ingest.LOADERS), states
   "<document> | v<version>" and has a section heading "<section> — ..." that contains
   the code. The guide text returned is that section's text from the file.

Everything runs locally: OCR via local_ocr (RapidOCR), no model, no API, no network.
Nothing here touches ticket storage, Priority or SLA. The New ticket dialog in app.py
calls guide_for_codes with the codes from the OCR text it already shows.

CLI: venv\\Scripts\\python.exe -m tickets.guide_lookup <image-or-code> [...]
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

from tickets.ticket_draft import ERROR_CODE, error_codes

ROOT = Path(__file__).resolve().parents[1]
APPROVED_GUIDES = ROOT / "data" / "metadata" / "approved_error_guides.json"
REGISTRY = ROOT / "data" / "metadata" / "document_registry.json"
DATA_DIR = ROOT / "data"


@dataclass(frozen=True)
class Guide:
    code: str
    document_id: str
    title: str
    section_id: str
    heading: str
    version: str
    path: str
    text: str


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _approved_entry(code, approved_path):
    matches = [e for e in _load_json(approved_path) if e.get("code") == code]
    if len(matches) != 1 or matches[0].get("status") != "approved":
        return None  # unknown, not approved, or ambiguous
    return matches[0]


def _verified_in_corpus(entry, registry_path, data_dir):
    """Guide for an approved entry if registry and corpus file both confirm it, else None."""
    from main import ingest  # lazy: pulls in the format libraries

    doc_id, section_id, version, code = (entry["document_id"], entry["section_id"],
                                         entry["version"], entry["code"])
    docs = [d for d in _load_json(registry_path) if d.get("id") == doc_id]
    if len(docs) != 1:
        return None
    doc = docs[0]
    if doc.get("version") != version or section_id not in doc.get("section_ids", []):
        return None

    path = Path(data_dir) / doc["path"]
    loader = ingest.LOADERS.get(doc.get("format"))
    if loader is None or not path.is_file():
        return None
    chunks, _ = loader(path)

    if not any(f"{doc_id} | v{version}" in c["text"] for c in chunks):
        return None  # the file does not state the approved version
    sections = [c for c in chunks
                if c["metadata"]["heading"].split()[0] == section_id
                and code in ERROR_CODE.findall(c["metadata"]["heading"])]
    if len(sections) != 1:
        return None
    section = sections[0]
    return Guide(code, doc_id, doc["title"], section_id, section["metadata"]["heading"],
                 version, section["metadata"]["path"], section["text"])


def recommend_guide(code, approved_path=APPROVED_GUIDES, registry_path=REGISTRY, data_dir=DATA_DIR):
    """Verified Guide for exactly this error code, or None."""
    if not isinstance(code, str) or not ERROR_CODE.fullmatch(code):
        return None
    entry = _approved_entry(code, approved_path)
    if entry is None:
        return None
    return _verified_in_corpus(entry, registry_path, data_dir)


def guide_for_codes(codes, **paths):
    """Verified Guide only if the codes name exactly one distinct code; None if there
    are none, if several codes conflict, or if the one code has no approved guide."""
    codes = list(dict.fromkeys(codes))
    if len(codes) != 1:
        return None
    return recommend_guide(codes[0], **paths)


def guides_for_lines(lines, **paths):
    """[(code, Guide or None), ...] for each exact code in the OCR lines, in order."""
    return [(code, recommend_guide(code, **paths)) for code in error_codes(lines)]


def guides_for_image(image_bytes, **paths):
    """Local OCR on one image, then guides_for_lines."""
    from tickets import local_ocr

    return guides_for_lines([line.text for line in local_ocr.read_text(image_bytes)], **paths)


def _describe(code, guide):
    if guide is None:
        return f"{code}: no approved guide - nothing recommended."
    return (f"{code}: {guide.document_id} v{guide.version} \"{guide.title}\", "
            f"section {guide.heading} ({guide.path})\n  {guide.text}")


def main(args):
    if not args:
        print(__doc__.strip().splitlines()[-1])
        return 2
    for arg in args:
        path = Path(arg)
        results = guides_for_image(path.read_bytes()) if path.is_file() else [(arg, recommend_guide(arg))]
        print(f"[{arg}]")
        print("\n".join(_describe(c, g) for c, g in results) or "No exact error code found - nothing recommended.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
