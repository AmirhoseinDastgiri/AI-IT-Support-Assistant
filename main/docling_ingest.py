"""Docling-based ingestion of data/corpus into RAG chunks, with a per-file report.

Docling converts every supported file into a DoclingDocument. Chunks are then
built from that document:
- one chunk per section (text under a title or section heading), with the
  heading as metadata; for PDF also per page, with the page number;
- tables in PDF, DOCX and HTML are written row by row inside their section
  with the header repeated in each row ("Header: value; Header: value");
- XLSX: one chunk per table row ("Header: value" lines) with the sheet name;
  sheets with one or two columns are key/value lists and become one chunk;
- EML: only the subject and one body (text/plain preferred, else text/html)
  are passed to Docling's email converter, so headers such as From/To/Date
  and attachments are never indexed. The attachment count is reported.

Docling writes the em dash in PDF and HTML headings as a hyphen; chunk
headings are restored to the exact source text (reported per file).
If Docling's layout model merges PDF section headings (such as
"NET-001.1 — Segmentation") into body text, the text is split again at
the heading lines found in the PDF text layer; each repair is reported.

PDF pages without a text layer are OCR'd (Docling OCR, engine chosen
automatically; RapidOCR on this machine). Picture descriptions are off;
figures are listed in the report as needing descriptions.

Status per file: indexed, partial (indexed with gaps, reason given), failed,
skipped (unsupported format) or legacy (.doc). Files are only read.
Only data/corpus is read; data/evaluation and data/metadata are never indexed.

Run: venv/Scripts/python.exe -m main.docling_ingest   (validation + report, no API key)
"""

import email
import logging
import os
import re
import sys
import time
from collections import Counter
from email import policy
from email.message import EmailMessage
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import pypdfium2
from docling.datamodel.backend_options import EmailBackendOptions
from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import OcrAutoOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, EmailFormatOption, PdfFormatOption
from docling_core.types.doc import (
    ContentLayer,
    GroupItem,
    GroupLabel,
    PictureItem,
    SectionHeaderItem,
    TableItem,
    TextItem,
    TitleItem,
)

from bs4 import BeautifulSoup

from main.ingest import CORPUS_DIR, FORMAT_ORDER, LEGACY_DOC, add_chunk, base_meta, discover, relative, table_lines

FORMATS = {
    ".pdf": ("pdf", InputFormat.PDF),
    ".docx": ("docx", InputFormat.DOCX),
    ".md": ("markdown", InputFormat.MD),
    ".html": ("html", InputFormat.HTML),
    ".htm": ("html", InputFormat.HTML),
    ".xlsx": ("xlsx", InputFormat.XLSX),
    ".eml": ("eml", InputFormat.EMAIL),
}
SECTION_LINE = re.compile(r"^[A-Z][A-Z0-9]*-\d+(?:\.\d+)+\s+[—–-]\s+\S.*$")
STATUSES = ["indexed", "partial", "failed", "skipped", "legacy"]
VERSION_PACKAGES = ["docling", "docling-core", "docling-parse", "docling-ibm-models", "rapidocr", "onnxruntime", "torch"]

log = logging.getLogger(__name__)


def installed_versions():
    return {name: version(name) for name in VERSION_PACKAGES}


def build_converter():
    pdf_options = PdfPipelineOptions(
        do_ocr=True,  # OCR only where a page or region has no text layer
        ocr_options=OcrAutoOptions(),
        do_table_structure=True,
        do_picture_description=False,  # not enabled yet; figures are reported instead
    )
    return DocumentConverter(
        allowed_formats=[fmt for _, fmt in FORMATS.values()],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
            InputFormat.EMAIL: EmailFormatOption(
                backend_options=EmailBackendOptions(list_attachments=False, parse_calendar_invitations=False)
            ),
        },
    )


# ---------- inputs ----------

def minimal_email(path):
    """Subject plus exactly one body as a new message; returns (stream, subject, notes)."""
    message = email.message_from_bytes(path.read_bytes(), policy=policy.default)
    subject = " ".join(str(message["subject"] or "").split())
    notes = []
    attachments = list(message.iter_attachments()) if message.is_multipart() else []
    if attachments:
        notes.append(f"{len(attachments)} attachment(s) not indexed")
    part = message.get_body(preferencelist=("plain", "html"))
    minimal = EmailMessage()
    if subject:
        minimal["Subject"] = subject
    if part is None:
        notes.append("no text body found")
        minimal.set_content("")
    else:
        subtype = part.get_content_subtype()
        minimal.set_content(part.get_content(), subtype=subtype)
        notes.append(f"body: {part.get_content_type()}")
    return DocumentStream(name=path.name, stream=BytesIO(bytes(minimal))), subject, notes


def pages_without_text_layer(path):
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        return [index + 1 for index in range(len(pdf)) if not pdf[index].get_textpage().get_text_range().strip()]
    finally:
        pdf.close()


def pdf_section_lines(path):
    """Section heading lines from the PDF text layer, e.g. 'NET-001.1 — Segmentation'."""
    pdf = pypdfium2.PdfDocument(str(path))
    try:
        lines = []
        for index in range(len(pdf)):
            text = pdf[index].get_textpage().get_text_range()
            lines += [" ".join(line.split()) for line in text.splitlines() if SECTION_LINE.match(line.strip())]
        return lines
    finally:
        pdf.close()


def heading_pattern(heading):
    parts = [re.escape(part) for part in re.split(r"\s*[—–-]\s*|\s+", heading) if part]
    # the section ID itself contains hyphens; rebuild it loosely: any dash or whitespace between parts
    return re.compile(r"[\s—–-]*".join(parts))


def split_merged_headings(text, patterns):
    """Split text at embedded section headings; returns [(heading or None, segment), ...]."""
    found = []
    for heading, pattern in patterns:
        match = pattern.search(text)
        if match and match.start() > 0:  # a whole-item heading is not "merged"
            found.append((match.start(), match.end(), heading))
    if not found:
        return [(None, text)]
    found.sort()
    pieces, position, current = [], 0, None
    for start, end, heading in found:
        pieces.append((current, text[position:start]))
        position, current = end, heading
    pieces.append((current, text[position:]))
    return [(h, seg.strip()) for h, seg in pieces]


def dash_key(text):
    """Comparison key that ignores dash style and spacing."""
    return re.sub(r"\s+", " ", re.sub(r"[—–-]", "-", text)).strip()


def source_headings(path, fmt, section_lines):
    """Heading texts exactly as written in the source, keyed by dash_key.

    Docling writes the em dash in PDF and HTML headings as a hyphen
    ("NET-002.2 - Fehler" for "NET-002.2 — Fehler"); chunk headings keep the
    source text instead.
    """
    if fmt == "pdf":
        texts = list(section_lines)
    elif fmt == "html":
        soup = BeautifulSoup(path.read_bytes(), "html.parser")
        texts = [h.get_text(" ", strip=True) for h in soup.find_all(["h1", "h2", "h3", "h4", "h5", "h6"])]
    else:
        texts = []
    return {dash_key(text): text for text in texts}


# ---------- chunking ----------

def table_rows(table, doc):
    return [[cell.text for cell in row] for row in table.data.grid]


def item_page(item):
    return item.prov[0].page_no if getattr(item, "prov", None) else None


def document_chunks(doc, path, fmt, subject=None, section_lines=(), original_headings=None):
    """Return (chunks, figures, unhandled_item_types, pages_with_text, repaired_headings)."""
    chunks, figures, unhandled = [], [], Counter()
    patterns = [(heading, heading_pattern(heading)) for heading in section_lines]
    repaired = []
    original_headings = original_headings or {}
    restored = []
    pages_with_text = set()
    state = {"heading": None, "sheet": None, "page": None, "lines": []}

    def flush():
        text = "\n".join(state["lines"])
        if fmt == "eml" and text.strip() and subject:
            text = f"Subject: {subject}\n{text}"
        meta = base_meta(path, fmt, state["heading"], page=state["page"] if fmt == "pdf" else None, sheet=state["sheet"])
        add_chunk(chunks, text, meta)
        state["lines"] = []

    def add_lines(lines, page):
        if not lines:
            return
        if fmt == "pdf" and state["lines"] and page is not None and page != state["page"]:
            flush()  # a section that continues on the next page gets its own chunk
        if not state["lines"]:
            state["page"] = page
        state["lines"].extend(lines)
        if page is not None:
            pages_with_text.add(page)

    for item, _ in doc.iterate_items(with_groups=True, included_content_layers={ContentLayer.BODY}):
        if isinstance(item, GroupItem):
            if item.label == GroupLabel.SHEET:
                flush()
                state["sheet"], state["heading"] = item.name, item.name
            continue
        if isinstance(item, (TitleItem, SectionHeaderItem)):
            flush()
            text = item.text.strip()
            original = original_headings.get(dash_key(text))
            if original and original != text:
                restored.append(original)
                text = original
            state["heading"] = text or state["heading"]
            if item_page(item) is not None:
                pages_with_text.add(item_page(item))
            continue
        if isinstance(item, TableItem):
            rows = table_rows(item, doc)
            if fmt == "xlsx":
                flush()
                xlsx_table_chunks(chunks, rows, path, state["sheet"])
            else:
                add_lines(table_lines(rows), item_page(item))
            continue
        if isinstance(item, PictureItem):
            caption = item.caption_text(doc).strip()
            figures.append({"page": item_page(item), "caption": caption})
            if caption:
                add_lines([caption], item_page(item))
            continue
        if isinstance(item, TextItem):
            text = item.text.strip()
            if not text:
                continue
            for heading, segment in split_merged_headings(text, patterns) if patterns else [(None, text)]:
                if heading is not None:
                    flush()
                    state["heading"] = heading
                    repaired.append(heading)
                if segment:
                    add_lines([segment], item_page(item))
            continue
        unhandled[type(item).__name__] += 1
    flush()
    return chunks, figures, unhandled, pages_with_text, repaired, restored


def xlsx_table_chunks(chunks, rows, path, sheet):
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        return
    width = max(len(row) for row in rows)
    if width <= 2:  # key/value sheet
        lines = [": ".join(cell for cell in row[:2] if cell) for row in rows]
        add_chunk(chunks, "\n".join(lines), base_meta(path, "xlsx", sheet, sheet=sheet))
        return
    header, data = rows[0], rows[1:]
    for number, row in enumerate(data, start=2):
        lines = [f"{name or f'Column {i}'}: {value}" for i, (name, value) in enumerate(zip(header, row), start=1) if value]
        heading = " — ".join(cell for cell in row[:2] if cell)
        add_chunk(chunks, "\n".join(lines), base_meta(path, "xlsx", heading, sheet=sheet, table_row=number))


# ---------- one file ----------

def load_file(converter, path):
    """Convert one file; returns (chunks, record)."""
    suffix = path.suffix.lower()
    fmt = FORMATS.get(suffix, (suffix or "(none)",))[0]
    record = {"path": relative(path), "format": fmt, "status": None, "chunks": 0, "reason": "",
              "notes": [], "figures": [], "ocr_pages": [], "seconds": 0.0}
    if suffix == LEGACY_DOC:
        record.update(status="legacy", reason="legacy Word .doc is not indexed; convert it to .docx")
        return [], record
    if suffix not in FORMATS:
        record.update(status="skipped", reason=f"unsupported format {suffix or '(no extension)'}")
        return [], record

    started = time.perf_counter()
    try:
        subject = None
        if fmt == "eml":
            source, subject, notes = minimal_email(path)
            record["notes"].extend(notes)
        else:
            source = path
        if fmt == "pdf":
            record["ocr_pages"] = pages_without_text_layer(path)
            if record["ocr_pages"]:
                record["notes"].append(f"OCR used for page(s) without a text layer: {record['ocr_pages']}")
        result = converter.convert(source, raises_on_error=False)
        if result.status == ConversionStatus.FAILURE or result.document is None:
            errors = "; ".join(e.error_message for e in result.errors) or "conversion failed"
            record.update(status="failed", reason=f"Docling: {errors}")
            return [], record
        section_lines = pdf_section_lines(path) if fmt == "pdf" else ()
        chunks, figures, unhandled, pages_with_text, repaired, restored = document_chunks(
            result.document, path, fmt, subject, section_lines, source_headings(path, fmt, section_lines))
        if restored:
            record["notes"].append(f"{len(restored)} heading(s) restored to source text (Docling wrote '—' as '-')")
        if repaired:
            record["notes"].append(
                f"split {len(repaired)} section heading(s) that Docling merged into body text "
                f"(headings from the PDF text layer): {', '.join(repaired)}")
    except Exception as err:  # noqa: BLE001 - reported per file, never silent
        record.update(status="failed", reason=f"{type(err).__name__}: {err}")
        return [], record
    finally:
        record["seconds"] = round(time.perf_counter() - started, 1)

    record["figures"] = figures
    gaps = []
    if result.status == ConversionStatus.PARTIAL_SUCCESS:
        gaps.append("Docling partial success: " + ("; ".join(e.error_message for e in result.errors) or "no details"))
    if unhandled:
        gaps.append("not indexed item types: " + ", ".join(f"{k} x{v}" for k, v in sorted(unhandled.items())))
    if fmt == "pdf":
        empty_pages = sorted(set(result.document.pages) - pages_with_text)
        if empty_pages:
            gaps.append(f"no text on page(s) {empty_pages}, even after OCR")
    if not chunks:
        record.update(status="failed", reason="no extractable text" + (f" ({'; '.join(gaps)})" if gaps else ""))
        return [], record
    record.update(status="partial" if gaps else "indexed", chunks=len(chunks), reason="; ".join(gaps))
    return chunks, record


def load_corpus(corpus_dir=CORPUS_DIR, converter=None):
    converter = converter or build_converter()
    chunks, records = [], []
    for path in discover(corpus_dir):
        file_chunks, record = load_file(converter, path)
        chunks.extend(file_chunks)
        records.append(record)
    return chunks, records


# ---------- report ----------

def summary_by_format(records):
    table = {}
    for record in records:
        counts = table.setdefault(record["format"], Counter())
        counts["discovered"] += 1
        counts[record["status"]] += 1
        counts["chunks"] += record["chunks"]
    order = FORMAT_ORDER + sorted(set(table) - set(FORMAT_ORDER))
    rows = [(fmt, table.get(fmt, Counter())) for fmt in order if fmt in FORMAT_ORDER or fmt in table]
    totals = Counter()
    for _, counts in rows:
        totals.update(counts)
    return rows, totals


def report_markdown(records):
    rows, totals = summary_by_format(records)
    columns = ["discovered"] + STATUSES + ["chunks"]
    lines = ["| Format | " + " | ".join(c.capitalize() for c in columns) + " |",
             "|---|" + "---:|" * len(columns)]
    for fmt, counts in rows + [("**total**", totals)]:
        lines.append(f"| {fmt} | " + " | ".join(str(counts[c]) for c in columns) + " |")
    lines += ["", "| File | Format | Status | Chunks | Seconds | Reason / notes |", "|---|---|---|---:|---:|---|"]
    for r in records:
        detail = "; ".join(x for x in [r["reason"], *r["notes"]] if x) or "–"
        lines.append(f"| `{r['path']}` | {r['format']} | {r['status']} | {r['chunks']} | {r['seconds']} | {detail} |")
    return "\n".join(lines)


def figures_markdown(records):
    figures = [(r["path"], f) for r in records for f in r["figures"]]
    if not figures:
        return "No figures found in the corpus, so no picture descriptions are needed."
    lines = ["Picture descriptions are disabled. These figures need a description before their content is searchable:", ""]
    lines += [f"- `{path}`, page {f['page']}: " + (f"caption \"{f['caption']}\"" if f["caption"] else "no caption")
              for path, f in figures]
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print("Versions:", installed_versions())
    chunks, records = load_corpus()
    print(report_markdown(records))
    print()
    print(figures_markdown(records))
    print(f"\nTotal chunks: {len(chunks)}")


if __name__ == "__main__":
    main()
