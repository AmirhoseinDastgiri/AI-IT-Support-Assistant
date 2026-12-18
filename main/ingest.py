"""Load every file in data/corpus into RAG chunks, with a per-file report.

Supported formats and how they are chunked:
- Markdown: one chunk per non-empty section (read_md_sections.py, unchanged).
- PDF:      text per page, split at section lines such as "EMP-001.1 — Notice";
            metadata keeps the page number. A section that continues onto the
            next page becomes a second chunk with that page's number. A page
            without section lines becomes one chunk for that page.
- DOCX:     split at Title/Heading paragraphs; tables stay in place.
- HTML:     split at <h1>-<h6>; all visible text is kept, tables included.
- XLSX:     per sheet. Sheets with more than two columns: the first non-empty
            row is the header and every data row becomes one chunk written as
            "Header: value" lines. Sheets with one or two columns are read as
            key/value lists and become one chunk.
- EML:      the subject and one body only (text/plain preferred, else HTML
            converted to text). Attachments are never indexed; their count is
            reported.

Tables (DOCX, HTML) are written row by row with the header repeated in each
row ("Header: value; Header: value"), so headers stay with their rows.

Every discovered file ends up in the report as indexed, failed, skipped
(unsupported format) or legacy .doc; nothing is skipped silently. Files are
only read, never modified. Only data/corpus is read; data/evaluation and
data/metadata are not indexed.

Run: venv/Scripts/python.exe -m main.ingest   (report only, no API key needed)
"""

import email
import hashlib
import re
import sys
from collections import Counter
from datetime import date, datetime, time
from email import policy
from itertools import zip_longest
from pathlib import Path

import docx
import openpyxl
from bs4 import BeautifulSoup, CData, Comment, Declaration, Doctype, NavigableString, ProcessingInstruction
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from main.read_md_sections import make_chunks, read_sections

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
EXCLUDED_DIRS = [ROOT / "data" / "evaluation", ROOT / "data" / "metadata"]
MAX_CHUNK_CHARS = 4000

FORMATS = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".md": "markdown",
    ".html": "html",
    ".htm": "html",
    ".xlsx": "xlsx",
    ".eml": "eml",
}
FORMAT_ORDER = ["pdf", "docx", "markdown", "html", "xlsx", "eml"]
LEGACY_DOC = ".doc"

SECTION_LINE = re.compile(r"^[A-Z][A-Z0-9]*-\d+(?:\.\d+)+\s+—\s+\S.*$")
HTML_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
HTML_SKIP = {"script", "style", "noscript", "template", "head", "title"}
HTML_BLOCKS = {
    "p", "div", "section", "article", "header", "footer", "main", "aside", "nav",
    "li", "ul", "ol", "dl", "dt", "dd", "pre", "blockquote", "figure", "figcaption",
    "address", "hr", "form", "fieldset",
}
HTML_NON_TEXT = (Comment, Doctype, Declaration, CData, ProcessingInstruction)


# ---------- helpers ----------

def relative(path):
    """Repo-relative POSIX path; absolute for files outside the repo."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def base_meta(path, fmt, heading, **extra):
    meta = {"source": path.name, "path": relative(path), "format": fmt, "heading": heading or path.stem}
    meta.update({key: value for key, value in extra.items() if value is not None})
    return meta


def clean_lines(text):
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def split_long(text):
    """Split text longer than MAX_CHUNK_CHARS at line breaks (hard split as a last resort)."""
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]
    parts, current = [], ""
    for line in text.splitlines():
        while len(line) > MAX_CHUNK_CHARS:
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:MAX_CHUNK_CHARS])
            line = line[MAX_CHUNK_CHARS:]
        if current and len(current) + 1 + len(line) > MAX_CHUNK_CHARS:
            parts.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        parts.append(current)
    return parts


def add_chunk(chunks, text, meta):
    text = clean_lines(text)
    if not text:
        return
    parts = split_long(text)
    for number, part in enumerate(parts, start=1):
        part_meta = dict(meta)
        if len(parts) > 1:
            part_meta["part"] = number
        chunks.append({"text": part, "metadata": part_meta})


def cell_text(value):
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return " ".join(str(value).split())


def table_lines(rows):
    """Write a table row by row, repeating the header in each row."""
    rows = [[cell_text(cell) for cell in row] for row in rows]
    rows = [row for row in rows if any(row)]
    if not rows:
        return []
    header = rows[0]
    if len(rows) == 1:
        return [" | ".join(cell for cell in header if cell)]
    lines = []
    for row in rows[1:]:
        pairs = [
            f"{name or f'Column {index}'}: {value}"
            for index, (name, value) in enumerate(zip_longest(header, row, fillvalue=""), start=1)
            if value
        ]
        lines.append("; ".join(pairs))
    return lines


# ---------- loaders: each returns (chunks, notes) ----------

def load_markdown(path):
    chunks = make_chunks(path, read_sections(path))
    for chunk in chunks:
        chunk["metadata"] = base_meta(path, "markdown", chunk["metadata"]["heading"])
    return chunks, []


def load_pdf(path):
    reader = PdfReader(path)
    chunks, notes = [], []
    title, heading = None, None
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            notes.append(f"page {page_number}: no extractable text")
            continue
        body = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            if title is None:
                title = line  # first line is the document title, used as the intro heading
                continue
            if SECTION_LINE.match(line):
                add_chunk(chunks, "\n".join(body), base_meta(path, "pdf", heading or title, page=page_number))
                heading, body = line, []
                continue
            body.append(line)
        add_chunk(chunks, "\n".join(body), base_meta(path, "pdf", heading or title, page=page_number))
    return chunks, notes


def load_docx(path):
    document = docx.Document(path)
    sections = [[None, []]]
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text.strip()
            style = block.style.name if block.style is not None else ""
            if text and (style == "Title" or style.startswith("Heading")):
                sections.append([text, []])
            elif text:
                sections[-1][1].append(text)
        else:  # table
            sections[-1][1].extend(table_lines([[cell.text for cell in row.cells] for row in block.rows]))
    chunks = []
    for heading, lines in sections:
        add_chunk(chunks, "\n".join(lines), base_meta(path, "docx", heading))
    return chunks, []


def html_sections(soup, first_heading):
    """Walk the document in order; headings start sections, tables are written with headers."""
    sections = [[first_heading, []]]

    def walk(node):
        for child in node.children:
            if isinstance(child, HTML_NON_TEXT):
                continue
            if isinstance(child, NavigableString):
                sections[-1][1].append(str(child))
                continue
            name = child.name
            if name in HTML_SKIP:
                continue
            if name in HTML_HEADINGS:
                sections.append([child.get_text(" ", strip=True), []])
            elif name == "table":
                rows = [[cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])] for tr in child.find_all("tr")]
                sections[-1][1].append("\n" + "\n".join(table_lines(rows)) + "\n")
            elif name == "br":
                sections[-1][1].append("\n")
            else:
                block = name in HTML_BLOCKS
                if block:
                    sections[-1][1].append("\n")
                walk(child)
                if block:
                    sections[-1][1].append("\n")

    walk(soup.body or soup)
    return [(heading, "".join(parts)) for heading, parts in sections]


def load_html(path):
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else path.stem
    chunks = []
    for heading, text in html_sections(soup, title):
        add_chunk(chunks, text, base_meta(path, "html", heading))
    return chunks, []


def load_xlsx(path):
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    chunks, notes = [], []
    try:
        for sheet in workbook.worksheets:
            rows = [
                (number, [cell_text(value) for value in row])
                for number, row in enumerate(sheet.iter_rows(values_only=True), start=1)
            ]
            rows = [(number, row) for number, row in rows if any(row)]
            if not rows:
                notes.append(f"sheet {sheet.title!r}: empty")
                continue
            width = max(max(i for i, cell in enumerate(row) if cell) + 1 for _, row in rows)
            if width <= 2:  # key/value sheet
                lines = [": ".join(cell for cell in row[:2] if cell) for _, row in rows]
                add_chunk(chunks, "\n".join(lines), base_meta(path, "xlsx", sheet.title, sheet=sheet.title))
                continue
            (_, header), data = rows[0], rows[1:]
            for number, row in data:
                lines = [
                    f"{name or f'Column {index}'}: {value}"
                    for index, (name, value) in enumerate(zip_longest(header, row[:width], fillvalue=""), start=1)
                    if value
                ]
                heading = " — ".join(cell for cell in row[:2] if cell)
                add_chunk(chunks, "\n".join(lines), base_meta(path, "xlsx", heading, sheet=sheet.title, row=number))
    finally:
        workbook.close()
    return chunks, notes


def load_eml(path):
    message = email.message_from_bytes(path.read_bytes(), policy=policy.default)
    subject = " ".join(str(message["subject"] or "").split())
    notes = []
    attachments = list(message.iter_attachments()) if message.is_multipart() else []
    if attachments:
        notes.append(f"{len(attachments)} attachment(s) not indexed")
    part = message.get_body(preferencelist=("plain", "html"))
    body = ""
    if part is not None:
        content = part.get_content()
        if part.get_content_subtype() == "html":
            soup = BeautifulSoup(content, "html.parser")
            body = "".join(text for _, text in html_sections(soup, None))
        else:
            body = content
        notes.append(f"body: {part.get_content_type()}")
    else:
        notes.append("no text body found")
    text = f"Subject: {subject}\n\n{body}" if subject else body
    chunks = []
    add_chunk(chunks, text, base_meta(path, "eml", subject or path.stem))
    return chunks, notes


LOADERS = {
    "pdf": load_pdf,
    "docx": load_docx,
    "markdown": load_markdown,
    "html": load_html,
    "xlsx": load_xlsx,
    "eml": load_eml,
}


# ---------- corpus ----------

def discover(corpus_dir=CORPUS_DIR):
    paths = sorted(p for p in corpus_dir.rglob("*") if p.is_file())
    for path in paths:  # guard: never read evaluation answers or authoring metadata
        if any(excluded.resolve() in path.resolve().parents for excluded in EXCLUDED_DIRS):
            raise RuntimeError(f"{relative(path)} is inside an excluded folder")
    return paths


def load_corpus(corpus_dir=CORPUS_DIR):
    """Return (chunks, records). Each record describes one discovered file."""
    chunks, records = [], []
    for path in discover(corpus_dir):
        suffix = path.suffix.lower()
        record = {"path": relative(path), "format": FORMATS.get(suffix, suffix or "(none)"), "chunks": 0, "notes": []}
        if suffix == LEGACY_DOC:
            record.update(status="legacy", reason="legacy Word .doc is not supported; convert it to .docx")
        elif suffix not in FORMATS:
            record.update(status="skipped", reason=f"unsupported format {suffix or '(no extension)'}")
        else:
            try:
                file_chunks, notes = LOADERS[FORMATS[suffix]](path)
            except Exception as err:  # noqa: BLE001 - reported per file, never silent
                record.update(status="failed", reason=f"{type(err).__name__}: {err}")
            else:
                record["notes"] = notes
                if file_chunks:
                    record.update(status="indexed", chunks=len(file_chunks))
                    chunks.extend(file_chunks)
                else:
                    record.update(status="failed", reason="no extractable text")
        records.append(record)
    return chunks, records


def problem_records(records):
    return [r for r in records if r["status"] != "indexed"]


def print_report(records, out=sys.stdout):
    by_format = {}
    for record in records:
        counts = by_format.setdefault(record["format"], Counter())
        counts["discovered"] += 1
        counts[record["status"]] += 1
        counts["chunks"] += record["chunks"]
    order = FORMAT_ORDER + sorted(set(by_format) - set(FORMAT_ORDER))
    print(f"{'Format':<10}{'Discovered':>11}{'Indexed':>9}{'Failed':>8}{'Skipped':>9}{'Legacy':>8}{'Chunks':>8}",
          file=out)
    totals = Counter()
    for fmt in order:
        counts = by_format.get(fmt, Counter())
        if fmt not in FORMAT_ORDER and not counts:
            continue
        totals.update(counts)
        print(f"{fmt:<10}{counts['discovered']:>11}{counts['indexed']:>9}{counts['failed']:>8}"
              f"{counts['skipped']:>9}{counts['legacy']:>8}{counts['chunks']:>8}", file=out)
    print(f"{'total':<10}{totals['discovered']:>11}{totals['indexed']:>9}{totals['failed']:>8}"
          f"{totals['skipped']:>9}{totals['legacy']:>8}{totals['chunks']:>8}", file=out)

    legacy = [r for r in records if r["status"] == "legacy"]
    print(f"\nLegacy .doc files: {len(legacy) if legacy else 'none found'}", file=out)
    for record in legacy:
        print(f"  - {record['path']}: {record['reason']}", file=out)
    for status in ("failed", "skipped"):
        listed = [r for r in records if r["status"] == status]
        print(f"{status.capitalize()} files: {len(listed) if listed else 'none'}", file=out)
        for record in listed:
            print(f"  - {record['path']}: {record['reason']}", file=out)
    noted = [r for r in records if r["notes"]]
    if noted:
        print("Notes:", file=out)
        for record in noted:
            print(f"  - {record['path']}: {'; '.join(record['notes'])}", file=out)


def corpus_fingerprint(corpus_dir=CORPUS_DIR):
    """SHA-256 of every corpus file, to show that ingestion does not modify the sources."""
    return {relative(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in discover(corpus_dir)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    before = corpus_fingerprint()
    chunks, records = load_corpus()
    print_report(records)
    print(f"\nSource files unchanged after ingestion: {before == corpus_fingerprint()}")
    print("\nOne example chunk per format:")
    seen = set()
    for chunk in chunks:
        fmt = chunk["metadata"]["format"]
        if fmt in seen:
            continue
        seen.add(fmt)
        print(f"\n[{fmt}] metadata: {chunk['metadata']}")
        for line in chunk["text"].splitlines():
            print(f"    {line}")


if __name__ == "__main__":
    main()
