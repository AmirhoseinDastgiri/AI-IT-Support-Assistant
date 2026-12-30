"""Build a fresh on-disk Chroma index from data/corpus with Docling, and promote
it only if it passes the checks.

Steps:
1. Validate one real file per format (PDF, DOCX, Markdown, HTML, XLSX, EML),
   including the NET-002.2 text and the NET-004 table rows, and an OCR test on
   a synthetic image-only PDF (temporary file, never indexed). Stops on failure.
2. Ingest every corpus file with Docling (docling_ingest.py).
3. Embed the chunks into a new folder index/docling-<timestamp>.
4. Run the RAG checks (rag_checks.py) on the new index and on the current one.
5. Promote the new index (index/ACTIVE) only if validation passed, no file
   failed, and every gating check passed. Otherwise the current index stays.
6. Save the actual results to reports/evaluation/YYYY-MM-DD_HHMM_<short-commit>.md (format of
   EVALUATION_TEMPLATE.md) plus a case-level JSONL file next to it.

Needs OPENROUTER_API_KEY. Run: venv/Scripts/python.exe -m main.build_index
"""

import hashlib
import json
import logging
import platform
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import openpyxl

from main import docling_ingest as di
from main import rag_checks
from main.assistant import Assistant
from main import ingest
from main.ingest import corpus_fingerprint
from main.search_chunks import INDEX_DIR, active_index_path, build_index, promote_index, read_setting

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "evaluation"
CORPUS = ROOT / "data" / "corpus"


# ---------- step 1: validation ----------

def find_chunk(chunks, heading_prefix):
    return next((c for c in chunks if c["metadata"]["heading"].startswith(heading_prefix)), None)


def validate_text_section(converter, rel, section, sentence, page=None):
    chunks, record = di.load_file(converter, CORPUS / rel)
    chunk = find_chunk(chunks, section)
    problems = []
    if record["status"] != "indexed":
        problems.append(f"status {record['status']}: {record['reason']}")
    if chunk is None:
        problems.append(f"no chunk with heading {section}")
    else:
        if sentence not in chunk["text"]:
            problems.append("expected sentence not found in the section chunk")
        if page is not None and chunk["metadata"].get("page") != page:
            problems.append(f"page {chunk['metadata'].get('page')} instead of {page}")
    return {"file": rel, "check": f"{section}: \"{sentence}\"" + (f" on page {page}" if page else ""),
            "passed": not problems, "problems": problems, "evidence": chunk}


def validate_xlsx(converter, rel):
    chunks, record = di.load_file(converter, CORPUS / rel)
    workbook = openpyxl.load_workbook(CORPUS / rel, read_only=True, data_only=True)
    try:
        sheet = workbook["Reference"]
        rows = [[str(v) for v in row] for row in sheet.iter_rows(values_only=True) if any(row)]
    finally:
        workbook.close()
    header, data = rows[0], rows[1:]
    problems, evidence = [], []
    for row in data:
        expected = "\n".join(f"{h}: {v}" for h, v in zip(header, row))
        match = next((c for c in chunks if c["text"] == expected), None)
        if match is None:
            problems.append(f"row {row[0]} not found as 'Header: value' chunk")
        elif match["metadata"].get("sheet") != "Reference":
            problems.append(f"row {row[0]} has sheet {match['metadata'].get('sheet')!r}")
        else:
            evidence.append(match)
    meta_chunk = next((c for c in chunks if c["metadata"].get("sheet") == "Metadata"), None)
    if meta_chunk is None or "Title: Network Error Code Reference" not in meta_chunk["text"]:
        problems.append("Metadata sheet not read as key/value list")
    if record["status"] != "indexed":
        problems.append(f"status {record['status']}: {record['reason']}")
    return {"file": rel, "check": f"{len(data)} rows of sheet Reference as 'Header: value' chunks, "
                                  "sheet name kept; Metadata sheet as key/value list",
            "passed": not problems, "problems": problems, "evidence": evidence + ([meta_chunk] if meta_chunk else [])}


def validate_eml(converter, rel, body_sentence, expected_body_type):
    chunks, record = di.load_file(converter, CORPUS / rel)
    problems = []
    if len(chunks) != 1:
        problems.append(f"{len(chunks)} chunks instead of 1")
    text = chunks[0]["text"] if chunks else ""
    if not text.startswith("Subject: "):
        problems.append("subject missing")
    if text.count(body_sentence) != 1:
        problems.append(f"body sentence found {text.count(body_sentence)} times (expected exactly once)")
    for header in ("From:", "To:", "Cc:", "Date:", "@"):
        if header in text:
            problems.append(f"{header!r} in indexed text")
    if f"body: {expected_body_type}" not in record["notes"]:
        problems.append(f"body type {record['notes']} instead of {expected_body_type}")
    return {"file": rel, "check": f"subject + one {expected_body_type} body only, no headers or attachments",
            "passed": not problems, "problems": problems, "evidence": chunks[0] if chunks else None}


def validate_ocr(converter):
    from PIL import Image, ImageDraw, ImageFont

    engine = []

    class Capture(logging.Handler):
        def emit(self, record):
            if "OCR model selected" in record.getMessage():
                engine.append(record.getMessage())

    handler = Capture()
    ocr_logger = logging.getLogger("docling.models.stages.ocr.auto_ocr_model")
    ocr_logger.addHandler(handler)
    ocr_logger.setLevel(logging.INFO)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            image = Image.new("RGB", (1240, 1754), "white")
            draw = ImageDraw.Draw(image)
            try:
                font = ImageFont.truetype("arial.ttf", 40)
            except OSError:
                font = ImageFont.load_default()
            draw.text((100, 150), "OCR-001.1 Scanned notice", fill="black", font=font)
            draw.text((100, 260), "Printer RB-PRN-7 is replaced on 5 January 2027.", fill="black", font=font)
            pdf = Path(tmp) / "synthetic-image-only.pdf"
            image.save(pdf, "PDF", resolution=150)
            chunks, record = di.load_file(converter, pdf)
    finally:
        ocr_logger.removeHandler(handler)
    text = " ".join(c["text"] for c in chunks)
    problems = []
    if record["ocr_pages"] != [1]:
        problems.append(f"image-only pages detected: {record['ocr_pages']}")
    if "RB-PRN-7" not in text or "5 January 2027" not in text:
        problems.append("OCR text not recognised")
    return {"file": "synthetic image-only PDF (temporary, not indexed)",
            "check": "OCR reads 'Printer RB-PRN-7 is replaced on 5 January 2027.'",
            "passed": not problems, "problems": problems,
            "evidence": {"text": text, "engine": engine[0] if engine else "not logged", "seconds": record["seconds"]}}


def run_validation(converter):
    return {
        "pdf": validate_text_section(converter, "pdf/NET-002.pdf", "NET-002.2",
                                     "Bei RB-VPN-17 muss zuerst die automatische Uhrzeitsynchronisierung geprüft werden.",
                                     page=1),
        "docx": validate_text_section(converter, "docx/EMP-002.docx", "EMP-002.1",
                                      "Die Führungskraft meldet einen geplanten Austritt mindestens fünf Arbeitstage vorher."),
        "markdown": validate_text_section(converter, "markdown/EMP-003.md", "EMP-003.1",
                                          "Die neue Führungskraft beantragt benötigte Rollen vor dem Wechseltermin."),
        "html": validate_text_section(converter, "html/FAQ-001.html", "FAQ-001.1",
                                      "A support ticket should include device asset tag, symptom, error code if "
                                      "available and time of occurrence."),
        "xlsx": validate_xlsx(converter, "xlsx/NET-004.xlsx"),
        "eml (text/plain + text/html)": validate_eml(converter, "eml/EML-002-loan-laptop-pickup.eml",
                                                     "Bring the booking code TRAIN-B214.", "text/plain"),
        "eml (html only)": validate_eml(converter, "eml/EML-003-team-drive-read-only.eml",
                                        "Bestehende Dateien können geöffnet werden", "text/html"),
        "ocr": validate_ocr(converter),
    }


def compare_with_previous_loader(chunks):
    """Compare Docling chunks with the previous loader (ingest.py) by path, heading and text."""
    def key(chunk):
        return chunk["metadata"]["path"], chunk["metadata"]["heading"], " ".join(chunk["text"].split())
    previous, _ = ingest.load_corpus()
    old, new = {key(c) for c in previous}, {key(c) for c in chunks}
    return {"previous": len(previous), "docling": len(chunks), "identical": len(old & new),
            "only_previous": sorted(old - new), "only_docling": sorted(new - old)}


# ---------- report ----------

def md_cell(text):
    return rag_checks.one_line(str(text)).replace("|", "\\|")


def evidence_block(evidence):
    if evidence is None:
        return "_no chunk_"
    items = evidence if isinstance(evidence, list) else [evidence]
    parts = []
    for item in items:
        if "metadata" in item:
            parts.append(f"metadata: `{item['metadata']}`\n\n```text\n{item['text']}\n```")
        else:
            parts.append("\n".join(f"- {k}: {v}" for k, v in item.items()))
    return "\n\n".join(parts)


def count_passed(results):
    items = results["answers"] + results["retrieval"]
    return sum(r["passed"] for r in items), len(items)


def git_state():
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
        return commit, f"`{commit}`, working tree {'not clean' if dirty else 'clean'}"
    except (OSError, subprocess.CalledProcessError):
        return "nogit", "Not a git repository: no commit to record"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def corpus_hash(fingerprint):
    return hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(fingerprint.items())).encode()).hexdigest()


def rate(pair):
    done, total = pair
    return f"{done}/{total}", (f"{done / total:.0%}" if total else "–")


def metric_rows(name, definition, by_lang):
    count, pct = rate(by_lang["all"])
    split = ", ".join(f"{lang.upper()} {rate(by_lang[lang])[0]}" for lang in ("de", "en") if by_lang[lang][1])
    return f"| {name} | {definition} | {count}" + (f" ({split})" if split else "") + f" | {pct} |"


def answer_row(r, suite):
    if "no_answer" in r:
        expected = f"abstain: \"{r['no_answer']}\", no number, no citation"
    else:
        expected = f"cite {r['source']}; facts {r['tokens']}" + (
            f"; starts with {'/'.join(r['starts_with'])}" if "starts_with" in r else "")
    rank = f"rank {r['rank']}" if r.get("rank") else ("not in top-3" if "source" in r else "–")
    actual = f"{r['answer']} [cited: {'; '.join(r['sources']) or 'none'}; retrieval: {rank}]"
    if r["passed"]:
        reason = "–"
    else:
        where = "retrieval" if "source" in r and not r.get("rank") else "answer"
        reason = f"{'; '.join(r['problems'])} (in {where}; evidence: case-level JSONL)"
    return (f"| {r['id']} | {suite} | {r['lang'].upper()} | {md_cell(expected)} | {md_cell(actual)} | "
            f"{'PASS' if r['passed'] else 'FAIL'} | {md_cell(reason)} |")


def probe_row(r, suite):
    reason = "–" if r["passed"] else f"top hit is {r['top']} (expected {r['expected']}, format {r['format']})"
    return (f"| probe-{r['format']} | {suite} | – | {md_cell("top-1 is " + r["expected"] + " (" + r["format"] + ")")} | "
            f"{md_cell(r['top'])} | {'PASS' if r['passed'] else 'FAIL'} | {md_cell(reason)} |")


def write_reports(report_path, jsonl_path, ctx):
    v, new, cur = ctx["versions"], ctx["new_results"], ctx["current_results"]
    m_new, m_cur = rag_checks.metrics(new), rag_checks.metrics(cur)
    new_label, cur_label = f"new index `index/{ctx['new_index']}`", f"current index ({ctx['current_label']})"
    np_, nt = count_passed(new)
    cp, ct = count_passed(cur)
    lines = [
        "# Rheinbridge IT Support Assistant — Evaluation",
        "",
        f"**Run status:** COMPLETED — {ctx['decision']}",
        "",
        "Suite: Docling ingestion of `data/corpus`, fresh index, and the RAG checks (`build_index.py`). "
        "All corpus content, tickets and policies are synthetic.",
        "",
        "## 1. Reproduce this run",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Run date/time and time zone | {ctx['started']:%Y-%m-%d %H:%M:%S} {ctx['started'].astimezone().tzname()} |",
        f"| Git commit and whether the working tree was clean | {ctx['git']} |",
        "| Exact command run from repository root | `venv\\Scripts\\python.exe -m main.build_index` |",
        f"| Gold dataset paths, versions or hashes | `data/evaluation/eml_smoke_cases.json` sha256 `{ctx['gold_hash'][:16]}…`; "
        f"built-in cases in `rag_checks.py` sha256 `{ctx['checks_hash'][:16]}…` |",
        f"| Corpus version, indexed files and chunks | Seed release 0.1 (`data/README.md`); corpus sha256 "
        f"`{ctx['corpus_hash'][:16]}…`; {ctx['indexed_files']} of {len(ctx['records'])} files indexed; "
        f"{ctx['new_count']} chunks |",
        f"| Chat model ID(s) and settings | `{ctx['chat_model']}` via OpenRouter, temperature 0 (rewrite, answer, router) |",
        f"| Embedding model, top-k and query rewrite setting | `openai/text-embedding-3-small`, top-k {rag_checks_top_k()}, "
        "query rewrite on (LangChain rewrite prompt in `prompts/query_rewrite_system.txt`) |",
        "| Priority policy version and SLA calendar fixture | `RB-ITSM-PRIORITY-V1` v1.0 and empty holiday list; "
        "neither exercised in this run |",
        f"| Case-level CSV or JSONL output | `{jsonl_path.relative_to(ROOT).as_posix()}` |",
        "",
        "Ingestion: Docling " + v["docling"] + " (versions in Appendix A). Evaluation data is read by the checks "
        "only; it is never indexed.",
        "",
        "## 2. Results at a glance",
        "",
        f"Gating checks call the RAG path directly, without the router. New index: {np_}/{nt} checks passed; "
        f"current index: {cp}/{ct}. Grounded answer accuracy is scored automatically (required key facts, a "
        "supporting citation, and for eml-003 the yes/no direction); a manual review for unsupported claims is "
        "**NOT REVIEWED**.",
        "",
        "| Metric | Definition | Count | Rate |",
        "|---|---|---|---|",
    ]
    for label, m in ((new_label, m_new), (cur_label, m_cur)):
        lines += [
            metric_rows(f"RAG Hit@3 — {label}", "Answerable cases with the expected source in the first three retrieved hits / answerable cases", m["hit@3"]),
            metric_rows(f"RAG grounded answer accuracy — {label}", "Answerable cases with all key facts and a supporting citation / answerable cases (automated)", m["grounded"]),
            metric_rows(f"RAG false answer rate — {label}", "Unanswerable cases with a substantive answer, a number or a citation / unanswerable cases", m["false_answer"]),
            metric_rows(f"Retrieval probes top-1 — {label}", "Probes whose top hit is the expected section of the expected format / probes", m["probes"]),
        ]
    lines += [
        "| Priority outcome accuracy, model A | Correct priority or correct targeted clarification / priority cases | Not run (out of scope: ingestion change) | – |",
        "| Priority outcome accuracy, model B | Same cases and scoring as model A | Not run | – |",
        "| P1 misses, by model | Expected P1 cases not classified as P1 / expected P1 cases | Not run | – |",
        "| Ticket workflow smoke tests | Passed end-to-end ticket scenarios / ticket scenarios run | Not run (ticket tools unchanged) | – |",
        "",
        f"Run errors: none. Excluded cases: none. Routing is recorded in section 3 but does not gate.",
        "",
        "## 3. Case-by-case results and reasons",
        "",
        "| Case ID | Suite / model | Language | Expected | Actual | PASS / FAIL / ERROR / NOT REVIEWED | Reason |",
        "|---|---|---|---|---|---|---|",
    ]
    for fmt, r in ctx["validation"].items():
        lines.append(f"| validate-{fmt.split()[0]}{'-' + fmt.split('(')[1].rstrip(')').split()[0] if '(' in fmt else ''} | "
                     f"Ingestion validation (Docling) | – | {md_cell(r['check'])} | `{r['file']}` (evidence: Appendix A) | "
                     f"{'PASS' if r['passed'] else 'FAIL'} | {md_cell('; '.join(r['problems']) or '–')} |")
    for results, label in ((new, f"RAG / {new_label} / {ctx['chat_model']}"), (cur, f"RAG / {cur_label} / {ctx['chat_model']}")):
        lines += [answer_row(r, label) for r in results["answers"]]
        lines += [probe_row(r, f"Retrieval probe / {label.split(' / ')[1]}") for r in results["retrieval"]]
    for r in new["routing"]:
        ok = r["path"] == "rag"
        lines.append(f"| route-{r['id']} | Routing (informational) / {ctx['chat_model']} | – | `rag` | `{r['path']}` | "
                     f"{'PASS' if ok else 'FAIL'} | {'–' if ok else 'router chose a tool path; the app would not reach RAG (not gating)'} |")
    lines += ["", "Expected facts of the EML cases (from `eml_smoke_cases.json`):", ""]
    for r in new["answers"]:
        if "facts" in r:
            lines.append(f"- **{r['id']}**: " + "; ".join(r["facts"]) + f" — key tokens checked: {r['tokens']}")

    failures = [r for r in new["answers"] if not r["passed"]] + [r for r in new["retrieval"] if not r["passed"]]
    misroutes = [r for r in new["routing"] if r["path"] != "rag"]
    eml003 = next(r for r in new["answers"] if r["id"] == "eml-003")
    lines += [
        "",
        "## 4. Failures to fix and rerun",
        "",
        "| Case IDs | Confirmed failure | Likely component | Proposed fix | Retest result |",
        "|---|---|---|---|---|",
        "| eml-003 | Earlier run (`2026-12-14_1214_nogit.md`): on the Docling index the answer began \"Ja, … ab 08:00 Uhr "
        "bearbeiten\" in 3/3 runs (expected: no at 07:30); the previous index answered \"Nein\" 3/3. The only "
        "context difference was a heading written with \"-\" instead of \"—\". | Ingestion (Docling heading "
        "normalisation) exposing answer-step sensitivity on yes/no questions | Restore source heading text "
        "(done in `docling_ingest.py`) | This run: " + ("PASS" if eml003["passed"] else "FAIL") + " — "
        + md_cell(eml003["answer"]) + " |",
    ]
    for r in failures:
        lines.append(f"| {r.get('id', 'probe-' + r.get('format', ''))} | {md_cell('; '.join(r.get('problems', [])) or r.get('top', ''))} "
                     "| to be analysed | – | Not run |")
    for r in misroutes:
        lines.append(f"| route-{r['id']} | Router chose `{r['path']}` for a documentation question | Router prompt "
                     "(date/time in a documentation question) | Route to `sla` only for response-deadline questions "
                     "or a message that is only a date and time | Not run |")
    previous = sorted(p.name for p in REPORT_DIR.glob("*.md") if p.name not in (report_path.name, "EVALUATION_TEMPLATE.md"))
    lines += [
        "",
        "## 5. Decision and limits",
        "",
        f"- Index decision: {ctx['decision']} Active index after this run: {ctx['active_after']}.",
        f"- Selected model and why: `{ctx['chat_model']}` unchanged; no model comparison in this run.",
        "- Biggest remaining failure risk: the answer step's yes/no framing is sensitive to small context "
        "changes (eml-003), and the router can send documentation questions that contain a date and time to "
        "the SLA path.",
        f"- Scope and limitations of the gold set: {len(new['answers'])} RAG cases "
        f"({sum(r['lang'] == 'de' for r in new['answers'])} DE, {sum(r['lang'] == 'en' for r in new['answers'])} EN; "
        f"{sum('no_answer' in r for r in new['answers'])} unanswerable), {len(new['retrieval'])} retrieval probes, "
        f"{len(ctx['validation'])} ingestion validations. Small and synthetic; facts are checked by key tokens, "
        "not by a reviewer. No priority, SLA or ticket cases.",
        "- Previous comparable report, if any: " + (", ".join(f"`{n}`" for n in previous) if previous else "none") + ".",
        "",
        "## Appendix A. Docling ingestion",
        "",
        "- Packages: " + ", ".join(f"`{name}=={ver}`" for name, ver in v.items()),
        f"- OS: {platform.platform()}; Python {platform.python_version()}",
        "- PDF pipeline: OCR on (automatic engine; used only where a page or region has no text layer), table "
        "structure on, picture descriptions **off**",
        "- Not indexed by design: `data/evaluation/`, `data/metadata/`, email headers other than the subject, "
        "email attachments.",
        "",
        "### Files by format",
        "",
        "Statuses: indexed; partial (indexed with gaps); failed; skipped (unsupported format); legacy (.doc).",
        "",
        di.report_markdown(ctx["records"]),
        "",
        f"Source files unchanged by ingestion: {ctx['unchanged']}.",
        "",
        "### Figures needing picture descriptions",
        "",
        di.figures_markdown(ctx["records"]),
        "",
        "### Comparison with the previous loader (`ingest.py`)",
        "",
        f"{ctx['compare']['identical']} of {ctx['compare']['docling']} Docling chunks are identical to a chunk of the "
        f"previous loader ({ctx['compare']['previous']} chunks) in path, heading and text.",
        "",
    ]
    for label, items in (("Only in previous loader", ctx["compare"]["only_previous"]),
                         ("Only in Docling", ctx["compare"]["only_docling"])):
        if items:
            lines += [f"{label}:", ""] + [f"- `{p}` — {h}: {md_cell(t)[:160]}" for p, h, t in items] + [""]
    lines += ["### Validation evidence (chunks as indexed)", ""]
    for fmt, r in ctx["validation"].items():
        lines += [f"#### {fmt}", "", evidence_block(r["evidence"]), ""]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with jsonl_path.open("w", encoding="utf-8") as out:
        for fmt, r in ctx["validation"].items():
            out.write(json.dumps({"suite": "validation", "case": fmt, **r}, ensure_ascii=False, default=str) + "\n")
        for name, results in (("new", new), ("current", cur)):
            for kind in ("answers", "retrieval", "routing"):
                for r in results[kind]:
                    out.write(json.dumps({"suite": kind, "index": name, **r}, ensure_ascii=False, default=str) + "\n")


def rag_checks_top_k():
    from main.search_chunks import TOP_K
    return TOP_K


# ---------- main ----------

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING)
    started = datetime.now()
    stamp = f"{started:%Y%m%d-%H%M%S}"
    api_key = read_setting("OPENROUTER_API_KEY")
    chat_model = read_setting("OPENROUTER_CHAT_MODEL")
    versions = di.installed_versions()
    print("Versions:", versions)

    converter = di.build_converter()
    print("\n== 1. Validation ==")
    validation = run_validation(converter)
    for fmt, r in validation.items():
        print(f"  {fmt:30} {'PASS' if r['passed'] else 'FAIL'} {'; '.join(r['problems'])}")
    validation_ok = all(r["passed"] for r in validation.values())
    if not validation_ok:
        sys.exit("Validation failed: no index was built. The current index is unchanged.")

    print("\n== 2. Ingestion ==")
    before = corpus_fingerprint()
    chunks, records = di.load_corpus(converter=converter)
    unchanged = before == corpus_fingerprint()
    print(di.report_markdown(records).split("\n\n")[0])
    failed = [r for r in records if r["status"] == "failed"]
    compare = compare_with_previous_loader(chunks)
    print(f"  identical to previous loader: {compare['identical']}/{compare['docling']} chunks")

    print("\n== 3. Fresh index ==")
    new_name = f"docling-{stamp}"
    new_collection = build_index(chunks, api_key, path=INDEX_DIR / new_name, metadata={
        "ingestion": f"docling {versions['docling']}", "built": started.isoformat(timespec="seconds"),
        "chunks": len(chunks)})
    print(f"  index/{new_name}: {new_collection.count()} chunks")

    print("\n== 4. RAG checks ==")
    current_path = active_index_path()
    current_label = f"`index/{current_path.name}`" if current_path else "in-memory index from `ingest.py` (no index promoted yet)"
    new_results = rag_checks.run_all(Assistant(collection=new_collection))
    current_results = rag_checks.run_all(Assistant(), with_routing=False)
    np_, nt = count_passed(new_results)
    cp, ct = count_passed(current_results)
    print(f"  new index: {np_}/{nt} passed; current index: {cp}/{ct} passed")

    promote = validation_ok and not failed and unchanged and rag_checks.passed(new_results)
    if promote:
        promote_index(INDEX_DIR / new_name)
        decision = f"Promoted: index/{new_name} is now the active index."
    else:
        reasons = (["files failed"] if failed else []) + ([] if unchanged else ["source files changed"]) + \
                  ([] if rag_checks.passed(new_results) else ["RAG checks failed"])
        decision = f"Not promoted ({', '.join(reasons)}): the current index stays active."
    active = active_index_path()
    print(f"\n{decision}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    commit, git_text = git_state()
    report = REPORT_DIR / f"{started:%Y-%m-%d_%H%M}_{commit}.md"
    jsonl = report.with_name(report.stem + "_cases.jsonl")
    if report.exists() or jsonl.exists():
        sys.exit(f"{report.name} already exists; not overwriting an earlier report")
    write_reports(report, jsonl, {
        "started": started, "versions": versions, "chat_model": chat_model, "validation": validation,
        "records": records, "unchanged": unchanged, "compare": compare, "new_index": new_name,
        "new_count": new_collection.count(), "current_label": current_label,
        "active_after": f"`index/{active.name}`" if active else current_label,
        "new_results": new_results, "current_results": current_results, "decision": decision,
        "git": git_text, "gold_hash": sha256(rag_checks.EML_CASES_FILE), "checks_hash": sha256(rag_checks.__file__),
        "corpus_hash": corpus_hash(before), "indexed_files": sum(r["status"] in ("indexed", "partial") for r in records),
    })
    print(f"Report: {report.relative_to(ROOT).as_posix()}")
    sys.exit(0 if promote else 1)


if __name__ == "__main__":
    main()
