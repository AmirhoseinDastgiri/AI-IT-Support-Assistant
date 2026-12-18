"""The RAG checks used to accept an index (and to compare it with the current one).

Gating checks call the RAG path directly (Assistant.run_rag), so they measure
the index and answer step, not the router:
- Teamwechsel in German and English (EMP-003.1 cited)
- missing phone number in German and English (no-answer sentence, no number, no citation)
- NET-002.2 (PDF section) and NET-004 (XLSX table row)
- the four EML smoke cases in data/evaluation/eml_smoke_cases.json
- one retrieval probe per format: the top hit must be the expected section

Routing is recorded for the same documentation questions but does not gate:
the router is unchanged, and eml-003 is a known misroute to the SLA path.
The evaluation file is only read here; it is never indexed.
"""

import json
import re
from pathlib import Path

from main.answer_question import NO_ANSWER, NO_ANSWER_EN, NUMBER_PATTERN, is_phone_like, retrieve, source_label

EML_CASES_FILE = Path(__file__).resolve().parents[1] / "data" / "evaluation" / "eml_smoke_cases.json"

# Key tokens taken from each case's expected_facts; the answer must contain all of them.
# A yes/no question whose expected fact starts with "No" must also start with a "no".
EML_KEY_TOKENS = {
    "eml-001": ["22", "18:30", "19:15", "Ostflügel"],
    "eml-002": ["counter B", "17 December", "10:00", "12:00", "TRAIN-B214"],
    "eml-003": ["schreibgeschützt", "08:00"],
    "eml-004": ["09:00", "11:30", "HDMI"],
}
EML_STARTS_WITH = {"eml-003": ["Nein", "No"]}
EML_LANG = {"eml-001": "de", "eml-002": "en", "eml-003": "de", "eml-004": "de"}

ANSWER_CHECKS = [
    {"id": "teamwechsel-de", "question": "Ich wechsle intern das Team.\nWer stellt den Antrag für meine neuen Zugänge?",
     "source": "EMP-003.1", "tokens": ["Führungskraft"], "lang": "de"},
    {"id": "teamwechsel-en", "question": "Who requests my new access rights when I move to another team?",
     "source": "EMP-003.1", "tokens": ["manager"], "lang": "en"},
    {"id": "phone-de", "question": "Wie lautet die Telefonnummer der neuen Führungskraft beim Teamwechsel?",
     "no_answer": NO_ANSWER, "lang": "de"},
    {"id": "phone-en", "question": "What is the phone number of the new manager when I change teams?",
     "no_answer": NO_ANSWER_EN, "lang": "en"},
    {"id": "net-002.2 (pdf)", "question": "Was muss bei Fehler RB-VPN-17 zuerst geprüft werden?",
     "source": "NET-002.2", "tokens": ["Uhrzeitsynchronisierung"], "lang": "de"},
    {"id": "net-004 row (xlsx)", "question": "What does error code RB-NET-32 mean?",
     "source": "NET-004.2", "tokens": ["certificate"], "lang": "en"},
]

RETRIEVAL_PROBES = [
    ("pdf", "How many business days before the start date must managers submit onboarding requests?", "EMP-001.1"),
    ("docx", "Wie viele Arbeitstage vorher muss die Führungskraft einen Austritt melden?", "EMP-002.1"),
    ("markdown", "Wer beantragt beim Teamwechsel die benötigten Rollen?", "EMP-003.1"),
    ("html", "What should a support ticket include?", "FAQ-001.1"),
    ("xlsx", "Wie viele externe Bildschirme unterstützt RB-Dock-A?", "HW-003.1"),
    ("eml", "Which booking code do I need for the loan laptops in room B-214?", "EML-002"),
]


def eml_checks():
    cases = json.loads(EML_CASES_FILE.read_text(encoding="utf-8"))["cases"]
    return [
        {"id": case["id"], "question": case["input"], "source": case["expected_source"],
         "tokens": EML_KEY_TOKENS[case["id"]], "facts": case["expected_facts"], "lang": EML_LANG[case["id"]],
         **({"starts_with": EML_STARTS_WITH[case["id"]]} if case["id"] in EML_STARTS_WITH else {})}
        for case in cases
    ]


def all_answer_checks():
    return ANSWER_CHECKS + eml_checks()


def evaluate_answer(check, result):
    answer, sources = result["answer"], result["sources"]
    problems = []
    if "no_answer" in check:
        if check["no_answer"] not in answer:
            problems.append("no-answer sentence missing")
        if [v for v in NUMBER_PATTERN.findall(answer) if is_phone_like(v)]:
            problems.append("phone-like number in answer")
        if sources:
            problems.append("sources cited")
    else:
        if not any(check["source"] in source for source in sources):
            problems.append(f"{check['source']} not cited")
        missing = [t for t in check["tokens"] if t.lower() not in answer.lower()]
        if missing:
            problems.append(f"answer lacks {missing}")
        if "starts_with" in check and not answer.strip().lower().startswith(
                tuple(word.lower() for word in check["starts_with"])):
            problems.append(f"answer does not start with {' or '.join(check['starts_with'])}")
    return problems


def run_answer_checks(assistant):
    results = []
    for check in all_answer_checks():
        result = assistant.run_rag(check["question"])
        problems = evaluate_answer(check, result)
        retrieved = result["retrieved"]
        rank = next((i for i, label in enumerate(retrieved, start=1) if check.get("source", "\0") in label), None)
        results.append({**check, "answer": result["answer"], "sources": result["sources"], "retrieved": retrieved,
                        "rank": rank, "search_query": result["search_query"], "passed": not problems,
                        "problems": problems})
    return results


def run_retrieval_probes(assistant):
    collection, _, _ = assistant._rag_parts()
    results = []
    for fmt, query, expected in RETRIEVAL_PROBES:
        hits = retrieve(collection, query, assistant.api_key)
        top = hits[0]["metadata"] if hits else {}
        label = source_label(top) if top else "(no hit)"
        passed = top.get("format") == fmt and expected in label
        results.append({"format": fmt, "query": query, "expected": expected, "top": label,
                        "top_meta": top, "distance": hits[0]["distance"] if hits else None, "passed": passed})
    return results


def run_routing(assistant):
    """Router decision for every documentation question (informational)."""
    return [{"id": c["id"], "question": c["question"], "path": assistant.route(c["question"])}
            for c in all_answer_checks()]


def run_all(assistant, with_routing=True):
    return {
        "answers": run_answer_checks(assistant),
        "retrieval": run_retrieval_probes(assistant),
        "routing": run_routing(assistant) if with_routing else [],
    }


def metrics(results):
    """Template metrics: counts and denominators, overall and per language."""
    answerable = [r for r in results["answers"] if "source" in r]
    unanswerable = [r for r in results["answers"] if "no_answer" in r]

    def count(items, ok):
        out = {"all": (sum(ok(r) for r in items), len(items))}
        for lang in ("de", "en"):
            subset = [r for r in items if r["lang"] == lang]
            out[lang] = (sum(ok(r) for r in subset), len(subset))
        return out

    return {
        "hit@3": count(answerable, lambda r: r["rank"] is not None),
        "grounded": count(answerable, lambda r: r["passed"]),
        "false_answer": count(unanswerable, lambda r: not r["passed"]),
        "probes": count([{**p, "lang": "-"} for p in results["retrieval"]], lambda r: r["passed"]),
    }


def passed(results):
    return all(r["passed"] for r in results["answers"]) and all(r["passed"] for r in results["retrieval"])


def one_line(text):
    return re.sub(r"\s+", " ", text).strip()
