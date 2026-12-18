"""Readable cards for the tool results in the employee chat (English / Deutsch).

The employee never sees a tool's raw arguments or JSON result. cards() turns the
tool calls of one reply into cards that show only what the tools returned:

- Ticket (lookup_ticket_status, calculate_sla_deadline_for_ticket; one card per ticket ID):
  ID, status, priority, last update and first-response SLA. A value the tools did not
  return is shown as "not recorded" / "not available", never guessed. The first-response
  SLA comes from the SLA tool's result or, when the ticket's stored priority and creation
  time are both known, from the same calculate_sla_deadline tool the IT page uses. A
  ticket whose priority is pending IT review has no SLA deadline yet, and says so.
- First-response deadline (calculate_sla_deadline with a stated priority and time).
- Priority (classify_ticket_priority): the priority, or which details are still needed.

For a successful ticket-status or SLA reply the cards are the whole answer: the employee app
hides the model's sentence, which only repeats them (card_is_the_answer). The raw calls stay
available as diagnostics behind the IT sign-in (employee_app.py).
Pure functions: no Streamlit, no model, no writes.
"""

import json
from dataclasses import dataclass, field
from datetime import date, datetime

from main.sla_tool import calculate_sla_deadline
from tickets.ticket_store import PRIORITY_PENDING

TICKET_TOOLS = ("lookup_ticket_status", "calculate_sla_deadline_for_ticket")
SLA_TOOL = "calculate_sla_deadline"
PRIORITY_TOOL = "classify_ticket_priority"

WEEKDAYS = {"en": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
            "de": ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]}
MONTHS_EN = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

TEXT = {
    "ticket": {"en": "Ticket {ticket_id}", "de": "Ticket {ticket_id}"},
    "not_found": {"en": "No ticket was found with the ID {ticket_id}.",
                  "de": "Zur ID {ticket_id} wurde kein Ticket gefunden."},
    "id": {"en": "Ticket ID", "de": "Ticket-ID"},
    "status": {"en": "Status", "de": "Status"},
    "priority": {"en": "Priority", "de": "Priorität"},
    "last_update": {"en": "Last update", "de": "Letzte Änderung"},
    "created": {"en": "Created", "de": "Erstellt"},
    "first_response": {"en": "First response due", "de": "Erste Antwort fällig"},
    "not_recorded": {"en": "Not recorded", "de": "Nicht erfasst"},
    "not_available": {"en": "Not available", "de": "Nicht verfügbar"},
    "pending_priority": {"en": "Pending IT review", "de": "Wird von der IT geprüft"},
    "pending_sla": {"en": "None yet: IT sets the priority first", "de": "Noch keine: Zuerst legt die IT die Priorität fest"},
    "status_open": {"en": "Open", "de": "Offen"},
    "sla_title": {"en": "First-response deadline", "de": "Frist für die erste Antwort"},
    "sla_error": {"en": "The deadline could not be calculated from these details.",
                  "de": "Aus diesen Angaben ließ sich keine Frist berechnen."},
    "priority_title": {"en": "Ticket priority", "de": "Ticket-Priorität"},
    "needs": {"en": "Still needed", "de": "Noch benötigt"},
    "conflicting": {"en": "Some details contradict each other.", "de": "Einige Angaben widersprechen sich."},
    "berlin": {"en": "Berlin time", "de": "Berliner Zeit"},
    "unreadable": {"en": "This result could not be shown.", "de": "Dieses Ergebnis kann nicht angezeigt werden."},
}
PRIORITY_FIELDS = {
    "case_type": {"en": "kind of request", "de": "Art der Anfrage"},
    "impact": {"en": "who is affected", "de": "wer betroffen ist"},
    "urgency": {"en": "how much it disrupts work", "de": "wie stark die Arbeit gestört ist"},
    "suspected_active_compromise": {"en": "a suspected security attack", "de": "Verdacht auf einen Angriff"},
    "critical_service_outage_no_workaround": {"en": "a critical service down with no workaround",
                                              "de": "ein kritischer Dienst ohne Ausweichmöglichkeit ausgefallen"},
    "serious_multi_user_disruption": {"en": "serious disruption for several people",
                                      "de": "starke Störung für mehrere Personen"},
    "critical_business_task_blocked": {"en": "a blocked critical business task",
                                       "de": "eine blockierte kritische Geschäftsaufgabe"},
}
STATUSES = {"open": "status_open"}


@dataclass
class Card:
    kind: str  # "ticket", "not_found", "sla", "priority", "unreadable"
    title: str
    rows: list = field(default_factory=list)  # (label, value) pairs, all plain text
    note: str = ""


def t(key: str, lang: str, **values) -> str:
    return TEXT[key][lang].format(**values)


def when(value, lang: str) -> str | None:
    """An ISO time or date as readable text, or None if it is not one (then nothing is shown as a time)."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        if len(value.strip()) == 10:
            day = date.fromisoformat(value.strip())
            return f"{day.day} {MONTHS_EN[day.month - 1]} {day.year}" if lang == "en" else day.strftime("%d.%m.%Y")
        moment = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    weekday = WEEKDAYS[lang][moment.weekday()]
    if lang == "en":
        return f"{weekday}, {moment.day} {MONTHS_EN[moment.month - 1]} {moment.year}, {moment:%H:%M} ({t('berlin', lang)})"
    return f"{weekday}, {moment:%d.%m.%Y}, {moment:%H:%M} Uhr ({t('berlin', lang)})"


def parse(call: dict) -> dict | None:
    try:
        result = json.loads(call.get("result"))
    except (TypeError, ValueError):
        return None
    return result if isinstance(result, dict) else None


def _derived_sla(priority, created_at) -> dict | None:
    """The first-response deadline from a stored priority and creation time (both required)."""
    if priority not in ("P1", "P2", "P3", "P4") or not isinstance(created_at, str):
        return None
    result = json.loads(calculate_sla_deadline.invoke({"priority": priority, "created_at": created_at}))
    return None if "error" in result else result


def _ticket_cards(calls: list[dict], lang: str) -> list[Card]:
    tickets, order, missing = {}, [], {}
    for call in calls:
        result = parse(call)
        if result is None:
            continue
        ticket_id = str(result.get("ticket_id") or "").strip()
        if result.get("found") is not True:
            missing.setdefault(ticket_id.upper(), ticket_id)
            continue
        key = ticket_id.upper()
        if key not in tickets:
            tickets[key] = {}
            order.append(key)
        merged = tickets[key]
        for name, value in result.items():
            if value is not None and name not in merged:
                merged[name] = value
        if result.get("priority_status") == PRIORITY_PENDING:
            merged["priority_status"] = PRIORITY_PENDING
    cards = []
    for key in order:
        data = tickets[key]
        pending = data.get("priority_status") == PRIORITY_PENDING
        status = data.get("status")
        status_text = t(STATUSES[status], lang) if status in STATUSES else (str(status) if status else None)
        priority = t("pending_priority", lang) if pending else data.get("priority")
        sla = None if pending else (data if data.get("due_at") else _derived_sla(data.get("priority"),
                                                                                 data.get("created_at")))
        if pending:
            due = t("pending_sla", lang)
        else:
            due = when(sla.get("due_at"), lang) if sla else None
        rows = [(t("id", lang), data["ticket_id"]),
                (t("status", lang), status_text or t("not_recorded", lang)),
                (t("priority", lang), priority or t("not_recorded", lang)),
                (t("last_update", lang), when(data.get("last_update"), lang) or t("not_recorded", lang)),
                (t("first_response", lang), due or t("not_available", lang))]
        created = when(data.get("created_at"), lang)
        if created:
            rows.insert(3, (t("created", lang), created))
        cards.append(Card("ticket", t("ticket", lang, ticket_id=data["ticket_id"]), rows))
    for key, ticket_id in missing.items():
        if key not in tickets:
            cards.append(Card("not_found", t("ticket", lang, ticket_id=ticket_id or "?"),
                              note=t("not_found", lang, ticket_id=ticket_id or "?")))
    return cards


def _sla_card(call: dict, lang: str) -> Card:
    result = parse(call)
    if result is None or "error" in result or not result.get("due_at"):
        return Card("sla", t("sla_title", lang), note=t("sla_error", lang))
    rows = [(t("priority", lang), result.get("priority") or t("not_recorded", lang))]
    created = when(result.get("created_at"), lang)
    if created:
        rows.append((t("created", lang), created))
    rows.append((t("first_response", lang), when(result["due_at"], lang) or t("not_available", lang)))
    return Card("sla", t("sla_title", lang), rows)


def _priority_card(call: dict, lang: str) -> Card:
    result = parse(call)
    if result is None:
        return Card("unreadable", t("priority_title", lang), note=t("unreadable", lang))
    if result.get("priority"):
        return Card("priority", t("priority_title", lang), [(t("priority", lang), result["priority"])])
    needed = [PRIORITY_FIELDS.get(name, {}).get(lang, name) for name in result.get("missing_fields") or []]
    rows = [(t("priority", lang), t("not_available", lang))]
    if needed:
        rows.append((t("needs", lang), ", ".join(needed)))
    return Card("priority", t("priority_title", lang), rows,
                note=t("conflicting", lang) if result.get("conflicts") else "")


CARD_ONLY_PATHS = ("ticket", "sla")  # ticket status and SLA replies; never RAG or priority


def card_is_the_answer(path: str, shown: list[Card]) -> bool:
    """True if the cards alone answer this reply, so the model's sentence above them is a duplicate:
    a ticket-status or SLA reply whose cards are all successful results (a found ticket, or a
    calculated deadline). A not-found ticket, an SLA error or a reply without cards (for example a
    clarification question) keeps the model's sentence."""
    return path in CARD_ONLY_PATHS and bool(shown) and all(
        card.kind == "ticket" or (card.kind == "sla" and bool(card.rows)) for card in shown)


def cards(tool_calls: list[dict], lang: str) -> list[Card]:
    """The employee's view of one reply's tool calls. Unknown tools show nothing."""
    ticket_calls = [call for call in tool_calls if call.get("name") in TICKET_TOOLS]
    out = _ticket_cards(ticket_calls, lang) if ticket_calls else []
    for call in tool_calls:
        if call.get("name") == SLA_TOOL:
            out.append(_sla_card(call, lang))
        elif call.get("name") == PRIORITY_TOOL:
            out.append(_priority_card(call, lang))
    return out
