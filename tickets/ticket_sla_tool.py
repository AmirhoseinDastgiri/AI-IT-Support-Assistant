"""calculate_sla_deadline_for_ticket: the first-response deadline for a saved
TKT- ticket, from its ID alone.

The stored priority and created_at come from the SQLite ticket store (the same
file lookup_ticket_status reads, ticket_tool.TICKET_DB). The deadline itself is
calculated by the existing, unchanged calculate_sla_deadline tool (sla_tool.py,
sla.first_response_due). Read-only: the database is never created or changed.
For a ticket whose priority is pending IT review nothing is calculated: the
result has "deadline": null until IT sets the priority.
"""

import json

from langchain_core.tools import tool

from tickets import ticket_tool
from main.sla_tool import calculate_sla_deadline
from tickets.ticket_store import ID_PREFIX, PRIORITY_PENDING


@tool
def calculate_sla_deadline_for_ticket(ticket_id: str) -> str:
    """Calculate the first-response due time for a saved ticket from its ticket
    ID (for example TKT-000001). The stored priority and creation time are used,
    so the user does not need to state them. Returns JSON; "found" is false when
    no saved ticket has this ID."""
    normalized = (ticket_id or "").strip().upper()
    ticket = ticket_tool.find_stored_ticket(normalized) if normalized.startswith(ID_PREFIX) else None
    if ticket is None:
        return json.dumps({"found": False, "ticket_id": ticket_id}, ensure_ascii=False)
    if ticket.get("priority_status") == PRIORITY_PENDING:
        return json.dumps({
            "found": True, "ticket_id": ticket["ticket_id"], "priority": None,
            "priority_status": PRIORITY_PENDING, "created_at": ticket["created_at"],
            "deadline": None, "note": ticket_tool.PENDING_NOTE,
        }, ensure_ascii=False)
    result = json.loads(calculate_sla_deadline.invoke(
        {"priority": ticket["priority"], "created_at": ticket["created_at"]}
    ))
    return json.dumps({"found": True, "ticket_id": ticket["ticket_id"], **result}, ensure_ascii=False)


SYSTEM_PROMPT_ADDITION = (
    "Gespeicherte Tickets: Nennt die Nachricht eine Ticket-ID, die mit TKT- beginnt "
    "(zum Beispiel TKT-000001), und fragt nach der Frist für die erste Antwort, rufe "
    "calculate_sla_deadline_for_ticket mit genau dieser ID auf. Priorität und "
    "Erstellungszeitpunkt kommen dann aus dem gespeicherten Ticket; frage nicht danach. "
    "Liefert das Tool \"found\": false, sage klar, dass zu dieser Ticket-ID kein Ticket "
    "gefunden wurde, und nenne keine Frist. Liefert es \"priority_status\": "
    "\"pending_review\", ist die Priorität noch nicht festgelegt und wird von der IT "
    "geprüft: sage das, nenne keine Frist und kein Datum, und rufe "
    "calculate_sla_deadline nicht mit einer angenommenen Priorität auf."
)
