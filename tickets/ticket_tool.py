"""One read-only LangChain tool, lookup_ticket_status, bound to the configured
OpenRouter chat model. TEST- IDs come from test_data/test_tickets.json, which
holds two synthetic test records; TKT- IDs come from the local SQLite store
(ticket_store.py, storage/tickets.db). Any other ID is not found. No real
ticket system is contacted.

The test asks German ticket-status questions and lets the model decide to call
the tool and extract the ticket ID itself. The RAG path is not touched.
"""

import json
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from main.search_chunks import OPENROUTER_BASE_URL, read_setting
from tickets.ticket_store import ID_PREFIX, PRIORITY_PENDING, TicketStore, configured_db

TICKETS_FILE = Path(__file__).resolve().parents[1] / "test_data" / "test_tickets.json"
FIXTURE_PREFIX = "TEST-"  # IDs answered from TICKETS_FILE
TICKET_DB = configured_db()  # SQLite store for TKT- IDs ($IT_SUPPORT_TICKET_DB); tests patch it
QUESTIONS = [
    "Wie ist der aktuelle Status von meinem Ticket TEST-1001?",
    "Kannst du mir sagen, was mit Ticket TEST-9999 los ist? Wie ist der Stand?",
]
MAX_TOOL_ROUNDS = 3

SYSTEM_PROMPT = (
    "Du bist ein IT-Support-Assistent. Antworte immer auf Deutsch.\n"
    "Für Fragen zum Status eines Tickets rufe das Tool lookup_ticket_status mit "
    "der Ticket-ID aus der Frage auf.\n"
    "Nenne nur Angaben, die das Tool zurückgibt. Wenn das Tool kein Ticket "
    "findet, sage klar, dass zu dieser Ticket-ID kein Ticket gefunden wurde, "
    "und erfinde keinen Status.\n"
    "Liefert das Tool \"priority_status\": \"pending_review\", ist die Priorität noch "
    "nicht festgelegt und wird von der IT geprüft: sage das, nenne keine Priorität "
    "und keine Frist."
)


def load_tickets():
    data = json.loads(TICKETS_FILE.read_text(encoding="utf-8"))
    return {t["ticket_id"].upper(): t for t in data["tickets"]}


TICKETS = load_tickets()


PENDING_NOTE = ("Priority pending IT review: no priority is set yet, so there is "
                "no SLA deadline until IT sets one.")


def find_stored_ticket(ticket_id):
    """A TKT- ticket from the SQLite store, or None. Never creates the database:
    if TICKET_DB does not exist yet, no TKT- ticket exists. A ticket whose
    priority is pending IT review has priority None, plus priority_status
    "pending_review" and a note; tickets with P1 to P4 keep the same four keys."""
    if not Path(TICKET_DB).is_file():
        return None
    with TicketStore(TICKET_DB) as store:
        ticket = store.get_ticket(ticket_id)
    if ticket is None:
        return None
    record = {key: ticket[key] for key in ("ticket_id", "status", "priority", "created_at")}
    if ticket["priority_status"] == PRIORITY_PENDING:
        record.update(priority_status=PRIORITY_PENDING, note=PENDING_NOTE)
    return record


@tool
def lookup_ticket_status(ticket_id: str) -> str:
    """Look up the current status of an IT support ticket by its ticket ID
    (for example TKT-000001 or TEST-1001). Read-only. Returns JSON; "found" is
    false when no ticket with this ID exists or the ID is invalid."""
    normalized = (ticket_id or "").strip().upper()
    if normalized.startswith(ID_PREFIX):
        record = find_stored_ticket(normalized)  # stored status, priority, created_at
    elif normalized.startswith(FIXTURE_PREFIX):
        record = TICKETS.get(normalized)  # synthetic JSON fixture, unchanged
    else:
        record = None
    if record is None:
        return json.dumps({"found": False, "ticket_id": ticket_id}, ensure_ascii=False)
    return json.dumps({"found": True, **record}, ensure_ascii=False)


TOOLS = {lookup_ticket_status.name: lookup_ticket_status}


def ask(llm_with_tools, question):
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]
    for _ in range(MAX_TOOL_ROUNDS):
        reply = llm_with_tools.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            print(f"Tool:      {call['name']}")
            print(f"Arguments: {json.dumps(call['args'], ensure_ascii=False)}")
            selected = TOOLS.get(call["name"])
            if selected is None:
                result = json.dumps({"error": f"unknown tool {call['name']}"})
            else:
                result = selected.invoke(call["args"])
            print(f"Result:    {result}")
            messages.append(ToolMessage(content=result, tool_call_id=call["id"]))
    return "(no final answer after the maximum number of tool rounds)"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    api_key = read_setting("OPENROUTER_API_KEY")
    chat_model = read_setting("OPENROUTER_CHAT_MODEL")
    llm = ChatOpenAI(model=chat_model, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0)
    llm_with_tools = llm.bind_tools([lookup_ticket_status])

    print(f"Chat model: {chat_model}")
    print(f"Ticket data: {TICKETS_FILE.name} (synthetic test records: {', '.join(TICKETS)})")
    for number, question in enumerate(QUESTIONS, start=1):
        print(f"\n{'=' * 70}\nQuestion {number}: {question}")
        answer = ask(llm_with_tools, question)
        print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    main()
