"""calculate_sla_deadline: the existing first-response SLA function from sla.py
wrapped as a LangChain tool, plus a German test harness that binds only this
tool to the configured chat model.

The SLA calculation itself is unchanged. This demo uses an empty holiday list.
No RAG, no Streamlit.
"""

import json
import sys
from datetime import datetime
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from main.search_chunks import OPENROUTER_BASE_URL, read_setting
from main.sla import BERLIN, first_response_due

DEMO_HOLIDAYS = []  # empty for this demo
GERMAN_WEEKDAYS = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
MAX_TOOL_ROUNDS = 3

SYSTEM_PROMPT = (
    "Du bist ein IT-Support-Assistent. Antworte immer auf Deutsch.\n"
    "Für Fragen, bis wann die erste Antwort auf ein Ticket fällig ist, rufe das "
    "Tool calculate_sla_deadline auf.\n"
    "Das Tool braucht die Priorität (P1 bis P4) und den Erstellungszeitpunkt des "
    "Tickets. Übernimm beide nur, wenn sie ausdrücklich in der Nachricht stehen. "
    "Fehlt eines davon, rufe das Tool nicht auf, erfinde nichts und stelle genau "
    "eine Rückfrage nach der fehlenden Angabe.\n"
    "Nenne die Fälligkeit genau so, wie das Tool sie liefert (Wochentag, Datum, "
    "Uhrzeit, Berliner Zeit)."
)


@tool
def calculate_sla_deadline(
    priority: Literal["P1", "P2", "P3", "P4"],
    created_at: str,
) -> str:
    """Calculate the first-response due time for an IT support ticket.

    Args:
        priority: Ticket priority, P1 to P4, exactly as stated by the user.
        created_at: Ticket creation time as ISO 8601, e.g. 2026-12-18T17:00.
            Without a UTC offset it is read as Europe/Berlin local time.
            Only use a time the user actually stated.
    """
    try:
        created = datetime.fromisoformat(created_at)
    except ValueError:
        return json.dumps({"error": f"created_at is not a valid ISO 8601 time: {created_at!r}"})
    if created.tzinfo is None:
        created = created.replace(tzinfo=BERLIN)
    try:
        due = first_response_due(priority, created, DEMO_HOLIDAYS)
    except ValueError as err:
        return json.dumps({"error": str(err)})
    created_berlin = created.astimezone(BERLIN)
    return json.dumps(
        {
            "priority": priority,
            "created_at": created_berlin.isoformat(),
            "due_at": due.isoformat(),
            "due_weekday": GERMAN_WEEKDAYS[due.weekday()],
            "due_local": due.strftime("%d.%m.%Y %H:%M"),
            "timezone": "Europe/Berlin",
            "holidays_applied": DEMO_HOLIDAYS,
        },
        ensure_ascii=False,
    )


TOOLS = {calculate_sla_deadline.name: calculate_sla_deadline}


def ask(llm_with_tools, message):
    """Run the tool loop; return (final answer, list of tool results)."""
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(message)]
    results = []
    for _ in range(MAX_TOOL_ROUNDS):
        reply = llm_with_tools.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content, results
        for call in reply.tool_calls:
            print(f"Tool:      {call['name']}")
            print(f"Arguments: {json.dumps(call['args'], ensure_ascii=False)}")
            selected = TOOLS.get(call["name"])
            output = selected.invoke(call["args"]) if selected else json.dumps({"error": f"unknown tool {call['name']}"})
            print(f"Result:    {output}")
            results.append(json.loads(output))
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))
    return "(no final answer after the maximum number of tool rounds)", results


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    api_key = read_setting("OPENROUTER_API_KEY")
    chat_model = read_setting("OPENROUTER_CHAT_MODEL")
    llm = ChatOpenAI(model=chat_model, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0)
    llm_with_tools = llm.bind_tools([calculate_sla_deadline])
    print(f"Chat model: {chat_model}  (bound tools: {', '.join(TOOLS)})")

    expected_due = datetime(2026, 12, 21, 9, 0, tzinfo=BERLIN)
    tests = [
        (
            "With creation time",
            "Mein P2-Ticket wurde am 18.12.2026 um 17:00 Uhr Berliner Zeit erstellt.\n"
            "Bis wann muss die erste Antwort kommen?",
        ),
        (
            "Without creation time",
            "Mein P2-Ticket wurde erstellt.\nBis wann muss die erste Antwort kommen?",
        ),
    ]
    all_ok = True
    for number, (label, message) in enumerate(tests, start=1):
        print(f"\n{'=' * 70}\nTest {number}: {label}")
        print(f"Message: {' '.join(message.split())}\n")
        answer, results = ask(llm_with_tools, message)
        print(f"\nAnswer:\n{answer}\n")
        if number == 1:
            actual = datetime.fromisoformat(results[-1]["due_at"]) if results and "due_at" in results[-1] else None
            ok = actual == expected_due
            print(f"Expected due: {expected_due.strftime('%a %Y-%m-%d %H:%M')} Europe/Berlin")
            print(f"Actual due:   {actual.strftime('%a %Y-%m-%d %H:%M') if actual else '(no tool result)'}")
        else:
            ok = not results
            print("Expected: no tool call; the model asks for the creation time")
            print(f"Actual:   {'no tool call' if ok else f'{len(results)} tool call(s)'}")
        all_ok = all_ok and ok
        print("PASS" if ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
