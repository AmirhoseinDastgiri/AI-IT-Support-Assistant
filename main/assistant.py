"""One shared entry point, handle_message, that routes each message to exactly
one path per turn:

- rag:      documentation questions (answer_question.py RAG path)
- ticket:   status of an existing ticket (lookup_ticket_status)
- priority: classify an incident or request (classify_ticket_priority)
- sla:      first-response deadline (calculate_sla_deadline, or
            calculate_sla_deadline_for_ticket for a saved TKT- ticket ID)

The RAG pipeline and the tools are reused as they are. Each tool path binds
only its own tools and uses the tools' existing system prompts. If a tool
input is missing, the model asks for it; there is no fallback to RAG.
handle_message is single-turn (no chat memory): when the SLA tool is not
called (incomplete request, or a message that is only a date and time), the
answer asks for priority, creation date and time together in one message.
No UI.
"""

import json
import sys
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from main import priority_tool
from main import sla_tool
from tickets import ticket_sla_tool
from tickets import ticket_tool
from main.answer_question import ANSWER_PROMPT, CHAT_ANSWER_PROMPT, format_context, retrieve, source_label, split_sources
from main.search_chunks import OPENROUTER_BASE_URL, REWRITE_TAG, build_rewriter, open_index, read_setting, rewrite

MAX_TOOL_ROUNDS = 3

ROUTER_PROMPT = (
    "You route messages for a German IT support assistant. Choose exactly one path:\n"
    "- rag: a question about IT policies, procedures, rules or documentation "
    "(for example who requests access, how something works, what a rule says). "
    "This includes questions whether something is allowed, possible or available "
    "at a given date or time (for example whether files can be edited, a service "
    "is reachable or an office is open at that time). "
    "Also choose rag when the user asks for troubleshooting steps or self-help "
    "(what to check, what to do, how to fix it), even if the message describes "
    "an incident or a problem (for example: my keyboard does not work, what should I do?).\n"
    "- ticket: a question about the current status of an existing ticket, "
    "usually with or about a ticket ID.\n"
    "- priority: the user reports a new incident or request (a problem description) "
    "without asking what to check or do, or asks which priority a problem or request "
    "should get. An explicit priority question stays priority even if it names a problem.\n"
    "- sla: the user asks by when the first response to a ticket is due, or for a "
    "response deadline, even if the needed details are missing. Also choose sla when "
    "the message is only a date and/or time with no question or request "
    "(for example a creation time sent on its own). A date or time inside any other "
    "question does not make it an sla request: choose sla only when the user asks "
    "about a ticket's response deadline.\n"
    "Route by what the user wants, not by which details are present."
)

SLA_CLARIFICATION = (
    "Bitte sende deine SLA-Anfrage vollständig in einer Nachricht: die Priorität "
    "des Tickets (P1 bis P4), das Erstellungsdatum und die Uhrzeit, zum Beispiel: "
    "„Mein P2-Ticket wurde am TT.MM.JJJJ um HH:MM Uhr Berliner Zeit erstellt. "
    "Bis wann muss die erste Antwort kommen?“"
)

MISSING_INPUT_RULE = (
    "Zusatzregel: Wenn eine Angabe fehlt, die das Tool braucht, rufe das Tool "
    "nicht auf, erfinde nichts und stelle genau eine Rückfrage nach der "
    "fehlenden Angabe."
)

TOOL_PATHS = {  # path: (tools bound on that path, system prompt)
    "ticket": ([ticket_tool.lookup_ticket_status], ticket_tool.SYSTEM_PROMPT),
    "priority": ([priority_tool.classify_ticket_priority_tool], priority_tool.SYSTEM_PROMPT),
    "sla": (
        [sla_tool.calculate_sla_deadline, ticket_sla_tool.calculate_sla_deadline_for_ticket],
        sla_tool.SYSTEM_PROMPT + "\n" + ticket_sla_tool.SYSTEM_PROMPT_ADDITION,
    ),
}


class Route(BaseModel):
    """The single path that should handle the user's message."""

    path: Literal["rag", "ticket", "priority", "sla"] = Field(description="The chosen path.")


class Assistant:
    def __init__(self, collection=None, callbacks=None):
        """callbacks (optional): LangChain handlers for every model call of this
        assistant (router, tool rounds, answer, and the query rewrite, tagged
        REWRITE_TAG); used by the employee app's AI usage log."""
        self.api_key = read_setting("OPENROUTER_API_KEY")
        self.chat_model = read_setting("OPENROUTER_CHAT_MODEL")
        self.callbacks = list(callbacks or [])
        self.llm = ChatOpenAI(
            model=self.chat_model, api_key=self.api_key, base_url=OPENROUTER_BASE_URL, temperature=0,
            callbacks=self.callbacks or None,
        )
        self.router = self.llm.with_structured_output(Route, method="function_calling")
        self._collection = collection  # None: open the active index on first RAG use
        self._rewriter = None
        self._answer_chain = None
        self._chat_chain = None

    def route(self, message):
        return self.router.invoke([SystemMessage(ROUTER_PROMPT), HumanMessage(message)]).path

    def _rag_parts(self):
        if self._answer_chain is None:
            if self._collection is None:
                self._collection = open_index(self.api_key)
            self._rewriter = build_rewriter(self.api_key, self.chat_model).with_config(
                tags=[REWRITE_TAG], callbacks=self.callbacks or None)
            self._answer_chain = ANSWER_PROMPT | self.llm | StrOutputParser()
        return self._collection, self._rewriter, self._answer_chain

    def _chat_answer_chain(self):
        """Answer chain for text chat: ANSWER_PROMPT plus the same-device/app/problem rule."""
        if self._chat_chain is None:
            self._chat_chain = CHAT_ANSWER_PROMPT | self.llm | StrOutputParser()
        return self._chat_chain

    def run_rag(self, message, question=None):
        """RAG answer for message. question (optional) replaces message for the answer
        step only; the rewrite and retrieval always use message. Normal chat passes no
        question and is answered with CHAT_ANSWER_PROMPT (only sources about the same
        device or app and the same problem count, otherwise the no-answer sentence); the
        screenshot and voice searches pass their own quoted question to ANSWER_PROMPT."""
        collection, rewriter, answer_chain = self._rag_parts()
        search_query = rewrite(rewriter, message)
        hits = retrieve(collection, search_query, self.api_key)
        if question is None:
            answer_chain, answer_input = self._chat_answer_chain(), message
        else:
            answer_input = question
        raw_answer = answer_chain.invoke({"question": answer_input, "context": format_context(hits)})
        answer, cited = split_sources(raw_answer, len(hits))
        return {
            "answer": answer,
            "search_query": search_query,
            "sources": [source_label(hits[index - 1]["metadata"]) for index in cited],
            "retrieved": [source_label(hit["metadata"]) for hit in hits],  # top-k, for evaluation
        }

    def run_tool(self, path, message):
        tools, system_prompt = TOOL_PATHS[path]
        available = {selected.name: selected for selected in tools}
        llm_with_tool = self.llm.bind_tools(tools)
        messages = [SystemMessage(system_prompt + "\n" + MISSING_INPUT_RULE), HumanMessage(message)]
        calls = []
        for _ in range(MAX_TOOL_ROUNDS):
            reply = llm_with_tool.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return {"answer": reply.content, "tool_calls": calls}
            for call in reply.tool_calls:
                if call["name"] in available:
                    output = available[call["name"]].invoke(call["args"])
                else:
                    output = json.dumps({"error": f"tool {call['name']} is not available on this path"})
                calls.append({"name": call["name"], "args": call["args"], "result": output})
                messages.append(ToolMessage(content=output, tool_call_id=call["id"]))
        return {"answer": "(no final answer after the maximum number of tool rounds)", "tool_calls": calls}

    def handle_message(self, message):
        path = self.route(message)
        if path == "rag":
            return {"path": path, **self.run_rag(message)}
        result = {"path": path, **self.run_tool(path, message)}
        if path == "sla" and not result["tool_calls"]:
            # Single-turn: an incomplete SLA request (or a bare date/time) gets one
            # question asking for the whole request, not just the missing piece.
            result["answer"] = SLA_CLARIFICATION
        return result


TEST_MESSAGES = [
    ("Teamwechsel docs", "Ich wechsle intern das Team.\nWer stellt den Antrag für meine neuen Zugänge?"),
    ("TEST-1001 status", ticket_tool.QUESTIONS[0]),
    ("Printer incident", priority_tool.GERMAN_TEST_MESSAGE),
    (
        "SLA with creation time",
        "Mein P2-Ticket wurde am 18.12.2026 um 17:00 Uhr Berliner Zeit erstellt.\n"
        "Bis wann muss die erste Antwort kommen?",
    ),
    ("SLA without creation time", "Mein P2-Ticket wurde erstellt.\nBis wann muss die erste Antwort kommen?"),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    assistant = Assistant()
    print(f"Chat model: {assistant.chat_model}")
    for number, (label, message) in enumerate(TEST_MESSAGES, start=1):
        result = assistant.handle_message(message)
        print(f"\n{'=' * 70}\nCase {number}: {label}")
        print(f"Message: {' '.join(message.split())}")
        print(f"Path:    {result['path']}")
        if result["path"] == "rag":
            print(f"Search query (rewritten): {result['search_query']}")
        for call in result.get("tool_calls", []):
            print(f"Tool:      {call['name']}")
            print(f"Arguments: {json.dumps(call['args'], ensure_ascii=False)}")
            print(f"Result:    {call['result']}")
        print(f"\nAnswer:\n{result['answer']}")
        if result["path"] == "rag":
            print("\nSources:")
            for source in result["sources"] or ["(none cited)"]:
                print(f"  - {source}")


if __name__ == "__main__":
    main()
