"""classify_ticket_priority: a LangChain tool that applies the synthetic
ticket priority policy in data/metadata/ticket_priority_policy.json.

The policy file is the source of truth: allowed values, override rules, the
incident matrix and the rule sources are all read from it. Order: validate the
facts, check for conflicts, apply override_rules in file order, then the
incident_matrix. Missing facts produce needs_clarification, never a guess.
No SLA logic. The RAG path and the ticket lookup tool are not touched.

Reading of "missing" (from the policy's own wording):
- case_type, and for incidents impact and urgency, are required facts.
- The boolean flags are "true only if the message describes" the situation,
  so a flag left empty means "not reported" and its rule does not fire.
- A flag that is true but whose rule also needs a fact that is missing
  (e.g. case_type) is ambiguous: the missing fact is asked for, not assumed.
"""

import json
import sys
from pathlib import Path
from typing import Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from pydantic import Field, create_model

from main.search_chunks import OPENROUTER_BASE_URL, read_setting

POLICY_FILE = Path(__file__).resolve().parents[1] / "data" / "metadata" / "ticket_priority_policy.json"
POLICY = json.loads(POLICY_FILE.read_text(encoding="utf-8"))
INPUTS = POLICY["inputs"]
ENUM_FIELDS = [name for name, spec in INPUTS.items() if "allowed" in spec]
FLAG_FIELDS = [name for name, spec in INPUTS.items() if spec.get("type") == "boolean_or_null"]

GERMAN_TEST_MESSAGE = (
    "Hallo, bei mehreren Kollegen in unserem Team druckt der Drucker im 2. Stock "
    "seit heute nur leere Seiten. Wir können solange den Drucker im 3. Stock "
    "benutzen, es ist also nicht dringend."
)
MAX_TOOL_ROUNDS = 3


def result(status, priority=None, rule_id=None, source=None, missing_fields=None, conflicts=None):
    out = {
        "status": status,
        "priority": priority,
        "rule_id": rule_id,
        "source": source,
        "missing_fields": missing_fields or [],
    }
    if conflicts:
        out["conflicts"] = conflicts
    return out


def needs_clarification(missing_fields=None, conflicts=None):
    return result(POLICY["fallback"]["status"], missing_fields=missing_fields, conflicts=conflicts)


def find_conflicts(facts):
    conflicts = []
    if facts.get("case_type") == "general_request":
        for flag in FLAG_FIELDS:
            if facts.get(flag) is True:
                conflicts.append(f"case_type=general_request (no reported disruption) but {flag}=true")
    if facts.get("impact") == "single_user" and facts.get("serious_multi_user_disruption") is True:
        conflicts.append("impact=single_user but serious_multi_user_disruption=true")
    return conflicts


def classify(facts):
    facts = {key: value for key, value in facts.items() if value is not None}

    invalid = [
        f"{name}={facts[name]!r} (allowed: {', '.join(INPUTS[name]['allowed'])})"
        for name in ENUM_FIELDS
        if name in facts and facts[name] not in INPUTS[name]["allowed"]
    ]
    invalid += [f"{name}={facts[name]!r} (must be true, false or empty)" for name in FLAG_FIELDS
                if name in facts and not isinstance(facts[name], bool)]
    if invalid:
        return needs_clarification(conflicts=invalid)

    conflicts = find_conflicts(facts)
    if conflicts:
        return needs_clarification(conflicts=conflicts)

    for rule in POLICY["override_rules"]:
        unknown, failed = [], False
        for name, expected in rule["match"].items():
            if name not in facts:
                if name in FLAG_FIELDS:
                    failed = True  # flag not reported: the rule does not fire
                    break
                unknown.append(name)
            elif facts[name] != expected:
                failed = True
                break
        if failed:
            continue
        if unknown:
            return needs_clarification(missing_fields=unknown)
        return result("classified", rule["priority"], rule["id"], rule["source"])

    if facts.get("case_type") != "incident":
        return needs_clarification(missing_fields=["case_type"])

    matrix = POLICY["incident_matrix"]
    missing = [name for name in ("impact", "urgency") if name not in facts]
    if missing:
        return needs_clarification(missing_fields=missing)
    priority = matrix["rows"][facts["impact"]][facts["urgency"]]
    return result("classified", priority, matrix["rule_id"], matrix["source"])


def build_args_schema():
    fields = {}
    for name, spec in INPUTS.items():
        if "allowed" in spec:
            kind = Optional[Literal[tuple(spec["allowed"])]]
        else:
            kind = Optional[bool]
        fields[name] = (kind, Field(default=None, description=spec["description"]))
    return create_model("ClassifyTicketPriorityInput", **fields)


def classify_ticket_priority(**facts):
    return json.dumps(classify(facts), ensure_ascii=False)


classify_ticket_priority_tool = StructuredTool.from_function(
    func=classify_ticket_priority,
    name="classify_ticket_priority",
    description=(
        "Classify an IT support ticket's priority (P1-P4) with the Rheinbridge "
        "priority policy. Pass only facts stated in the user's message; leave "
        "anything not stated empty (null). Returns JSON with status "
        "(classified or needs_clarification), priority, rule_id, source, "
        "missing_fields and, if the facts conflict, conflicts."
    ),
    args_schema=build_args_schema(),
)

SYSTEM_PROMPT = (
    "Du bist ein IT-Support-Assistent. Antworte immer auf Deutsch.\n"
    "Um die Priorität eines Tickets zu bestimmen, rufe das Tool "
    "classify_ticket_priority auf. Übergib nur Fakten, die in der Nachricht "
    "ausdrücklich stehen; lass alles andere leer (null). Rate nichts.\n"
    "Nenne die Priorität, die Regel-ID und die Quelle genau so, wie das Tool sie "
    "liefert. Wenn das Tool needs_clarification zurückgibt, nenne keine "
    "Priorität, sondern stelle genau eine gezielte Rückfrage zu den fehlenden "
    "oder widersprüchlichen Angaben.\n"
    "Nenne keine Reaktionszeiten oder SLA-Fristen."
)


def run_policy_examples():
    print(f"Policy: {POLICY['policy_id']} v{POLICY['version']} ({POLICY_FILE.name})")
    passed = 0
    for number, example in enumerate(POLICY["examples"], start=1):
        got = classify(example["input"])
        expected_priority = example["expected_priority"]
        expected_status = example.get("expected_status", "classified")
        ok = got["priority"] == expected_priority and got["status"] == expected_status
        passed += ok
        print(f"\nCase {number}: {json.dumps(example['input'])}")
        print(f"  Expected: {expected_status}, priority {expected_priority}")
        print(f"  Got:      {got['status']}, priority {got['priority']}, rule {got['rule_id']}, "
              f"source {got['source']}, missing {got['missing_fields']}")
        print(f"  {'PASS' if ok else 'FAIL'}")
    print(f"\n{passed}/{len(POLICY['examples'])} policy cases passed")
    return passed == len(POLICY["examples"])


def run_german_tool_call():
    api_key = read_setting("OPENROUTER_API_KEY")
    chat_model = read_setting("OPENROUTER_CHAT_MODEL")
    llm = ChatOpenAI(model=chat_model, api_key=api_key, base_url=OPENROUTER_BASE_URL, temperature=0)
    llm_with_tools = llm.bind_tools([classify_ticket_priority_tool])
    tools = {classify_ticket_priority_tool.name: classify_ticket_priority_tool}

    print(f"\n{'=' * 70}\nEnd-to-end tool call (chat model: {chat_model})")
    print(f"User message: {GERMAN_TEST_MESSAGE}")
    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(GERMAN_TEST_MESSAGE)]
    for _ in range(MAX_TOOL_ROUNDS):
        reply = llm_with_tools.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            print(f"\nAnswer:\n{reply.content}")
            return
        for call in reply.tool_calls:
            print(f"\nTool:      {call['name']}")
            print(f"Arguments: {json.dumps(call['args'], ensure_ascii=False)}")
            selected = tools.get(call["name"])
            output = selected.invoke(call["args"]) if selected else json.dumps({"error": f"unknown tool {call['name']}"})
            print(f"Result:    {output}")
            messages.append(ToolMessage(content=output, tool_call_id=call["id"]))
    print("\n(no final answer after the maximum number of tool rounds)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    if not run_policy_examples():
        sys.exit("policy cases failed; skipping the tool call")
    run_german_tool_call()


if __name__ == "__main__":
    main()
