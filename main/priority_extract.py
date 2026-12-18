"""Prototype: extract priority facts with a quote for each, as a separate
Pydantic input. Not used by the app; assigns no priority.

The schema is built from the policy's inputs (data/metadata/ticket_priority_policy.json):
case_type and urgency with their allowed values, the four override flags,
and impact as a list of statements (see below). Every fact has
- value:  an allowed value, or null when the message does not state it or
          states it in conflicting ways;
- status: "stated", "unknown" or "conflicting";
- quote:  the exact words of the message that state the value (required for
          "stated"); conflict_quotes: the exact contradicting words.
Validators enforce these combinations. After the model answers, every quote is
checked against the original message (verbatim after whitespace
normalization); a stated value whose quote is not found is set to null
("unverified"). The facts are never passed to priority_tool.classify.

Impact is not chosen by the model. It lists every explicit statement about who
is affected, each with an exact quote: kind "affected" (this scope is affected,
for example "only me" -> single_user, "all eight colleagues" -> multiple_users)
or "not_affected" (this scope is ruled out, for example "other departments are
not affected" -> business_wide) or "unknown" (the user says they do not know
who else is affected; no scope). Python then resolves impact from the verified statements only
(resolve_impact): no "affected" claim -> unknown; two different "affected"
scopes, or an affected scope that is also ruled out -> conflicting (null);
otherwise that scope.

The critical-outage override (critical_service_outage_no_workaround) is not set
by the model either. It extracts three facts, each with an exact quote or null:
critical_service, complete_outage, no_viable_workaround. Python sets the flag
true only if all three quotes are found in the message (resolve_outage);
otherwise the flag stays null (unknown). Nothing here sets it to false.

    venv\\Scripts\\python.exe -m main.priority_extract [--outage-only] [PRIO-010 PRIO-012 PRIO-003]
"""

import json
import sys
from pathlib import Path
from typing import Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, ValidationError, create_model, model_validator

from main.search_chunks import OPENROUTER_BASE_URL, read_setting

ROOT = Path(__file__).resolve().parents[1]
POLICY = json.loads((ROOT / "data" / "metadata" / "ticket_priority_policy.json").read_text(encoding="utf-8"))
GOLD = ROOT / "data" / "evaluation" / "priority_gold_v1.json"
INPUTS = POLICY["inputs"]
CORE_FIELDS = [name for name, spec in INPUTS.items() if "allowed" in spec and name != "impact"]
SCOPES = tuple(INPUTS["impact"]["allowed"])
OUTAGE_FLAG = "critical_service_outage_no_workaround"
OUTAGE_PARTS = {
    "critical_service": "The message says the affected service is critical or business-critical (not just that it is "
                        "used or important to the user).",
    "complete_outage": "The message says the service is completely unavailable for its users (not slow, intermittent, "
                       "dropping now and then, or failing for one feature).",
    "no_viable_workaround": "The message says there is no other way to do the work (no workaround, no alternative).",
}
OVERRIDE_FIELDS = [name for name, spec in INPUTS.items() if spec.get("type") == "boolean_or_null" and name != OUTAGE_FLAG]
DEFAULT_CASES = ["PRIO-010", "PRIO-012", "PRIO-003"]

EXTRACT_PROMPT = (
    "You extract facts from one IT support message for a priority policy. You never assign a priority.\n"
    "For each field:\n"
    "- status \"stated\": the message states the value. Set value and copy the exact words from the message "
    "that state it into quote, character for character, in the message's language. Do not translate, "
    "shorten inside the words or paraphrase.\n"
    "- status \"unknown\": the message does not state it, or the user says they do not know. value and quote are null. "
    "Never infer a value from silence or from what is typical.\n"
    "- status \"conflicting\": the message states contradicting values. value is null; copy each contradicting "
    "passage exactly into conflict_quotes.\n"
    "Override flags are true only when the message describes that situation; false only when the message rules it "
    "out explicitly; otherwise unknown.\n"
    "Impact (who is affected): do not decide it. In impact_statements, list EVERY explicit statement about who or how "
    "many are affected, even if statements contradict each other, each with the exact words as quote:\n"
    "- kind \"affected\": the statement says this scope is affected: single_user (only the user or only their own "
    "device), multiple_users (several people, a team, a department), business_wide (the whole company or business).\n"
    "- kind \"not_affected\": the statement rules a scope out, for example 'other departments are not affected' "
    "rules out business_wide.\n"
    "- kind \"unknown\": the user says they do not know who else is affected; scope is null.\n"
    "Critical outage: do not decide it. For each of critical_service, complete_outage and no_viable_workaround, copy "
    "the exact words that state that fact into quote, or set quote to null if the message does not state it. "
    "Only quote words that say it directly; never infer it from how bad the problem sounds.\n"
    "Never add a statement that is not in the message."
)


def fact_model(name, value_type, description):
    class Fact(BaseModel):
        status: Literal["stated", "unknown", "conflicting"]
        value: Optional[value_type] = Field(default=None, description=description)
        quote: Optional[str] = Field(default=None, description="Exact words from the message that state the value.")
        conflict_quotes: list[str] = Field(default_factory=list,
                                           description="Exact contradicting passages, only when status is conflicting.")

        @model_validator(mode="after")
        def consistent(self):
            if self.status == "stated" and (self.value is None or not (self.quote or "").strip()):
                raise ValueError("a stated fact needs a value and a quote")
            if self.status != "stated" and self.value is not None:
                raise ValueError("an unknown or conflicting fact must have value null")
            if self.status == "conflicting" and len(self.conflict_quotes) < 2:
                raise ValueError("a conflicting fact needs at least two conflict quotes")
            return self

    Fact.__name__ = f"{''.join(part.title() for part in name.split('_'))}Fact"
    return Fact


class OutagePart(BaseModel):
    quote: Optional[str] = Field(default=None, description="Exact words that state this fact, or null.")


class ImpactStatement(BaseModel):
    kind: Literal["affected", "not_affected", "unknown"]
    scope: Optional[Literal[SCOPES]] = None
    quote: str = Field(min_length=1, description="Exact words from the message.")

    @model_validator(mode="after")
    def scope_matches_kind(self):
        if (self.kind == "unknown") != (self.scope is None):
            raise ValueError("affected/not_affected need a scope; unknown has none")
        return self


def build_model():
    fields = {
        "impact_statements": (list[ImpactStatement], Field(
            default_factory=list, description="Every explicit statement about who is affected; do not pick one.")),
    }
    for name, description in OUTAGE_PARTS.items():
        fields[name] = (Optional[OutagePart], Field(default=None, description=description + " Null if not stated."))
    for name in CORE_FIELDS:
        fields[name] = (fact_model(name, Literal[tuple(INPUTS[name]["allowed"])], INPUTS[name]["description"]), ...)
    for name in OVERRIDE_FIELDS:
        fields[name] = (fact_model(name, bool, INPUTS[name]["description"]), ...)
    return create_model("PriorityFacts", **fields)


PriorityFacts = build_model()


def norm(text):
    return " ".join((text or "").split())


def verify_quotes(message, facts):
    """Check every quote against the message; a stated value without a verbatim quote becomes null."""
    text = norm(message)
    checked, checks = {}, []
    for name, fact in facts.model_dump().items():
        if name.startswith("impact_") or name in OUTAGE_PARTS:
            continue
        quotes = ([fact["quote"]] if fact["quote"] else []) + fact["conflict_quotes"]
        found = {q: norm(q) in text for q in quotes}
        checks += [{"field": name, "quote": q, "in_message": ok} for q, ok in found.items()]
        if fact["status"] == "stated" and not found.get(fact["quote"], False):
            fact = {**fact, "status": "unverified", "value": None}
        checked[name] = fact
    return checked, checks


def resolve_impact(message, facts):
    """Impact from the verified statements only; the model never picks it."""
    text = norm(message)
    evidence = [{**st.model_dump(), "in_message": norm(st.quote) in text} for st in facts.impact_statements]
    unknown = [e for e in evidence if e["kind"] == "unknown"]
    verified = [e for e in evidence if e["in_message"]]
    affected = sorted({e["scope"] for e in verified if e["kind"] == "affected"}, key=SCOPES.index)
    excluded = sorted({e["scope"] for e in verified if e["kind"] == "not_affected"}, key=SCOPES.index)
    if not affected:
        status, value = "unknown", None
        reason = "no explicit statement of who is affected" + (" (the user says they do not know)" if any(
            u["in_message"] for u in unknown) else "")
    elif len(affected) > 1:
        status, value, reason = "conflicting", None, f"incompatible scope claims: {' vs '.join(affected)}"
    elif affected[0] in excluded:
        status, value, reason = "conflicting", None, f"{affected[0]} is both claimed and ruled out"
    else:
        status, value = "stated", affected[0]
        reason = f"all affected claims say {value}" + (f"; ruled out: {', '.join(excluded)}" if excluded else "")
    dropped = len(evidence) - len(verified)
    if dropped:
        reason += f"; {dropped} statement(s) ignored: quote not found in the message"
    return {"status": status, "value": value, "reason": reason, "statements": evidence}


def resolve_outage(message, facts):
    """The critical-outage flag from three quoted facts: true only if all three are supported, else null."""
    text = norm(message)
    parts = {}
    for name in OUTAGE_PARTS:
        part = getattr(facts, name)  # None (not stated) or OutagePart
        quote = part.quote if part is not None else None
        quote = quote if quote and quote.strip() else None
        parts[name] = {"quote": quote, "in_message": None if quote is None else norm(quote) in text,
                       "supported": quote is not None and norm(quote) in text}
    flag = True if all(p["supported"] for p in parts.values()) else None
    missing = [n for n, p in parts.items() if not p["supported"]]
    return {"parts": parts, "flag": flag,
            "reason": "all three facts supported" if flag else f"not supported: {', '.join(missing)}"}


def compact(checked):
    """Only the facts that are not plainly unknown, for printing."""
    return {name: {k: v for k, v in fact.items() if v not in (None, [])}
            for name, fact in checked.items() if fact["status"] != "unknown"}


def print_outage(outage):
    print("Critical-outage facts (model quotes, Python decides):")
    for name, part in outage["parts"].items():
        check = "no quote" if part["quote"] is None else ("OK" if part["in_message"] else "QUOTE NOT IN MESSAGE")
        quote = "null" if part["quote"] is None else f"\"{part['quote']}\""
        print(f"  {name:<21} {'supported    ' if part['supported'] else 'not supported'}  {quote}  ({check})")
    print(f"{OUTAGE_FLAG} = {json.dumps(outage['flag'])} ({outage['reason']})")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    outage_only = "--outage-only" in args
    ids = [a for a in args if a != "--outage-only"] or DEFAULT_CASES
    cases = {c["id"]: c for c in json.loads(GOLD.read_text(encoding="utf-8"))["cases"]}
    llm = ChatOpenAI(model=read_setting("OPENROUTER_CHAT_MODEL"), api_key=read_setting("OPENROUTER_API_KEY"),
                     base_url=OPENROUTER_BASE_URL, temperature=0)
    extractor = llm.with_structured_output(PriorityFacts, method="function_calling")
    for cid in ids:
        case = cases[cid]
        try:
            facts = extractor.invoke([SystemMessage(EXTRACT_PROMPT), HumanMessage(case["message"])])
        except ValidationError as err:
            print(f"\n{'=' * 70}\n{cid}: REJECTED by the schema ({err.error_count()} error(s)): "
                  + "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in err.errors()))
            continue
        checked, checks = verify_quotes(case["message"], facts)
        impact = resolve_impact(case["message"], facts)
        outage = resolve_outage(case["message"], facts)
        print(f"\n{'=' * 70}\n{cid} ({case['language']}): {case['message']}")
        if outage_only:
            print_outage(outage)
            continue
        print()
        print_outage(outage)
        print("\nImpact evidence (model lists, Python resolves):")
        for e in impact["statements"]:
            print(f"  {'OK     ' if e['in_message'] else 'MISSING'} {e['kind']:<12} {e['scope'] or '–':<15} \"{e['quote']}\"")
        if not impact["statements"]:
            print("  (no impact statements)")
        print(f"Resolved impact: status={impact['status']}, value={json.dumps(impact['value'])} ({impact['reason']})")
        print("\nExtracted (all fields, after quote check):")
        print(json.dumps({name: {"status": f["status"], "value": f["value"], "quote": f["quote"],
                                 "conflict_quotes": f["conflict_quotes"]} for name, f in checked.items()},
                         ensure_ascii=False, indent=2))
        print("\nQuote check:")
        for c in checks:
            print(f"  {'OK     ' if c['in_message'] else 'MISSING'} {c['field']}: \"{c['quote']}\"")
        if not checks:
            print("  (no quotes)")
        print(f"\nGold expected_facts (for comparison only): {json.dumps(case.get('expected_facts'), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
