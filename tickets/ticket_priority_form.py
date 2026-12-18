"""Plain-language priority questions for the New ticket form.

Each question maps the employee's answer to one fact of the priority policy
(data/metadata/ticket_priority_policy.json). "Unknown" maps to None, so the
existing Python classifier (priority_tool.classify) treats the fact as missing
and never as false. No model is called here: classify_answers only builds the
facts from the form and calls classify.

The form checks unknown_answers first: if any applicable question is answered
Unknown, the ticket goes to IT review and classify is not called at all.
Which questions apply is read from the policy's own rules (never changed here):
a fact applies to a case type if an override rule for that case type uses it,
and impact and urgency apply to incidents (the incident matrix). If the case
type itself is Unknown, every question applies.
"""

from dataclasses import dataclass

from main.priority_tool import POLICY, classify

UNKNOWN = "Unknown"


@dataclass(frozen=True)
class Question:
    field: str          # policy input name
    key: str            # widget key in the form
    label: str
    options: tuple      # (answer label, fact value); UNKNOWN is added last
    help: str = ""
    special: bool = False  # an override situation (yes / no / unknown)

    @property
    def labels(self):
        return [label for label, _ in self.options] + [UNKNOWN]

    def value(self, answer):
        return dict(self.options).get(answer)  # UNKNOWN or unanswered -> None


YES_NO = (("Yes", True), ("No", False))

QUESTIONS = (
    Question("case_type", "prio_case_type", "Is something broken or not working as it should?",
             (("Yes, something is broken or disrupted", "incident"),
              ("No, this is a question or a request", "general_request"))),
    Question("impact", "prio_impact", "Who is affected?",
             (("Only me", "single_user"), ("Several people or a team", "multiple_users"),
              ("The whole company", "business_wide"))),
    Question("urgency", "prio_urgency", "How much does it disrupt work?",
             (("My work is seriously disrupted, or it cannot wait", "high"),
              ("I can keep working, and it can wait", "routine"))),
    Question("suspected_active_compromise", "prio_compromise",
             "Do you suspect that someone else is using your device or account right now?",
             YES_NO, "For example: the device acts on its own, or files are suddenly renamed or encrypted.", True),
    Question("critical_service_outage_no_workaround", "prio_outage",
             "Is a critical service completely unavailable, with no other way to do the work?",
             YES_NO, "Only if the whole service is down, not slow or failing now and then.", True),
    Question("serious_multi_user_disruption", "prio_multi_user",
             "Are several people seriously affected, while the business can still run?", YES_NO, special=True),
    Question("critical_business_task_blocked", "prio_business_task",
             "Is a critical business task blocked with no other way to do it, even if only you are affected?",
             YES_NO, "For example: a legal or payroll deadline that cannot be met any other way.", True),
)

def applicable_fields(case_type):
    """Policy facts that can decide the priority for this case type (None: not known)."""
    case_types = [case_type] if case_type else POLICY["inputs"]["case_type"]["allowed"]
    fields = {"case_type"}
    for kind in case_types:
        for rule in POLICY["override_rules"]:
            if rule["match"].get("case_type", kind) == kind:
                fields.update(rule["match"])
        if kind == "incident":
            fields.update(("impact", "urgency"))  # incident_matrix: rows impact, columns urgency
    return fields


def unknown_answers(answers):
    """Applicable questions answered Unknown, in question order."""
    fields = applicable_fields(QUESTIONS[0].value(answers.get(QUESTIONS[0].key)))
    return [q for q in QUESTIONS if q.field in fields and answers.get(q.key) == UNKNOWN]


def pending_for_unknown(unknown):
    """The pending result for Unknown answers, without calling the classifier."""
    return {"status": "needs_clarification", "priority": None, "rule_id": None, "source": None,
            "missing_fields": [q.field for q in unknown]}


def facts_from_answers(answers):
    """answers: widget key -> answer label (or None). Returns policy facts; Unknown -> None."""
    return {q.field: q.value(answers.get(q.key)) for q in QUESTIONS}


def unanswered(answers):
    """Questions with no answer at all (Unknown counts as an answer)."""
    return [q for q in QUESTIONS if answers.get(q.key) is None]


def classify_answers(answers):
    """The existing Python classifier on the form facts only."""
    return classify(facts_from_answers(answers))

