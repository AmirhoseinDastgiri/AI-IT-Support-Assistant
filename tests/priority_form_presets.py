"""Test helper: answer the New ticket priority questions in an AppTest.

Each preset is one set of form answers (widget key -> answer label) and the
priority the policy gives for it. "pending" leaves who is affected Unknown, so
the classifier cannot decide and the ticket is saved for IT review.
"""

from tickets.ticket_priority_form import QUESTIONS, UNKNOWN

BROKEN, REQUEST = (label for label, _ in QUESTIONS[0].options)
ONLY_ME, SEVERAL, COMPANY = (label for label, _ in QUESTIONS[1].options)
HIGH, ROUTINE = (label for label, _ in QUESTIONS[2].options)

NO_SPECIALS = {q.key: "No" for q in QUESTIONS if q.special}


def answers(case_type, impact, urgency, **specials):
    return {"prio_case_type": case_type, "prio_impact": impact, "prio_urgency": urgency,
            **NO_SPECIALS, **specials}


PRESETS = {
    "P1": answers(BROKEN, ONLY_ME, HIGH, prio_compromise="Yes"),
    "P2": answers(BROKEN, SEVERAL, HIGH),
    "P3": answers(BROKEN, ONLY_ME, ROUTINE),
    "P4": answers(REQUEST, ONLY_ME, ROUTINE),
    "pending": answers(BROKEN, UNKNOWN, HIGH),
}

SPECIAL_KEYS = {q.key for q in QUESTIONS if q.special}


def answer_priority(at, preset):
    """Set every priority question in the open dialog; preset is a PRESETS name or an answers dict."""
    for key, value in (PRESETS[preset] if isinstance(preset, str) else preset).items():
        widget = at.segmented_control(key=key) if key in SPECIAL_KEYS else at.radio(key=key)
        widget.set_value(value)


def priority_answers(at):
    """The current answer of every priority question, in question order."""
    return tuple((at.segmented_control(key=q.key) if q.special else at.radio(key=q.key)).value
                 for q in QUESTIONS)
