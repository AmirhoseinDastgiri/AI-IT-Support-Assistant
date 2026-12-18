"""Open-ticket queue for the IT demo page (pure: no Streamlit, no database, no model).

build_queue(open_tickets, now) splits open tickets into
- queue: tickets with a priority, sorted P1 to P4, then by the earliest
  first-response due time within each priority (then creation time, then ID).
  Each entry carries its due time and overdue = due time before now.
- awaiting: tickets whose priority is pending IT review, oldest first. They have
  no SLA due time until IT sets the priority.

The due time is sla.first_response_due with the same holiday list the chat's
SLA tool uses (sla_tool.DEMO_HOLIDAYS). Each entry carries the department the
employee chose (older tickets: "unknown"); filter_department keeps one department
without changing the order. Department never affects order, priority or SLA.
"""

from dataclasses import dataclass
from datetime import datetime

from main.sla import BERLIN, first_response_due
from main.sla_tool import DEMO_HOLIDAYS
from tickets.ticket_store import PRIORITIES, PRIORITY_PENDING, UNKNOWN_DEPARTMENT


@dataclass(frozen=True)
class QueueEntry:
    ticket_id: str
    priority: str | None  # None while awaiting priority
    created_at: datetime
    due_at: datetime | None  # None while awaiting priority
    overdue: bool
    department: str = UNKNOWN_DEPARTMENT  # as stored; older tickets are "unknown"


def build_queue(open_tickets, now):
    """(queue, awaiting) from ticket_store.list_open_tickets() rows; now is an aware datetime."""
    queue, awaiting = [], []
    for ticket in open_tickets:
        created = datetime.fromisoformat(ticket["created_at"]).astimezone(BERLIN)
        department = ticket.get("department") or UNKNOWN_DEPARTMENT
        if ticket["priority_status"] == PRIORITY_PENDING or ticket["priority"] not in PRIORITIES:
            awaiting.append(QueueEntry(ticket["ticket_id"], None, created, None, False, department))
            continue
        due = first_response_due(ticket["priority"], created, DEMO_HOLIDAYS)
        queue.append(QueueEntry(ticket["ticket_id"], ticket["priority"], created, due, due < now, department))
    queue.sort(key=lambda e: (PRIORITIES.index(e.priority), e.due_at, e.created_at, e.ticket_id))
    awaiting.sort(key=lambda e: (e.created_at, e.ticket_id))
    return queue, awaiting


def filter_department(entries, department):
    """Entries of one department, order kept; department None (all) keeps every entry."""
    return list(entries) if department is None else [e for e in entries if e.department == department]
