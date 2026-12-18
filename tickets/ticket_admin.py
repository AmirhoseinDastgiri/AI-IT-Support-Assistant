"""Local IT admin commands: the priority review queue and guide feedback.

The Streamlit app has no staff login, so these are not shown there. Run them
on the machine that holds the ticket database instead:

    venv/Scripts/python.exe -m tickets.ticket_admin pending
    venv/Scripts/python.exe -m tickets.ticket_admin set-priority TKT-000001 P2
    venv/Scripts/python.exe -m tickets.ticket_admin guide-feedback TKT-000001

"pending" lists only ticket IDs and creation times, oldest first, never titles,
descriptions or images. "set-priority" sets the priority of one pending ticket;
the ticket keeps its ID and original creation time. "guide-feedback" shows what
the employee reported for the approved guide shown when the ticket was created:
error code, guide section and version, the step they tried, and the outcome. It
opens the database read-only (SQLite mode=ro: no migration, no write) and says
separately whether the ticket does not exist or has no feedback. The employee
chat never shows guide feedback. Nothing is emailed or sent anywhere. If the
database file does not exist, nothing is created.
"""

import argparse
import sys
from pathlib import Path

from tickets.ticket_store import PRIORITIES, TicketStore, configured_db, parse_id

OUTCOMES = {True: "still not fixed after trying the step"}


def pending(store, out):
    tickets = store.list_pending_review()
    if not tickets:
        print("No tickets pending priority review.", file=out)
        return 0
    print(f"{len(tickets)} ticket(s) pending priority review:", file=out)
    for ticket in tickets:
        print(f"{ticket['ticket_id']}  {ticket['created_at']}", file=out)
    return 0


def set_priority(store, ticket_id, priority, out):
    if not store.set_priority(ticket_id, priority):
        print(f"No ticket pending priority review with ID {ticket_id}.", file=out)
        return 1
    print(f"{ticket_id.strip().upper()}: priority set to {priority}.", file=out)
    return 0


def guide_feedback(store, ticket_id, out):
    """Read-only: the guide feedback saved with one ticket. Exit 0 if the ticket
    exists (with or without feedback), 1 if there is no such ticket."""
    shown_id = ticket_id.strip().upper()
    if not store.ticket_exists(ticket_id):
        print(f"No ticket with ID {shown_id}.", file=out)
        return 1
    feedback = store.get_guide_feedback(ticket_id)
    if feedback is None:
        print(f"{shown_id}: no guide feedback was saved with this ticket.", file=out)
        return 0
    print(f"{shown_id}: guide feedback", file=out)
    print(f"Error code: {feedback['error_code']}", file=out)
    print(f"Guide:      {feedback['guide_id']}, section {feedback['section_id']}, "
          f"version {feedback['version']}", file=out)
    print(f"Tried step: {feedback['attempted_step']}", file=out)
    print(f"Outcome:    {OUTCOMES.get(feedback['still_not_fixed'], 'unknown')}", file=out)
    return 0


def main(argv=None, out=sys.stdout):
    parser = argparse.ArgumentParser(description="IT admin: priority review queue and guide feedback.")
    parser.add_argument("--db", type=Path, default=configured_db(),
                        help="ticket database (default: $IT_SUPPORT_TICKET_DB or %(default)s)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pending", help="list IDs and creation times of tickets pending priority review")
    setter = commands.add_parser("set-priority", help="set the priority of a pending ticket")
    setter.add_argument("ticket_id")
    setter.add_argument("priority", type=str.upper, choices=PRIORITIES)
    feedback = commands.add_parser("guide-feedback", help="show the guide feedback saved with a ticket (read-only)")
    feedback.add_argument("ticket_id")
    args = parser.parse_args(argv)

    if args.command == "guide-feedback":
        if not args.db.is_file() or parse_id(args.ticket_id) is None:
            print(f"No ticket with ID {args.ticket_id.strip().upper()}.", file=out)
            return 1
        with TicketStore(args.db, read_only=True) as store:
            return guide_feedback(store, args.ticket_id, out)
    if not args.db.is_file():
        print(f"No ticket database at {args.db}; no tickets are pending.", file=out)
        return 0 if args.command == "pending" else 1
    with TicketStore(args.db) as store:
        if args.command == "pending":
            return pending(store, out)
        return set_priority(store, args.ticket_id, args.priority, out)


if __name__ == "__main__":
    sys.exit(main())
