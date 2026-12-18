"""Exercise the local tools without configuring a model or writing any tickets."""
from datetime import datetime
import json

from main.sla import BERLIN, first_response_due
from tickets.ticket_tool import lookup_ticket_status


def main():
    ticket = json.loads(lookup_ticket_status.invoke({"ticket_id": "TEST-1001"}))
    assert ticket["found"]
    print("01   Ticket lookup    /   synthetic data")
    print(ticket["ticket_id"], ticket["summary"], sep="  |  ")
    print(ticket["status"], ticket["assigned_group"], ticket["priority"], sep="  |  ")
    print()
    print("02   First response   /   Europe/Berlin")
    start = datetime(2026, 12, 11, 16, 45, tzinfo=BERLIN)
    print("Example arrival:", start.isoformat(timespec="minutes"))
    for priority in (ticket["priority"], "P1"):
        due = first_response_due(priority, start)
        print(priority, "deadline:", due.isoformat(timespec="minutes"))
    print()
    print("03   Negative control")
    missing = json.loads(lookup_ticket_status.invoke({"ticket_id": "TEST-9999"}))
    assert not missing["found"]
    print("TEST-9999   |   no matching ticket")


if __name__ == "__main__":
    main()
