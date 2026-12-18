"""Standalone first-response SLA calculation (Europe/Berlin).

P1: 30 elapsed minutes, around the clock (ITSM-001.2).
P2: 2 business hours (ITSM-002.1). Business hours are Monday to Friday,
08:00-18:00 Berlin time; dates in the holiday list are skipped.
P3: 8 business hours (ITSM-001.3), same business-hours rules as P2.
P4: 2 business days (ITSM-002.2).

P4 demo convention (not defined by the corpus): the due time is the same
local time on the second following business day. If the ticket is created
outside business hours (before 08:00, from 18:00, on a weekend or a holiday),
counting starts at the next opening (08:00 on the next business day), so
the due time is 08:00 two business days after that opening.
No chat model, no RAG.
"""

import sys
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

BERLIN = ZoneInfo("Europe/Berlin")
BUSINESS_START = time(8, 0)
BUSINESS_END = time(18, 0)
P1_ELAPSED = timedelta(minutes=30)
P2_BUSINESS_TIME = timedelta(hours=2)
P3_BUSINESS_TIME = timedelta(hours=8)
P4_BUSINESS_DAYS = 2


def is_business_day(day, holidays):
    return day.weekday() < 5 and day not in holidays


def add_business_time(start, duration, holidays):
    """Add business time to an aware Berlin datetime, skipping nights,
    weekends and holidays. Business hours never cross a DST switch (02:00-03:00),
    so wall-clock arithmetic within a day is exact."""
    current = start
    remaining = duration
    while True:
        day = current.date()
        day_start = datetime.combine(day, BUSINESS_START, BERLIN)
        day_end = datetime.combine(day, BUSINESS_END, BERLIN)
        if not is_business_day(day, holidays) or current >= day_end:
            current = datetime.combine(day + timedelta(days=1), BUSINESS_START, BERLIN)
            continue
        if current < day_start:
            current = day_start
        available = day_end - current
        if remaining <= available:
            return current + remaining
        remaining -= available
        current = datetime.combine(day + timedelta(days=1), BUSINESS_START, BERLIN)


def next_business_day(day, holidays):
    day += timedelta(days=1)
    while not is_business_day(day, holidays):
        day += timedelta(days=1)
    return day


def start_of_business(moment, holidays):
    """Return moment if it is inside business hours, else the next opening."""
    day = moment.date()
    if is_business_day(day, holidays):
        if moment < datetime.combine(day, BUSINESS_START, BERLIN):
            return datetime.combine(day, BUSINESS_START, BERLIN)
        if moment < datetime.combine(day, BUSINESS_END, BERLIN):
            return moment
    return datetime.combine(next_business_day(day, holidays), BUSINESS_START, BERLIN)


def add_business_days(start, days, holidays):
    """Demo convention for P4: same local time on the n-th following business
    day, counted from the start (or the next opening if outside hours)."""
    start = start_of_business(start, holidays)
    day = start.date()
    for _ in range(days):
        day = next_business_day(day, holidays)
    return datetime.combine(day, start.timetz().replace(tzinfo=None), BERLIN)


def first_response_due(priority, created_at, holidays=()):
    """Return the first-response due time in Europe/Berlin.

    priority:   "P1", "P2", "P3" or "P4".
    created_at: timezone-aware datetime of ticket creation.
    holidays:   dates (date objects or ISO "YYYY-MM-DD" strings) to skip.
    """
    if created_at.tzinfo is None or created_at.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")
    holiday_dates = {date.fromisoformat(h) if isinstance(h, str) else h for h in holidays}

    if priority == "P1":
        due_utc = created_at.astimezone(timezone.utc) + P1_ELAPSED  # elapsed time, DST-safe
        return due_utc.astimezone(BERLIN)
    if priority == "P2":
        return add_business_time(created_at.astimezone(BERLIN), P2_BUSINESS_TIME, holiday_dates)
    if priority == "P3":
        return add_business_time(created_at.astimezone(BERLIN), P3_BUSINESS_TIME, holiday_dates)
    if priority == "P4":
        return add_business_days(created_at.astimezone(BERLIN), P4_BUSINESS_DAYS, holiday_dates)
    raise ValueError(f"unknown priority {priority!r} (expected P1, P2, P3 or P4)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    created = datetime(2026, 12, 18, 17, 0, tzinfo=BERLIN)
    cases = [
        ("P1", [], datetime(2026, 12, 18, 17, 30, tzinfo=BERLIN)),
        ("P2", [], datetime(2026, 12, 21, 9, 0, tzinfo=BERLIN)),
        ("P3", [], datetime(2026, 12, 21, 15, 0, tzinfo=BERLIN)),
        ("P4", [], datetime(2026, 12, 22, 17, 0, tzinfo=BERLIN)),
        ("P2", [date(2026, 12, 21)], datetime(2026, 12, 22, 9, 0, tzinfo=BERLIN)),
    ]
    fmt = "%a %Y-%m-%d %H:%M %Z"
    print(f"Created: {created.strftime(fmt)}")
    all_ok = True
    for priority, holidays, expected in cases:
        actual = first_response_due(priority, created, holidays)
        ok = actual == expected
        all_ok = all_ok and ok
        label = ", ".join(h.isoformat() for h in holidays) or "none"
        print(f"\n{priority}  (holidays: {label})")
        print(f"  Expected: {expected.strftime(fmt)}")
        print(f"  Actual:   {actual.strftime(fmt)}")
        print(f"  {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
