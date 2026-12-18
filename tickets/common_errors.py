"""Read-only aggregates for exact Rheinbridge codes in saved tickets."""
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from main.sla import BERLIN
from tickets.ticket_draft import ERROR_CODE, error_codes

def summarize(rows, now, days=30, minimum=2):
    """One count per code per ticket. Absence of feedback is not a success."""
    if now.tzinfo is None:
        raise ValueError("now must have a timezone")
    now = now.astimezone(BERLIN)
    cutoff = now.date() - timedelta(days=days - 1)
    totals = Counter()
    attempts = defaultdict(Counter)
    for row in rows:
        try:
            created = datetime.fromisoformat(row["created_at"])
        except (TypeError, ValueError):
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=BERLIN)
        if created > now or created.astimezone(BERLIN).date() < cutoff:
            continue
        codes = set(error_codes((row["title"], row["description"])))
        confirmed_code = row["error_code"]
        if confirmed_code and ERROR_CODE.fullmatch(confirmed_code):
            codes.add(confirmed_code)
            if row["still_not_fixed"]:
                key = (row["guide_id"], row["section_id"], row["version"])
                attempts[confirmed_code][key] += 1
        totals.update(codes)
    return [(code, count, dict(attempts[code]))
            for code, count in sorted(totals.items(), key=lambda item: (-item[1], item[0]))
            if count >= minimum]
