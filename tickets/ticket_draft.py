"""Build a draft ticket title and description from locally read screenshot text.

Pure and local: no model, no API, no file access. The draft contains only the
exact error codes found in the OCR text and the OCR text itself, quoted line by
line. It never states a cause and never sets a priority.
"""

import re
from dataclasses import dataclass

ERROR_CODE = re.compile(r"\bRB-[A-Z]+-\d+\b")  # exact codes such as RB-VPN-17
TITLE_MAX = 200  # same limits as the form fields
DESCRIPTION_MAX = 4000


@dataclass(frozen=True)
class Draft:
    title: str
    description: str
    codes: tuple[str, ...]


def error_codes(texts):
    """Exact error codes in order of first appearance, without duplicates."""
    found = []
    for text in texts:
        for code in ERROR_CODE.findall(text):
            if code not in found:
                found.append(code)
    return tuple(found)


def build_draft(screens):
    """Draft from [(image name, [OCR line, ...]), ...]; None if there is no text."""
    screens = [(name, [line.strip() for line in lines if line.strip()]) for name, lines in screens]
    screens = [(name, lines) for name, lines in screens if lines]
    if not screens:
        return None
    codes = error_codes(line for _, lines in screens for line in lines)

    if codes:
        title = ("Fehlermeldung " if len(codes) == 1 else "Fehlermeldungen ") + ", ".join(codes)
    else:
        title = f"Screenshot-Text: {screens[0][1][0]}"

    parts = []
    if codes:
        parts.append(f"Fehlercode{'s' if len(codes) > 1 else ''} laut Screenshot: {', '.join(codes)}")
    parts.append("Text aus dem Screenshot (lokal gelesen, unverändert):")
    for name, lines in screens:
        parts.append(f"[{name}]\n" + "\n".join(lines))
    description = "\n\n".join(parts)
    return Draft(_clip(title, TITLE_MAX), _clip(description, DESCRIPTION_MAX), codes)


def _clip(text, limit):
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
