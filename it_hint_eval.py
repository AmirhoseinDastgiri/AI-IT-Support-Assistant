"""Offline diagnostics for the baseline IT hint prompt. No model calls."""
import hashlib
import json
from pathlib import Path

from tickets import ai_hint_frozen as ai_hint


def fixtures():
    data = Path(__file__).parent / "data" / "evaluation" / "it_hint_gold_v1.json"
    for case in json.loads(data.read_text(encoding="utf-8"))["cases"]:
        lines = {int(key): val for key, val in case["ocr_lines"].items()}
        yield case["id"], ai_hint.collect_sources(case["ticket"], case["feedback"], lines)


def inspect_prompt(prompt):
    """Show the prompt fingerprint and check citation rejection on fixed inputs."""
    print("Prompt SHA-256", hashlib.sha256(prompt.encode()).hexdigest())
    for label, sources in fixtures():
        messages = ai_hint.build_messages(sources)
        messages[0].content = prompt
        fields = json.loads(messages[1].content)
        key = next(k for k in fields if fields[k].strip())
        good = fields[key].strip()[:40].strip()
        for quote, expected in [(good, 1), ("missing synthetic evidence 983725", 0)]:
            data = {"sufficient": True, "possible_cause": "Example", "next_check": "Verify logs",
                    "evidence": [{"source": key, "quote": quote}]}
            result = ai_hint.parse_reply(json.dumps(data), sources)
            if len(result.evidence) != expected:
                raise AssertionError(f"{label} citation mismatch")
        print(label, "verified real quote and rejected fabricated quote")


if __name__ == "__main__":
    inspect_prompt(ai_hint.PROMPT_V1_BASE)
