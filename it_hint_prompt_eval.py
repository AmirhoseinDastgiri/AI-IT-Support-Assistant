"""Inspect the conflict-aware prompt on the same offline inputs."""
from tickets import ai_hint_frozen as ai_hint
from it_hint_eval import inspect_prompt

VARIANT_PROMPT = ai_hint.PROMPT_V2_CONFLICT

if __name__ == "__main__":
    inspect_prompt(VARIANT_PROMPT)
