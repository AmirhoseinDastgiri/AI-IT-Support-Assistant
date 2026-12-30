"""Load versioned, UTF-8 prompt templates adjacent to this module."""
from pathlib import Path


def load_prompt(name: str, **constants: object) -> str:
    """Read exactly as stored; substitute explicit static constant markers only.

    Runtime user input is supplied separately through the existing message
    objects or template rendering. JSON examples and {context}/{question}
    placeholders are not interpreted here.
    """
    text = (Path(__file__).resolve().parent / name).read_text(encoding="utf-8")
    for key, value in constants.items():
        marker = "[[" + key + "]]"
        if marker not in text:
            raise ValueError(f"Missing prompt marker: {marker} in {name}")
        text = text.replace(marker, str(value))
    return text
