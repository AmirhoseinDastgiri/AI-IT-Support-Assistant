"""Local OCR for ticket screenshots with RapidOCR (onnxruntime).

RapidOCR is the OCR engine Docling already uses in this project; its ONNX models
ship inside the installed package (venv/Lib/site-packages/rapidocr/models).
Images are passed as raw bytes, never as a path or URL string, so the engine
never fetches anything: recognition runs on this machine only and nothing is
sent to an external API. Lines below MIN_SCORE are dropped instead of guessed.
"""

from dataclasses import dataclass
from functools import lru_cache

MIN_SCORE = 0.5  # recognition confidence below this is treated as unreadable


@dataclass(frozen=True)
class OcrLine:
    text: str
    score: float


@lru_cache(maxsize=1)
def get_engine():
    from rapidocr import RapidOCR  # imported lazily: loading the models takes about a second

    return RapidOCR()


def read_text(image_bytes: bytes) -> list[OcrLine]:
    """Readable text lines of one PNG/JPEG image, top to bottom; [] if none."""
    if not isinstance(image_bytes, (bytes, bytearray)):
        raise TypeError("pass the image as bytes")  # a str could be read as a URL
    result = get_engine()(bytes(image_bytes))
    lines = []
    for text, score in zip(result.txts or (), result.scores or ()):
        text = (text or "").strip()
        if text and score >= MIN_SCORE:
            lines.append(OcrLine(text, float(score)))
    return lines
