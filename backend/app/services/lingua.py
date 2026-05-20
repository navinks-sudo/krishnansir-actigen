"""Lingua AI — translation via Gemini (sole engine)."""
from __future__ import annotations

import logging
from typing import Optional

from . import gemini_client

logger = logging.getLogger(__name__)

# Major world languages.
_WORLD = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "zh-CN": "Chinese (Simplified)",
    "ar": "Arabic",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "ru": "Russian",
    "it": "Italian",
}

# Indian / South Asian languages.
_INDIC = {
    "hi": "Hindi",
    "bn": "Bengali",
    "ta": "Tamil",
    "te": "Telugu",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "ur": "Urdu",
    "or": "Odia (Oriya)",
    "as": "Assamese",
    "ne": "Nepali",
    "si": "Sinhala",
    "sd": "Sindhi",
    "sa": "Sanskrit",
    "gom": "Konkani",
    "mai": "Maithili",
    "mni-Mtei": "Meiteilon (Manipuri)",
    "doi": "Dogri",
}

_MERGED = {**_WORLD, **_INDIC}
SUPPORTED = dict(sorted(_MERGED.items(), key=lambda kv: (kv[1].lower(), kv[0])))


_CHUNK = 6000  # safe upper bound per Gemini call; preserves paragraph structure.


def _translate_one(piece: str, target_name: str, target_code: str) -> Optional[str]:
    system = (
        f"You are a professional translator. Translate the user's text to {target_name} "
        f"(language code: {target_code}). Reply JSON only:\n"
        '{"translation":"<the translated text, preserving paragraph and line breaks>"}\n'
        "Rules:\n"
        " * Translate faithfully — no summary, no commentary, no transliteration unless the source word is a proper noun without a target-language equivalent.\n"
        " * Preserve numbers, dates, names, and formatting exactly.\n"
        " * Do NOT wrap output in code fences."
    )
    data = gemini_client.chat_json(system, piece, max_tokens=4096)
    if not data:
        return None
    out = data.get("translation")
    return out if isinstance(out, str) else None


def translate(text: str, target: str = "hi", source: str = "auto") -> str:
    if not text or not text.strip():
        return ""
    if target not in SUPPORTED:
        target = "hi"
    if not gemini_client.is_configured():
        return "[translation unavailable: GEMINI_API_KEY not set]"

    target_name = SUPPORTED[target]
    pieces: list[str] = []
    for i in range(0, len(text), _CHUNK):
        chunk = text[i : i + _CHUNK]
        result = _translate_one(chunk, target_name, target)
        if result is None:
            return f"[translation failed at chunk starting char {i}]"
        pieces.append(result)
    return "".join(pieces)
