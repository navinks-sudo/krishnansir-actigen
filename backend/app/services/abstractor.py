"""Abstractor — Gemini-only meaningful summaries.

Default summary length is 3 sentences (terse, decision-focused). The pipeline routes can
pass a different ``sentences`` count if a richer overall summary is needed.
"""
from __future__ import annotations

import logging

from . import gemini_client

logger = logging.getLogger(__name__)


def _summary_prompt(n: int) -> str:
    """Prompt tuned for *meaningful* short summaries of Mizoram Legislative Assembly OCR text."""
    return (
        "You write SHORT, MEANINGFUL summaries of Mizoram Legislative Assembly documents from "
        "noisy OCR text. Reply with JSON only:\n"
        f'{{"summary":"<plain text, EXACTLY {n} sentence{"s" if n != 1 else ""}, no bullets, no headings>"}}\n'
        "What the summary must cover (collapsed into the available sentences):\n"
        " 1. WHAT the document is (e.g. \"Calendar of Sittings for the Sixth Session of the Eighth "
        "Mizoram Legislative Assembly\") and the dates / session / assembly numbers it mentions.\n"
        " 2. The key decisions, business items, motions, or substantive content — not boilerplate.\n"
        " 3. Any named persons (presenters, members, ministers) or referenced subjects.\n"
        "Rules:\n"
        " * Be faithful — no invented facts, names, dates, figures, or claims not in the source.\n"
        " * Fix obvious OCR garbling only when confident; otherwise preserve wording.\n"
        " * Skip filler like \"this document is about\". Lead with the substance.\n"
        " * Output the JSON object only — no surrounding prose, no code fences."
    )


def summarize(text: str, sentences: int = 3) -> str:
    if not text or not text.strip():
        return ""
    if not gemini_client.is_configured():
        return ""
    snippet = text.strip()[:18000]
    n = max(1, min(8, sentences))
    system = _summary_prompt(n)
    data = gemini_client.chat_json(system, snippet, max_tokens=1200)
    if not data:
        return ""
    s = data.get("summary")
    return s.strip() if isinstance(s, str) else ""
