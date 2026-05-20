"""Document classification — Gemini only.

Classifies the document's OCR text into one of the Mizoram Legislative Assembly
class names. No TF-IDF, no keyword heuristics, no model fallback.
"""
from __future__ import annotations

from typing import Any, Optional

from . import gemini_client

# Canonical class list (must stay in sync with services/index_genius.py CLASS_INDEX_SCHEMA).
CLASS_NAMES: list[str] = [
    "Gazette",
    "Proceedings",
    "Budget Speech",
    "Bulletin",
    "Calendar",
    "List Of Business",
    "List Of Questions",
    "Government Bill",
    "Governor Speech",
    "Election",
    "Resolutions",
    "Private Member Bill",
]


def _normalize_scores(raw: Any, classes: list[str]) -> Optional[dict[str, float]]:
    if not isinstance(raw, dict):
        return None
    out: dict[str, float] = {}
    for c in classes:
        v = raw.get(c)
        if v is None:
            continue
        try:
            out[c] = round(float(v), 2)
        except (TypeError, ValueError):
            continue
    return out or None


def classify(text: str) -> dict[str, Any]:
    """Return ``{top, scores}``. Always Gemini-backed."""
    if not gemini_client.is_configured():
        return {"top": "Unknown", "scores": {c: 0.0 for c in CLASS_NAMES}}

    snippet = (text or "").strip()
    if not snippet:
        return {"top": "Unknown", "scores": {c: 0.0 for c in CLASS_NAMES}}
    snippet = snippet[:12000]

    system = (
        "You classify a Mizoram Legislative Assembly document from OCR text. Pick the SINGLE best class "
        "and assign confidence percentages to every class. Reply with JSON only:\n"
        '{"top":"<exact class name from the allowed list>","scores":{<class>:<number 0-100>}}\n'
        "Rules:\n"
        " * Be decisive — the top class should have ≥60 confidence when the document clearly fits, "
        "leaving the rest below 30. Avoid flat near-uniform distributions.\n"
        " * Use exact spelling/casing for class names.\n"
        " * If genuinely ambiguous, you may set top to 'Unknown' but still return scores."
    )
    user = (
        "Allowed classes (use exact spelling):\n"
        + "\n".join(f"- {c}" for c in CLASS_NAMES)
        + f"\n\nOCR:\n{snippet}"
    )
    data = gemini_client.chat_json(system, user, max_tokens=800)
    if not data:
        return {"top": "Unknown", "scores": {c: 0.0 for c in CLASS_NAMES}}

    top = data.get("top")
    if not isinstance(top, str):
        top = "Unknown"
    top = top.strip()
    if top not in CLASS_NAMES and top != "Unknown":
        alias = next((c for c in CLASS_NAMES if c.lower() == top.lower()), None)
        top = alias or "Unknown"

    scores = _normalize_scores(data.get("scores"), CLASS_NAMES)
    if not scores:
        scores = {c: (100.0 if c == top else 0.0) for c in CLASS_NAMES}
    if top == "Unknown" or top not in CLASS_NAMES:
        top = max(scores, key=scores.get) if scores else "Unknown"
    return {"top": top, "scores": scores}
