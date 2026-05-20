"""Index Genius — Gemini-only class-aware metadata extraction.

For documents the classifier tagged with one of the assembly-specific classes, Gemini is
prompted with the *exact* schema for that class and must reply with those keys only.
Generic regex extractions (emails / dates / phones / etc.) are still attached for
completeness — those are text utilities, not models.
"""
from __future__ import annotations

import re
from typing import Any, Optional

from dateutil import parser as dateparser

from . import gemini_client


EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?\(?\d{3,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}")
URL_RE = re.compile(r"https?://[^\s<>\"]+")
MONEY_RE = re.compile(r"(?:USD|EUR|GBP|INR|\$|€|£|₹)\s?\d{1,3}(?:[,\s]\d{3})*(?:\.\d{1,2})?", re.I)
DATE_RE = re.compile(
    r"\b(?:"
    r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"\d{4}[/-]\d{1,2}[/-]\d{1,2}|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*,?\s+\d{2,4}|"
    r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{2,4}"
    r")\b",
    re.I,
)
ID_RE = re.compile(r"\b(?:INV|PO|REF|ID|NO|#)[\s:#-]*([A-Z0-9-]{4,})\b", re.I)
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


_ASSEMBLY_OPTS = [str(n) for n in range(1, 16)]          # 1..15
_SESSION_OPTS = [f"Session {n}" for n in range(1, 31)]    # Session 1..Session 30

# Per-class form schema — strictly matches the operator-supplied template:
#   * "select" enforces a Master Data dropdown — Gemini is forced to pick one option or null.
#   * "date" coerces to ISO YYYY-MM-DD.
#   * "year" coerces to a 4-digit year.
#   * "text" is free-form (titles, presenter names, subjects).
CLASS_INDEX_SCHEMA: dict[str, list[dict[str, Any]]] = {
    "Gazette": [
        {"name": "Type", "type": "select", "options": ["General", "Extra Ordinary", "Zoram Hriattima"]},
        {"name": "Gazette Vol", "type": "text"},
        {"name": "Gazette No", "type": "text"},
        {"name": "Date", "type": "date"},
        # Archival annotations frequently written by hand on the cover sheet:
        #   "5th Session" → which assembly session this gazette pertains to.
        #   "2-3-19"      → filing / receipt date (separate from the printed Date).
        #   "(IV)-A-(V)"  → shelf / reference code used by the registry.
        {"name": "Session", "type": "select", "options": _SESSION_OPTS},
        {"name": "Filing Date", "type": "date"},
        {"name": "Reference Code", "type": "text"},
    ],
    "Proceedings": [
        {"name": "Assembly", "type": "select", "options": _ASSEMBLY_OPTS},
        {"name": "Session", "type": "select", "options": _SESSION_OPTS},
        {"name": "Date", "type": "date"},
        {"name": "Language", "type": "select", "options": ["English", "Hindi"]},
    ],
    "Budget Speech": [
        {"name": "Presenter", "type": "text"},
        {"name": "Date", "type": "date"},
        {"name": "Language", "type": "select", "options": ["English", "Hindi"]},
    ],
    "Bulletin": [
        {"name": "Assembly", "type": "select", "options": _ASSEMBLY_OPTS},
        {"name": "Session", "type": "select", "options": _SESSION_OPTS},
        {"name": "Bulletin Parts", "type": "select", "options": ["Bulletin Part I", "Bulletin Part II", "Bulletin Part III"]},
    ],
    "Calendar": [
        {"name": "Assembly", "type": "select", "options": _ASSEMBLY_OPTS},
        {"name": "Session", "type": "select", "options": _SESSION_OPTS},
    ],
    "List Of Business": [
        {"name": "Assembly", "type": "select", "options": _ASSEMBLY_OPTS},
        {"name": "Session", "type": "select", "options": _SESSION_OPTS},
        {"name": "Date", "type": "date"},
    ],
    "List Of Questions": [
        {"name": "Assembly", "type": "select", "options": _ASSEMBLY_OPTS},
        {"name": "Session", "type": "select", "options": _SESSION_OPTS},
        {"name": "Date", "type": "date"},
    ],
    "Government Bill": [
        {"name": "Title", "type": "text"},
        {"name": "Year", "type": "year"},
    ],
    "Governor Speech": [
        {"name": "Assembly", "type": "select", "options": _ASSEMBLY_OPTS},
        {"name": "Session", "type": "select", "options": _SESSION_OPTS},
        {"name": "Date", "type": "date"},
    ],
    "Election": [
        {"name": "Candidate Name", "type": "text"},
    ],
    "Resolutions": [
        {"name": "Subject", "type": "text"},
        {"name": "Type Beat", "type": "select", "options": ["Private", "Government"]},
        {"name": "Year", "type": "year"},
        {"name": "Assembly", "type": "select", "options": _ASSEMBLY_OPTS},
        {"name": "Member Name", "type": "text"},
        {"name": "Date", "type": "date"},
    ],
    "Private Member Bill": [
        {"name": "Title", "type": "text"},
        {"name": "Member Name", "type": "text"},
        {"name": "Year", "type": "year"},
    ],
}


def class_index_schema_public() -> dict[str, list[dict[str, Any]]]:
    """Schema list for the UI form-builder (read by GET /api/pipeline/index/schema)."""
    return CLASS_INDEX_SCHEMA


def _norm_dates(matches):
    out = []
    for m in matches:
        try:
            d = dateparser.parse(m, fuzzy=True)
            out.append({"raw": m, "iso": d.date().isoformat()})
        except Exception:
            out.append({"raw": m, "iso": None})
    return out


def _llm_metatags(snippet: str) -> dict[str, Any] | None:
    if not gemini_client.is_configured() or not snippet.strip():
        return None
    system = (
        "From OCR text, suggest search/index metatags. Reply JSON only with keys: "
        '"topics" (array of short strings, 5-12 items), '
        '"entities" (array of {name,type} type one of person,org,location,product,date_other), '
        '"suggested_keywords" (array of 6-15 concise keywords or key phrases). '
        "Use the same language mix as the OCR (English or other)."
    )
    data = gemini_client.chat_json(system, snippet[:16000], max_tokens=900)
    if not data or not isinstance(data, dict):
        return None
    out: dict[str, Any] = {}
    for key in ("topics", "entities", "suggested_keywords"):
        v = data.get(key)
        if isinstance(v, list):
            out[key] = v
    return out or None


def _select_match(value: Any, options: list[str], *, field_name: str | None = None) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    for opt in options:
        if s.lower() == opt.lower():
            return opt
    digits = "".join(ch for ch in s if ch.isdigit())
    if digits:
        for opt in options:
            opt_digits = "".join(ch for ch in opt if ch.isdigit())
            if opt_digits and opt_digits == digits:
                return opt
        # Out-of-range numeric — keep value (the select options are a UI convenience, not a hard whitelist).
        if field_name == "Assembly":
            return digits
        if field_name == "Session":
            return f"Session {int(digits)}"
    # Roman numeral / part style fallback for Bulletin Parts.
    roman_map = {"i": "I", "ii": "II", "iii": "III"}
    low = s.lower().replace("part", "").strip().strip("- ")
    for opt in options:
        if low and (low in opt.lower() or roman_map.get(low, "").lower() in opt.lower().replace("bulletin part ", "")):
            return opt
    return None


def _coerce_date(value: Any) -> Optional[str]:
    if not value:
        return None
    s = str(value).strip()
    if not s:
        return None
    try:
        return dateparser.parse(s, fuzzy=True).date().isoformat()
    except Exception:
        return None


def _coerce_year(value: Any) -> Optional[str]:
    if not value:
        return None
    s = str(value).strip()
    m = YEAR_RE.search(s)
    return m.group(0) if m else None


def _coerce_field(value: Any, field: dict[str, Any]) -> Any:
    t = field.get("type")
    if t == "select":
        return _select_match(value, field.get("options", []) or [], field_name=field.get("name"))
    if t == "date":
        return _coerce_date(value)
    if t == "year":
        return _coerce_year(value)
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _llm_class_fields(text: str, doc_class: str, schema: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not gemini_client.is_configured() or not text.strip():
        return None

    field_lines: list[str] = []
    has_assembly = any(f["name"] == "Assembly" for f in schema)
    has_session = any(f["name"] == "Session" for f in schema)
    for f in schema:
        name = f["name"]
        if f["type"] == "select":
            opts = f.get("options", []) or []
            if name == "Assembly":
                field_lines.append(f'  "{name}": digit string for the Assembly term (e.g. "1", "8", "12") or null')
            elif name == "Session":
                field_lines.append(f'  "{name}": "Session N" where N is the session number (e.g. "Session 10") or null')
            else:
                opts_str = ", ".join(f'"{o}"' for o in opts)
                field_lines.append(f'  "{name}": one of [{opts_str}] or null')
        elif f["type"] == "date":
            field_lines.append(f'  "{name}": ISO date YYYY-MM-DD (string) or null')
        elif f["type"] == "year":
            field_lines.append(f'  "{name}": 4-digit year (string) or null')
        else:
            field_lines.append(f'  "{name}": short string or null')
    body = "{\n" + ",\n".join(field_lines) + "\n}"

    has_filing_date = any(f["name"] == "Filing Date" for f in schema)
    has_reference_code = any(f["name"] == "Reference Code" for f in schema)

    rules = [
        "Use null when the value is not clearly stated in the text. Never invent.",
        "For 'select' keys with a fixed option list, return EXACTLY one of the listed options or null.",
        "Date fields must be valid ISO date strings (YYYY-MM-DD).",
        "Year fields are 4-digit strings (e.g. '2025').",
        "Person / title strings: copy as written; trim surrounding whitespace.",
        # Hand-written archival annotations are first-class signals on Mizoram /
        # Indian legislative gazettes. The OCR text mixes printed body with
        # margin scribbles, file numbers, stamps, and shelf marks — extract from
        # ALL of them, not just the printed masthead.
        "Treat handwritten margin annotations (often appearing as short isolated "
        "tokens — e.g. '5th Session', '2-3-19', '(IV)-A-(V)', 'No. 528') as "
        "archival metadata. Map them into the schema fields below.",
    ]
    if has_assembly or has_session:
        rules.append(
            "Mizoram Legislative Assembly documents commonly use the idiom "
            "'Nth SESSION OF Mth [MIZORAM LEGISLATIVE] ASSEMBLY' — the ordinal "
            "before 'SESSION' is the Session number, the ordinal before "
            "'ASSEMBLY' is the Assembly term. Ordinals may be words "
            "(FIRST..TWENTY-FIFTH) or digits (1st, 8th). The two ordinals may be "
            "separated by parentheticals (e.g. '(Tuesday)') or line breaks — "
            "still resolve them correctly."
        )
    if has_assembly:
        rules.append(
            "For 'Assembly': return the digit only (e.g. 'EIGHTH ASSEMBLY' → '8', "
            "'8th Legislative Assembly' → '8', '12th Mizoram Legislative Assembly' "
            "→ '12'). NEVER conflate the Session ordinal with the Assembly ordinal."
        )
    if has_session:
        rules.append(
            "For 'Session': return 'Session N' (e.g. 'TENTH SESSION' → 'Session 10', "
            "'Session-3' → 'Session 3', or a handwritten '5th Session' → 'Session 5'). "
            "Handwritten session markers on a gazette cover sheet MUST be captured "
            "even when the printed body of the document does not mention a session."
        )
    if has_filing_date:
        rules.append(
            "For 'Filing Date': this is the handwritten receipt / filing date "
            "annotation, NOT the official publication date. Indian convention is "
            "DD-MM-YY or DD-MM-YYYY (e.g. '2-3-19' → '2019-03-02'). Distinct from "
            "the printed 'Date' field — keep them separate. Set to null if no "
            "handwritten date annotation appears."
        )
    if has_reference_code:
        rules.append(
            "For 'Reference Code': ONLY the short parenthesised archival shelf code "
            "(e.g. '(IV)-A-(V)', '(II)-B-(I)', 'P-II/3'). Do NOT merge the file / "
            "issue number ('No. 528') into this field — that belongs in 'Gazette No'. "
            "Copy the code as written, preserving punctuation and case. Null when absent."
        )
    rules_str = "\n".join(f" * {r}" for r in rules)

    system = (
        f"You extract STRUCTURED metadata for a Mizoram Legislative Assembly document classified as "
        f"\"{doc_class}\". Reply JSON ONLY with EXACTLY these keys (no extras, no missing):\n"
        f"{body}\n"
        f"Rules:\n{rules_str}"
    )
    user = f"OCR text (English when available; original script otherwise):\n\n{text[:16000]}"
    data = gemini_client.chat_json(system, user, max_tokens=600)
    if not data or not isinstance(data, dict):
        return None

    out: dict[str, Any] = {}
    for f in schema:
        v = data.get(f["name"])
        coerced = _coerce_field(v, f)
        if coerced is not None:
            out[f["name"]] = coerced
    return out or None


def extract_class_metadata(text: str, doc_class: Optional[str]) -> Optional[dict[str, Any]]:
    """Return the class-specific metadata dict (keys = schema field names). None when no schema."""
    if not doc_class or doc_class not in CLASS_INDEX_SCHEMA:
        return None
    schema = CLASS_INDEX_SCHEMA[doc_class]
    return _llm_class_fields(text, doc_class, schema)


def extract_metadata(text: str, doc_class: Optional[str] = None) -> dict:
    empty = {
        "emails": [],
        "phones": [],
        "urls": [],
        "amounts": [],
        "dates": [],
        "identifiers": [],
        "keywords": [],
    }
    if not text:
        if doc_class:
            empty["doc_class"] = doc_class
            empty["class_fields"] = {}
            empty["class_schema"] = CLASS_INDEX_SCHEMA.get(doc_class, [])
        return empty

    # Generic text utilities (regex pattern matching — not AI/ML).
    emails = list(set(EMAIL_RE.findall(text)))
    phones = list(set(PHONE_RE.findall(text)))
    urls = list(set(URL_RE.findall(text)))
    amounts = list(set(MONEY_RE.findall(text)))
    dates = _norm_dates(list(set(DATE_RE.findall(text))))
    identifiers = list(set(ID_RE.findall(text)))

    tokens = re.findall(r"\b[A-Z][a-zA-Z]{3,}\b", text)
    freq: dict[str, int] = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    keywords = [k for k, _ in sorted(freq.items(), key=lambda x: -x[1])[:8]]

    base: dict[str, Any] = {
        "emails": emails,
        "phones": phones,
        "urls": urls,
        "amounts": amounts,
        "dates": dates,
        "identifiers": identifiers,
        "keywords": keywords,
    }

    if doc_class and doc_class in CLASS_INDEX_SCHEMA:
        base["doc_class"] = doc_class
        base["class_schema"] = CLASS_INDEX_SCHEMA[doc_class]
        cls_fields = extract_class_metadata(text, doc_class) or {}
        base["class_fields"] = cls_fields

    llm = _llm_metatags(text)
    if llm:
        base["llm_metatags"] = llm
        sk = llm.get("suggested_keywords")
        if isinstance(sk, list) and sk:
            merged = list(dict.fromkeys(keywords + [str(x) for x in sk if x]))[:20]
            base["keywords"] = merged[:16]
    return base
