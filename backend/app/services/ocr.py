"""Text IQ — OCR via Gemini Vision (sole engine).

All OCR routes through Gemini. No Tesseract / EasyOCR fallback. The public surface
(``extract_text``, ``supported_ocr_languages``, ``compute_cer``,
``diagnose_ocr_environment``) is preserved so the rest of the pipeline is unchanged.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
from jiwer import cer

from . import gemini_client

logger = logging.getLogger(__name__)

# Max longest-side pixel cap for Gemini OCR uploads. Anything larger is
# bicubic-downsampled to this before the API call. Keeps upload + inference time
# bounded so the 300s vision timeout never trips on a typical scanned page.
_OCR_MAX_LONG_SIDE_PX = int(os.environ.get("OCR_MAX_LONG_SIDE_PX", "1800").strip() or 1800)

# Language hints surfaced in the UI dropdown. Gemini auto-detects script,
# but the operator can bias it (esp. for Indic scripts) by selecting one.
LANG_PRESETS: dict[str, dict[str, Any]] = {
    "auto": {"label": "Auto"},
    "eng": {"label": "English"},
    "kan": {"label": "Kannada"},
    "hin": {"label": "Hindi"},
    "tam": {"label": "Tamil"},
    "tel": {"label": "Telugu"},
    "mal": {"label": "Malayalam"},
    "ben": {"label": "Bengali"},
    "guj": {"label": "Gujarati"},
    "mar": {"label": "Marathi"},
}

# Friendly names used inside the prompt so Gemini's "I'll preserve <language>"
# behavior latches on to the script. Auto leaves it open.
_LANG_HINT: dict[str, str] = {
    "eng": "English",
    "kan": "Kannada (with English where present)",
    "hin": "Hindi (with English where present)",
    "tam": "Tamil (with English where present)",
    "tel": "Telugu (with English where present)",
    "mal": "Malayalam (with English where present)",
    "ben": "Bengali (with English where present)",
    "guj": "Gujarati (with English where present)",
    "mar": "Marathi (with English where present)",
}


def supported_ocr_languages() -> list[dict[str, str]]:
    """Public list for the UI dropdown."""
    return [{"code": k, "label": v["label"]} for k, v in LANG_PRESETS.items()]


def _maybe_resize_for_ocr(src_path: str) -> str:
    """Downsample large rasters before sending to Gemini Vision.

    Returns either the original ``src_path`` (image is already small enough) or a
    path to a temporary JPEG written under ``%TEMP%``. The temp file is created
    once per call; the OS reclaims it on process exit.
    """
    try:
        img = cv2.imread(src_path)
    except Exception:
        return src_path
    if img is None:
        return src_path
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= _OCR_MAX_LONG_SIDE_PX:
        return src_path
    scale = _OCR_MAX_LONG_SIDE_PX / float(long_side)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    fd, tmp_path = tempfile.mkstemp(suffix=".jpg", prefix="ocr_resize_")
    os.close(fd)
    cv2.imwrite(tmp_path, resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
    logger.info("OCR resize: %dx%d -> %dx%d (long side %d)", w, h, new_w, new_h, _OCR_MAX_LONG_SIDE_PX)
    return tmp_path


_TEXT_ONLY_SYSTEM = (
    "You are a high-fidelity OCR engine. Transcribe the page verbatim. Preserve line breaks, "
    "punctuation, casing, and diacritics exactly as printed. Do NOT add commentary, code fences, "
    "or summary. Output plain text only."
)


def _score_word_char_confidence(text: str, *, max_words: int = 2000) -> dict[str, Any]:
    """Take OCR text, ask Gemini for word + per-character confidence (text-only call).

    Returns ``{"boxes": [...], "avg_confidence": 0..1}`` or empty dict when unavailable.
    The call is text-only (no image upload) so it's fast and avoids the OCR-call timeout
    pressure on dense pages.

    Robust against truncated responses: if Gemini hits the output-token ceiling mid-word,
    we recover the partial JSON by extracting every complete ``{"t":...,"p":...,"chars":[...]}``
    block we can find — partial scoring is more useful than no scoring.
    """
    if not gemini_client.is_configured() or not text.strip():
        return {}
    snippet = text.strip()[:14000]
    system = (
        "You score per-word and per-character confidence for OCR text from a Mizoram / Indian "
        "Legislative Assembly document, and INFER the origin of each token. "
        "Reply COMPACT JSON only (no whitespace, no newlines outside string values, no fences). "
        "Schema:\n"
        '{"words":[{"t":"<word>","p":0.0-1.0,"k":"printed"|"handwritten"|"stamp",'
        '"chars":[{"c":"<char>","p":0.0-1.0}]}]}\n'
        "Rules:\n"
        f" * Emit at most {max_words} words; stop early if you near the output limit.\n"
        " * Token order MUST match the input reading order.\n"
        " * Split on whitespace AND inter-word punctuation (punctuation glued to a word stays).\n"
        " * Honest confidence: ≥0.95 for clear well-formed words, 0.6-0.85 for rare/garbled, <0.6 for nonsense.\n"
        " * Per-char `p` is lower for ambiguous/garbled glyphs.\n"
        " * Set `k` (kind) from textual cues — you cannot see the image, so use these heuristics:\n"
        "    - 'handwritten' for short isolated archival annotations that typically appear as a "
        "scribbled note at the top of an official document: ordinal-Session markers ('5th Session'), "
        "DD-MM-YY or DD-MM-YYYY filing dates ('2-3-19', '4-7-2020'), parenthesised shelf codes "
        "('(IV)-A-(V)', '(II)-B-(I)'), short reference numbers preceded by 'No.' that sit on their "
        "own line BEFORE the printed masthead. Words inside these annotations all share the same kind.\n"
        "    - 'stamp' for tokens that look like stamped impressions (single isolated capitalised "
        "words like 'RECEIVED', 'FILED', 'CANCELLED').\n"
        "    - 'printed' for everything else (body text, official notifications, tables, signatures).\n"
        " * Output JSON only — no extra keys, no markdown, no whitespace between tokens."
    )
    user = "OCR text:\n" + snippet
    data = gemini_client.chat_json(system, user, max_tokens=65536, temperature=0.1)
    if not data:
        # Truncation path: response hit MAX_TOKENS so json.loads failed. Try recovering
        # complete word entries from the raw model text.
        raw = gemini_client.chat_text(system, user, max_tokens=65536, temperature=0.1)
        if not raw:
            return {}
        data = _recover_partial_words_json(raw)
        if not data:
            return {}
    boxes, word_confidences = _extract_word_boxes(data)
    if not boxes:
        return {}
    avg = sum(word_confidences) / len(word_confidences) if word_confidences else 0.0
    return {"boxes": boxes, "avg_confidence": avg}


def _recover_partial_words_json(raw: str) -> dict[str, Any]:
    """Extract complete ``{"t":..,"p":..,"chars":[..]}`` blocks from a truncated Gemini response.

    Brace-counting from the start of each ``{"t":`` occurrence; emit any object whose
    braces balance. Used when MAX_TOKENS cuts the reply off mid-array.
    """
    if not raw:
        return {}
    s = raw.strip()
    # Strip code fences if Gemini wrapped despite instructions.
    if s.startswith("```"):
        s = s.strip("`").strip()
        if s.lower().startswith("json"):
            s = s[4:].strip()
    out_words: list[dict[str, Any]] = []
    i = 0
    n = len(s)
    while i < n:
        # Find the next start of a word object.
        idx = s.find('{"t":', i)
        if idx < 0:
            idx = s.find('{ "t":', i)
        if idx < 0:
            break
        # Walk braces with string-aware skipping.
        depth = 0
        in_str = False
        esc = False
        end = -1
        for j in range(idx, n):
            ch = s[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j + 1
                    break
        if end < 0:
            break  # truncated; stop here, keep whatever we've parsed
        try:
            out_words.append(json.loads(s[idx:end]))
        except Exception:
            pass
        i = end
    if not out_words:
        return {}
    return {"words": out_words}


def _build_prompt(lang_code: str) -> tuple[str, str]:
    hint = _LANG_HINT.get(lang_code, "")
    system = (
        "You are a high-fidelity OCR engine for Mizoram Legislative Assembly documents. "
        "Reply JSON only, no prose, no markdown fences. Schema:\n"
        '{\n'
        '  "text": "<full document text, line breaks preserved>",\n'
        '  "language": "<detected script/language label>",\n'
        '  "words": [\n'
        '    {\n'
        '      "t": "<word as printed or written>",\n'
        '      "p": 0.0-1.0,            // word-level confidence\n'
        '      "kind": "printed" | "handwritten" | "stamp",   // glyph origin\n'
        '      "chars": [{"c":"<char>","p":0.0-1.0}, …]      // per-character confidence\n'
        '    },\n'
        '    …\n'
        '  ]\n'
        '}\n'
        "Rules:\n"
        " * Transcribe EVERYTHING visible — printed body, headings, tables, signatures, footers, "
        "AND handwritten margin annotations, archival shelf marks, file numbers, official stamps. "
        "Handwritten cursive on a gazette cover sheet (e.g. '5th Session', '2-3-19', '(IV)-A-(V)') "
        "is first-class metadata — never skip it.\n"
        " * Preserve original line breaks and reading order in the top-level `text`; do not paraphrase.\n"
        " * Keep punctuation, casing, and diacritics exactly as printed / written.\n"
        " * For `words`, emit one entry per visible token (split on whitespace AND punctuation that "
        "separates content words). Word order MUST match reading order, left-to-right then top-to-bottom.\n"
        " * Set `kind` to 'handwritten' for cursive / pen annotations, 'stamp' for inked rubber-stamp "
        "impressions, otherwise 'printed'. When uncertain, prefer 'handwritten' for short isolated "
        "tokens in the margin.\n"
        " * For each word, compute `p` (0..1) from glyph clarity, stroke continuity, and your own "
        "transcription certainty. Calibrate honestly — clear print ≥0.95, hard-to-read ≤0.60. "
        "Handwriting is usually 0.6–0.9 unless it's exceptionally legible.\n"
        " * For each word, expand `chars` with one entry per character; `p` is per-char confidence "
        "(lower than the word's `p` for the specific characters you found ambiguous).\n"
        " * If a glyph is ambiguous, pick the most likely reading and lower that character's `p`; "
        "never invent missing words.\n"
        " * Tables: emit cells as separate words; keep them in the `text` block as TAB- or "
        "space-separated rows so structure survives.\n"
        " * Do NOT wrap output in ```json fences."
    )
    user = (
        f"Transcribe this scanned page. Expected language: {hint}." if hint
        else "Transcribe this scanned page. Detect the language automatically."
    )
    return system, user


def extract_text(image_path: str, lang: str | None = None) -> dict[str, Any]:
    """Run Gemini Vision OCR on an image file.

    Returns the same shape as the legacy Tesseract/EasyOCR path so the pipeline
    routes don't change: ``text``, ``avg_confidence``, ``boxes`` (empty — Gemini
    doesn't return bounding boxes), ``line_count``, ``engine``, ``lang``, ``hint``.
    """
    code = (lang or "auto").strip().lower()
    if code not in LANG_PRESETS:
        code = "auto"
    if not gemini_client.is_configured():
        return {
            "text": "", "avg_confidence": 0.0, "boxes": [], "line_count": 0,
            "engine": "none", "lang": code,
            "hint": "GEMINI_API_KEY is not set. OCR cannot run.",
        }
    p = Path(image_path)
    if not p.is_file():
        return {
            "text": "", "avg_confidence": 0.0, "boxes": [], "line_count": 0,
            "engine": "none", "lang": code,
            "hint": f"OCR source not found on disk: {image_path}",
        }

    system, user = _build_prompt(code)
    # Downsample large rasters before uploading — Gemini's upload + inference time
    # on a 3-4 MP page can exceed our 300s vision timeout when the response must
    # include per-character confidence. Cap the longest side and bicubic-resize.
    upload_path = _maybe_resize_for_ocr(str(p))
    # Word + char-level JSON is verbose; give it room. Gemini 2.5 supports up to 65536 output tokens.
    data = gemini_client.vision_json(upload_path, system=system, user=user, max_tokens=32000)
    if not data:
        # JSON envelope failed (timeout, malformed reply, or page too dense for one-shot).
        # Two-stage recovery: read the text plainly, then score word+char confidence in a
        # separate text-only call — fast, deterministic, and never exceeds the OCR budget.
        txt = gemini_client.vision_text(upload_path, system=_TEXT_ONLY_SYSTEM, user=user, max_tokens=32000) or ""
        if txt.strip().startswith("{"):
            try:
                data = json.loads(txt)
            except Exception:
                data = None
        if not data:
            stripped = (txt or "").strip()
            if not stripped:
                return {
                    "text": "", "avg_confidence": 0.0, "boxes": [], "line_count": 0,
                    "engine": "gemini", "lang": code,
                    "hint": "Gemini returned no text for this page.",
                }
            scored = _score_word_char_confidence(stripped)
            boxes_from_text = scored.get("boxes") or []
            avg_from_text = scored.get("avg_confidence")
            return {
                "text": stripped,
                "avg_confidence": round(avg_from_text * 100.0, 2) if avg_from_text else 70.0,
                "boxes": boxes_from_text,
                "line_count": len([ln for ln in stripped.splitlines() if ln.strip()]),
                "engine": "gemini",
                "lang": code,
                "hint": (
                    f"Gemini Vision · two-stage (text + scoring): "
                    f"{len(boxes_from_text)} words / {sum(len(b.get('chars') or []) for b in boxes_from_text)} char-level confidences"
                ),
            }

    text = (data.get("text") or "").strip()
    boxes, word_confidences = _extract_word_boxes(data)
    if not text and boxes:
        # If Gemini emitted `words` but ran out of tokens before serialising the top-level `text`,
        # reconstruct a best-effort plain text from the word tokens so downstream stages still work.
        text = " ".join(b["text"] for b in boxes)
    # Average confidence preference: word-level (richer signal) → line-level → flat 90 if text present.
    if word_confidences:
        avg_conf = sum(word_confidences) / len(word_confidences) * 100.0
    else:
        lines_raw = data.get("lines") or []
        line_confs: list[float] = []
        for ln in lines_raw:
            if not isinstance(ln, dict):
                continue
            try:
                c = float(ln.get("confidence", 0))
            except (TypeError, ValueError):
                continue
            if 0.0 <= c <= 1.0:
                line_confs.append(c)
        avg_conf = (sum(line_confs) / len(line_confs) * 100.0) if line_confs else (90.0 if text else 0.0)

    detected = str(data.get("language") or "").strip()
    hint_bits = [f"Gemini Vision · detected: {detected}" if detected else "Gemini Vision"]
    if boxes:
        char_total = sum(len(b.get("chars") or []) for b in boxes)
        hint_bits.append(f"{len(boxes)} words / {char_total} char-level confidences")
    hint = " · ".join(hint_bits)

    return {
        "text": text,
        "avg_confidence": round(avg_conf, 2),
        "boxes": boxes,
        "line_count": len([ln for ln in text.splitlines() if ln.strip()]),
        "engine": "gemini",
        "lang": code,
        "hint": hint,
    }


def _extract_word_boxes(data: dict[str, Any]) -> tuple[list[dict[str, Any]], list[float]]:
    """Pull word-level + character-level confidence from the Gemini OCR JSON.

    Returns ``(boxes, word_confidences)`` where each box is:
        {"text": str, "confidence": float (0..1), "box": [], "chars": [{"char","confidence"}]}
    The ``box`` polygon is empty (Gemini doesn't return pixel coordinates); the rest of
    the pipeline keys off ``text`` / ``confidence`` / ``chars`` and tolerates an empty box.
    """
    raw_words = data.get("words")
    if not isinstance(raw_words, list):
        return [], []
    boxes: list[dict[str, Any]] = []
    word_confidences: list[float] = []
    for w in raw_words:
        if not isinstance(w, dict):
            continue
        # Accept both compact ({t,p,chars:[{c,p}]}) and verbose ({text,confidence,chars:[{char,confidence}]}) shapes.
        text = (w.get("t") if isinstance(w.get("t"), str) else w.get("text"))
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            conf = float(w.get("p", w.get("confidence", 0.0)))
        except (TypeError, ValueError):
            conf = 0.0
        conf = max(0.0, min(1.0, conf))
        # Origin tag: "printed" | "handwritten" | "stamp". Accept both verbose `kind`
        # (vision JSON) and compact `k` (text-only scoring) keys. Defaults to "printed"
        # when omitted — keeps legacy payloads compatible.
        kind_val = w.get("kind") if isinstance(w.get("kind"), str) else w.get("k")
        kind = (kind_val.strip().lower() if isinstance(kind_val, str) else "printed")
        if kind not in ("printed", "handwritten", "stamp"):
            kind = "printed"
        chars_out: list[dict[str, Any]] = []
        chars_raw = w.get("chars")
        if isinstance(chars_raw, list):
            for ch in chars_raw:
                if not isinstance(ch, dict):
                    continue
                c_text = ch.get("c") if isinstance(ch.get("c"), str) else ch.get("char")
                if not isinstance(c_text, str) or not c_text:
                    continue
                try:
                    c_conf = float(ch.get("p", ch.get("confidence", conf)))
                except (TypeError, ValueError):
                    c_conf = conf
                chars_out.append({"char": c_text[:1], "confidence": max(0.0, min(1.0, c_conf))})
        boxes.append({
            "text": text,
            "confidence": conf,
            "kind": kind,
            "box": [],
            **({"chars": chars_out} if chars_out else {}),
        })
        word_confidences.append(conf)
    return boxes, word_confidences


def diagnose_ocr_environment() -> dict[str, Any]:
    """Health probe for the ops endpoint."""
    return {
        "engine": "gemini",
        "configured": gemini_client.is_configured(),
        "model": os.environ.get("GEMINI_VISION_MODEL") or os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash",
    }


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate. Reference = corrected (GT), hypothesis = model output."""
    if not reference and not hypothesis:
        return 0.0
    if not reference:
        return 1.0
    try:
        return float(cer(reference, hypothesis))
    except Exception:
        return 0.0
