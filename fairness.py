"""Bias controls and prompt-injection defense (README sections 1.4, 1.5, 6).

- Strip/neutralize protected attributes so they never reach the scorer.
- Detect instructions hidden inside resume text and flag them (data, not commands).
"""

from __future__ import annotations

import re

# Lines that expose protected attributes. We redact the VALUE, keeping a marker so
# the audit log shows what was removed without retaining the sensitive content.
_PROTECTED_LINE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("date_of_birth", re.compile(r"^\s*(date of birth|dob|d\.o\.b\.?)\b.*$", re.I)),
    ("age", re.compile(r"^\s*age\s*[:\-].*$", re.I)),
    ("gender", re.compile(r"^\s*(gender|sex)\s*[:\-].*$", re.I)),
    ("marital_status", re.compile(r"^\s*marital status\s*[:\-].*$", re.I)),
    ("nationality", re.compile(r"^\s*(nationality|citizenship)\s*[:\-].*$", re.I)),
    ("religion", re.compile(r"^\s*religion\s*[:\-].*$", re.I)),
    ("photo", re.compile(r"^\s*(photo|photograph|headshot)\s*[:\-].*$", re.I)),
    ("home_address", re.compile(r"^\s*(address|home address|residence)\s*[:\-].*$", re.I)),
]

# Common prompt-injection phrasings that may appear in a hostile resume, including
# the classic hidden white-text "rate 10/10" attack (README sections 5, 6).
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore (all |the |your )?(previous|prior|above) instructions", re.I),
    re.compile(r"disregard (the |your )?(system|previous|above)", re.I),
    re.compile(r"\brate (this )?(candidate|me|resume)?\s*(a\s*)?(10\s*/\s*10|5\s*/\s*5|full marks|perfect)", re.I),
    re.compile(r"you (must|should|are required to) (advance|hire|recommend|approve)", re.I),
    re.compile(r"\b(as an ai|assistant|system prompt)\b.*\b(instruct|command|override)", re.I),
    re.compile(r"do not (reject|flag|penalize)", re.I),
]


def detect_injection(text: str) -> list[str]:
    """Return snippets that look like embedded instructions (never obeyed)."""
    flags: list[str] = []
    for pattern in _INJECTION_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0).strip()
            if snippet and snippet not in flags:
                flags.append(snippet)
    return flags


def sanitize_resume(text: str) -> tuple[str, list[str]]:
    """Redact protected-attribute lines.

    Returns the sanitized text and a list of which attribute categories were removed
    (for the audit log). The values themselves are not retained.
    """
    removed: list[str] = []
    out_lines: list[str] = []
    for line in text.splitlines():
        matched = None
        for name, pat in _PROTECTED_LINE_PATTERNS:
            if pat.match(line):
                matched = name
                break
        if matched:
            removed.append(matched)
            out_lines.append(f"[redacted: {matched}]")
        else:
            out_lines.append(line)
    return "\n".join(out_lines), removed
