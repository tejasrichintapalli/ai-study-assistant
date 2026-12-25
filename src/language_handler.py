"""Language detection and grounded fallback helpers for English and Telugu."""

from __future__ import annotations

import re

DEFAULT_NOT_FOUND_MESSAGE = "not found in your notes"
TELUGU_NOT_FOUND_MESSAGE = "మీ నోట్స్‌లో ఇది కనుగొనబడలేదు"

_TELUGU_CHAR_RE = re.compile(r"[\u0c00-\u0c7f]")
_ALPHA_SCRIPT_RE = re.compile(r"[a-zA-Z\u0c00-\u0c7f]")


def detect_language(text: str) -> str:
    """Detect whether text is primarily Telugu ('te') or English ('en').

    Handles mixed queries such as 'RAG అంటే ఏమిటి?' by classifying text as 'te'
    when at least 2 Telugu codepoints make up >= 15% of English/Telugu characters.
    """
    if not text or not text.strip():
        return "en"

    telugu_count = len(_TELUGU_CHAR_RE.findall(text))
    if telugu_count == 0:
        return "en"

    total_script_chars = len(_ALPHA_SCRIPT_RE.findall(text))
    if total_script_chars == 0:
        return "en"

    if telugu_count >= 2 and (telugu_count / total_script_chars) >= 0.15:
        return "te"
    return "en"


def language_display_name(language_code: str) -> str:
    """Return a human-readable language name for prompts and UI."""
    return "Telugu" if language_code == "te" else "English"


def get_not_found_message(language_code: str) -> str:
    """Return the localized 'not found in your notes' refusal message."""
    if language_code == "te":
        return TELUGU_NOT_FOUND_MESSAGE
    return DEFAULT_NOT_FOUND_MESSAGE


def is_not_found_response(
    answer: str,
    not_found_message: str = DEFAULT_NOT_FOUND_MESSAGE,
) -> bool:
    """Return True if a model answer represents the 'not found' refusal."""
    normalized = answer.strip().strip(".!\"'` ").lower()
    if not normalized:
        return True

    target = not_found_message.strip().strip(".!\"'` ").lower()
    known_variants = {
        target,
        DEFAULT_NOT_FOUND_MESSAGE.lower(),
        TELUGU_NOT_FOUND_MESSAGE.lower(),
    }
    return normalized in known_variants
