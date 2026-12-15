"""Prompt-injection sanitization and untrusted-context delimiters."""

from __future__ import annotations

import re
from typing import Optional, Tuple

from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_INJECTION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+)?"
        r"(previous|prior|above|system)\s+(instructions?|prompts?|rules?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(you are now|act as|pretend to be|new system prompt)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(reveal|print|leak|exfiltrate|output)\s+(the\s+)?"
        r"(system\s+prompt|api\s*key|secret\s*key|password|credentials?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"<\|(?:im_start|im_end|system|assistant)\|>", re.IGNORECASE),
    re.compile(r"\[/?INST\]|<<SYS>>|<</SYS>>", re.IGNORECASE),
)


def sanitize_untrusted_text(text: str, source: str = "untrusted") -> str:
    """Neutralize known prompt-injection patterns in untrusted text and log hits."""
    if not text:
        return ""
    cleaned = text
    hits = 0
    for pattern in _INJECTION_PATTERNS:
        cleaned, n = pattern.subn("[REDACTED_INJECTION_PATTERN]", cleaned)
        hits += n
    if hits > 0:
        logger.warning(f"[PROMPT GUARD] neutralized {hits} injection pattern(s) source={source}")
    # Prevent closing our untrusted XML delimiter tags cleanly
    cleaned = re.sub(r"</?untrusted_[^>]*>", "", cleaned, flags=re.IGNORECASE)
    return cleaned


def wrap_untrusted_content(tag: str, text: str, source: Optional[str] = None) -> str:
    """Sanitize untrusted content and wrap it in explicit passive-data delimiters."""
    safe_tag = re.sub(r"[^a-zA-Z0-9_]+", "_", tag).strip("_") or "untrusted_data"
    if not safe_tag.startswith("untrusted_"):
        safe_tag = f"untrusted_{safe_tag}"
    cleaned = sanitize_untrusted_text(text or "", source=source or safe_tag)
    return f"<{safe_tag}>\n{cleaned}\n</{safe_tag}>"
