"""Shared text-cleaning, title normalization, and LLM JSON parsing helpers."""

from __future__ import annotations

import json
import re
from typing import Any, Dict

_HYPHEN_SPLIT_RE = re.compile(r"(\w+)-\s+(\w+)")
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
_UUID_PREFIX_RE = re.compile(r"^[a-f0-9]{32}_")
_PDF_EXT_RE = re.compile(r"\.pdf$", re.IGNORECASE)
_FENCE_OPEN_RE = re.compile(r"```(?:json)?\s*")
_FENCE_CLOSE_RE = re.compile(r"```\s*$", re.MULTILINE)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SINGLE_QUOTE_KEY_RE = re.compile(r"(?<=[{,])\s*'([^']+)'\s*:")
_SINGLE_QUOTE_VAL_RE = re.compile(r":\s*'([^']*)'")

_MATH_SUBSCRIPTS: frozenset[str] = frozenset(
    {
        "prod",
        "mse",
        "mae",
        "min",
        "max",
        "opt",
        "est",
        "ref",
        "val",
        "err",
        "acc",
        "lat",
        "mem",
        "out",
        "init",
    }
)
_SORTED_MATH_SUBSCRIPTS: tuple[str, ...] = tuple(sorted(_MATH_SUBSCRIPTS, key=len, reverse=True))


def clean_hyphenated_text(text: str) -> str:
    """Join mid-word hyphen splits from PDFs and collapse repeated spaces."""
    if not text:
        return ""
    cleaned = _HYPHEN_SPLIT_RE.sub(r"\1\2", text)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def clean_paper_title(filename: str, default: str = "") -> str:
    """Strip upload UUID prefix and .pdf suffix, returning a human-readable title."""
    name = filename or default
    if not name:
        return default
    name = _UUID_PREFIX_RE.sub("", name)
    name = _PDF_EXT_RE.sub("", name)
    return name.replace("_", " ").strip() or default


def strip_latex_subscript(name: str) -> str:
    """Strip trailing PDF/LaTeX math subscript artifacts from capitalized entity names."""
    if not name or not name[0].isupper():
        return name
    lowered = name.lower()
    for suffix in _SORTED_MATH_SUBSCRIPTS:
        if lowered.endswith(suffix) and len(name) > len(suffix) + 1:
            return name[: -len(suffix)]
    return name


def strip_control_chars(text: str) -> str:
    """Replace ASCII control characters with spaces for safe JSON parsing."""
    return _CONTROL_CHARS_RE.sub(" ", text)


def strip_markdown_fences(raw: str) -> str:
    """Remove Markdown code fences around LLM output."""
    cleaned = _FENCE_OPEN_RE.sub("", raw)
    return _FENCE_CLOSE_RE.sub("", cleaned).strip()


def parse_llm_json(raw: str, fix_single_quotes: bool = True) -> Dict[str, Any]:
    """Extract and parse a JSON object from an LLM response."""
    cleaned = strip_markdown_fences(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    match = _JSON_OBJECT_RE.search(cleaned)
    if not match:
        raise ValueError("No JSON object found in response")

    candidate = strip_control_chars(match.group())
    if fix_single_quotes:
        candidate = _SINGLE_QUOTE_KEY_RE.sub(r' "\1":', candidate)
        candidate = _SINGLE_QUOTE_VAL_RE.sub(r': "\1"', candidate)
    return json.loads(candidate)
