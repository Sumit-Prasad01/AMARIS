"""Unit tests for QA confidence scoring, formatting, and chat history helpers."""

from __future__ import annotations

from src.research_intelligence_system.core import qa_system
from src.research_intelligence_system.services import chat_service


def test_compute_confidence_ranges() -> None:
    assert qa_system._compute_confidence("q", "", "", "") == 0.1
    high = qa_system._compute_confidence(
        "SparseSciBERT SciFact F1",
        "SparseSciBERT achieves 74.2 F1 on SciFact " * 30,
        "Web result about SparseSciBERT",
        "Paper summary with models and datasets " * 5,
    )
    assert 0.7 <= high <= 1.0


def test_fix_formatting_and_is_good() -> None:
    raw = "Results:1. **First** point.Second sentence."
    fixed = qa_system._fix_formatting(raw)
    assert "\n\n1. **First**" in fixed
    assert ". Second sentence." in fixed

    assert qa_system._is_good("Could not find this in the paper, not found.") is False
    assert qa_system._is_good("Too short") is False
    assert qa_system._is_good("SparseSciBERT achieves 74.2 F1 on SciFact across splits.") is True


def test_chat_service_history_and_query_building() -> None:
    msgs = [
        {"role": "user", "content": "What model is proposed?"},
        {"role": "assistant", "content": "A" * 400},
        {"role": "user", "content": "   "},
    ]
    history = chat_service._build_history(msgs)
    assert "USER: What model is proposed?" in history
    assert "ASSISTANT: " + ("A" * 300) + "…" in history

    q_plain = chat_service._build_query("", "What dataset?")
    assert q_plain == "What dataset?"

    q_ctx = chat_service._build_query(history, "How does it perform?")
    assert "Previous conversation:" in q_ctx
    assert "Current question: How does it perform?" in q_ctx
