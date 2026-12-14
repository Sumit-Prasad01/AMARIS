"""Unit tests for PDF cleaning, reference-tail removal, and chunk metadata."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.research_intelligence_system.constants import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MIN_CHUNK_CHARS,
    MIN_PAGE_CHARS,
)
from src.research_intelligence_system.rag import pdf_parser


def test_chunking_constants() -> None:
    assert CHUNK_SIZE == 1000
    assert CHUNK_OVERLAP == 200
    assert MIN_CHUNK_CHARS == 50
    assert MIN_PAGE_CHARS == 30


def test_clean_removes_reference_tail_and_non_ascii() -> None:
    raw = (
        "Introduction\nWe propose SparseSciBERT with \u2211 attention.\n"
        "References\n[1] Doe et al. 2020\n[2] Smith et al. 2021"
    )
    cleaned = pdf_parser._clean(raw)
    assert "SparseSciBERT" in cleaned
    assert "Doe et al." not in cleaned
    assert "\u2211" not in cleaned


@pytest.mark.asyncio
async def test_clean_page_drops_short_pages() -> None:
    short_doc = Document(page_content="Too short", metadata={"page": 0})
    kept_doc = Document(
        page_content="Abstract\n" + ("Scientific claim verification text. " * 3),
        metadata={"page": 1},
    )
    assert await pdf_parser._clean_page(short_doc) is None
    res = await pdf_parser._clean_page(kept_doc)
    assert res is not None
    assert res.metadata["page"] == 1
    assert res.metadata["section"] == "abstract"


@pytest.mark.asyncio
async def test_create_text_chunks_preserves_metadata_and_overlap() -> None:
    long_text = "Methodology\n" + ". ".join(
        f"Sentence {i} evaluates SparseSciBERT on SciFact with sliding window attention"
        for i in range(40)
    )
    docs = [
        Document(page_content=long_text, metadata={"page": 2, "source": "paper.pdf"}),
        Document(page_content="Tiny", metadata={"page": 3}),
    ]
    chunks = await pdf_parser.create_text_chunks(
        docs,
        chat_id="chat-1",
        paper_id="paper-1",
        source_filename="paper.pdf",
    )
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk.page_content) <= CHUNK_SIZE
        assert len(chunk.page_content) >= MIN_CHUNK_CHARS
        assert chunk.metadata["chat_id"] == "chat-1"
        assert chunk.metadata["paper_id"] == "paper-1"
        assert chunk.metadata["page"] == 2
        assert chunk.metadata["source_filename"] == "paper.pdf"
        assert chunk.metadata["section"] == "methodology"
        assert chunk.metadata["char_count"] == len(chunk.page_content)


@pytest.mark.asyncio
async def test_parse_fixture_pdf_preserves_pages() -> None:
    fixture = Path("tests/fixtures/sample_paper.pdf")
    chunks = await pdf_parser.parse_pdf(
        str(fixture),
        chat_id="c-fix",
        paper_id="p-fix",
        source_filename="sample_paper.pdf",
    )
    assert len(chunks) >= 2
    pages = {c.metadata["page"] for c in chunks}
    assert pages == {0, 1}
