"""Unit tests for Phase 9 structured PDF parsing, table extraction, and reference splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from evaluation.runners.parser_runner import run_parser_eval
from src.research_intelligence_system.agents import extraction_agent
from src.research_intelligence_system.rag.pdf_backends import (
    LegacyParser,
    PyMuPDFParser,
    get_pdf_parser,
    table_to_markdown,
)
from src.research_intelligence_system.rag.pdf_parser import parse_pdf_structured
from tests.fakes import FakeLLM

TWO_COL_FIXTURE = Path("tests/fixtures/two_col_table_paper.pdf")


def test_get_pdf_parser_selection_and_markdown_helper() -> None:
    assert isinstance(get_pdf_parser("legacy"), LegacyParser)
    assert isinstance(get_pdf_parser("pymupdf"), PyMuPDFParser)
    assert isinstance(get_pdf_parser("unknown_backend"), PyMuPDFParser)

    md = table_to_markdown([["Model", "F1"], ["BM25", "61.5"], ["DualColNet", "73.9"]])
    assert "| Model | F1 |" in md
    assert "| --- | --- |" in md
    assert "| DualColNet | 73.9 |" in md


@pytest.mark.asyncio
async def test_pymupdf_two_col_table_and_references_extraction() -> None:
    chunks, tables, refs = await parse_pdf_structured(
        str(TWO_COL_FIXTURE),
        chat_id="chat-p9",
        paper_id="paper-p9",
        source_filename=TWO_COL_FIXTURE.name,
        backend="pymupdf",
    )

    # Results table extracted with correct rows and page
    assert len(tables) >= 1
    tbl = tables[0]
    assert tbl.page == 0
    flat = " ".join(" ".join(str(c or "") for c in row) for row in tbl.rows)
    assert "DualColNet" in flat
    assert "73.9" in flat
    assert "SciFact" in flat

    # Dedicated chunk with type=table and page metadata
    table_chunks = [c for c in chunks if c.metadata.get("type") == "table"]
    assert len(table_chunks) == len(tables)
    assert table_chunks[0].metadata["page"] == 0
    assert table_chunks[0].metadata["page_number"] == 1
    assert "Table 1" in table_chunks[0].metadata["caption"]
    assert "73.9" in table_chunks[0].page_content

    # References preserved separately and excluded from embedded chunks
    assert "Vaswani" in refs
    assert "Devlin" in refs
    text_chunks = [c for c in chunks if c.metadata.get("type") != "table"]
    assert text_chunks
    for c in text_chunks:
        assert "Vaswani et al." not in c.page_content
        assert "Devlin et al." not in c.page_content


@pytest.mark.asyncio
async def test_legacy_parser_preserves_references_without_tables() -> None:
    chunks, tables, refs = await parse_pdf_structured(
        str(TWO_COL_FIXTURE),
        chat_id="chat-leg",
        paper_id="paper-leg",
        source_filename=TWO_COL_FIXTURE.name,
        backend="legacy",
    )
    assert chunks
    assert tables == []
    assert "Vaswani" in refs


@pytest.mark.asyncio
async def test_extraction_agent_receives_results_tables(monkeypatch) -> None:
    fake_llm = FakeLLM()

    async def _noop_wait(*_a, **_kw) -> None:
        return None

    monkeypatch.setattr(extraction_agent, "_get_llm", lambda _lid: fake_llm)
    monkeypatch.setattr(extraction_agent, "wait_for_groq", _noop_wait)

    sections = {
        "abstract": "We propose DualColNet for scientific claim verification.",
        "results": "DualColNet improves over SciBERT.",
        "tables": "Table 1: Benchmark results\n| Model | F1 |\n| --- | --- |\n| DualColNet | 73.9 |",
    }
    res = await extraction_agent.ExtractionAgent().extract("paper-p9", sections)
    assert "models" in res
    assert fake_llm.calls
    assert "RESULTS TABLES:" in fake_llm.calls[0]
    assert "73.9" in fake_llm.calls[0]


@pytest.mark.asyncio
async def test_parser_eval_runner_compares_legacy_and_pymupdf() -> None:
    report = await run_parser_eval(pdf_paths=[TWO_COL_FIXTURE])
    assert report["metadata"]["pdf_count"] == 1
    metrics = report["metrics"]
    assert metrics["legacy"]["failure_rate"] == 0.0
    assert metrics["pymupdf"]["failure_rate"] == 0.0
    assert metrics["pymupdf"]["total_tables"] >= 1.0
    assert metrics["pymupdf"]["avg_ref_chars"] > 0.0
    assert "pymupdf" in report["markdown"]
