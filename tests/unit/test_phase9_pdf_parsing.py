"""Unit tests for Phase 9 structured PDF parsing (Docling/PyMuPDF/Legacy), tables, and figures."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from api import paper_router
from api.deps import get_current_user
from api.main import app
from evaluation.runners.parser_runner import run_parser_eval
from src.research_intelligence_system.agents import extraction_agent
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.rag.pdf_backends import (
    DoclingParser,
    LegacyParser,
    PyMuPDFParser,
    get_pdf_parser,
    table_to_markdown,
)
from src.research_intelligence_system.rag.pdf_parser import parse_pdf_document, parse_pdf_structured
from src.research_intelligence_system.services import redis_service
from tests.fakes import FakeLLM

TWO_COL_FIXTURE = Path("tests/fixtures/two_col_table_paper.pdf")
FIGURE_FIXTURE = Path("tests/fixtures/figure_paper.pdf")


def test_get_pdf_parser_selection_and_markdown_helper() -> None:
    assert isinstance(get_pdf_parser("legacy"), LegacyParser)
    assert isinstance(get_pdf_parser("pymupdf"), PyMuPDFParser)
    assert isinstance(get_pdf_parser("docling"), DoclingParser)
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

    assert len(tables) >= 1
    tbl = tables[0]
    assert tbl.page == 0
    flat = " ".join(" ".join(str(c or "") for c in row) for row in tbl.rows)
    assert "DualColNet" in flat
    assert "73.9" in flat
    assert "SciFact" in flat

    table_chunks = [c for c in chunks if c.metadata.get("type") == "table"]
    assert len(table_chunks) == len(tables)
    assert table_chunks[0].metadata["page"] == 0
    assert table_chunks[0].metadata["page_number"] == 1
    assert "Table 1" in table_chunks[0].metadata["caption"]
    assert "73.9" in table_chunks[0].page_content

    assert "Vaswani" in refs
    assert "Devlin" in refs
    text_chunks = [c for c in chunks if c.metadata.get("type") == "text"]
    assert text_chunks
    for c in text_chunks:
        assert "Vaswani et al." not in c.page_content
        assert "Devlin et al." not in c.page_content


@pytest.mark.asyncio
async def test_embedded_figure_extraction_persistence_and_api_endpoint(
    monkeypatch, fake_redis, tmp_path
) -> None:
    fig_dir = tmp_path / "figs"
    chunks, parsed_doc = await parse_pdf_document(
        str(FIGURE_FIXTURE),
        chat_id="chat-fig",
        paper_id="paper-fig",
        source_filename=FIGURE_FIXTURE.name,
        backend="pymupdf",
        figures_dir=str(fig_dir),
    )

    assert len(parsed_doc.figures) >= 1
    fig = parsed_doc.figures[0]
    assert fig.width >= 80 and fig.height >= 80
    assert "Figure 1" in fig.caption
    assert fig.image_path and Path(fig.image_path).is_file()

    fig_chunks = [c for c in chunks if c.metadata.get("type") == "figure"]
    assert len(fig_chunks) >= 1
    assert "Figure 1" in fig_chunks[0].page_content

    # Verify authenticated figure PNG endpoint + path-containment & ownership checks
    cid = str(uuid.uuid4())
    pid = str(uuid.uuid4())
    fid = str(uuid.uuid4())
    chat_dir = tmp_path / cid / "figures" / pid
    chat_dir.mkdir(parents=True)
    saved_fig = chat_dir / "p1_fig0.png"
    saved_fig.write_bytes(Path(fig.image_path).read_bytes())

    async def _dummy_db():
        yield SimpleNamespace()

    async def _fake_get_redis():
        return fake_redis

    async def _get_chat(_db, req_cid, uid):
        return (
            SimpleNamespace(id=uuid.UUID(req_cid)) if req_cid == cid and uid == "user-a" else None
        )

    async def _get_paper(_db, req_pid):
        return (
            SimpleNamespace(id=uuid.UUID(pid), chat_id=uuid.UUID(cid), filename="paper.pdf")
            if req_pid == pid
            else None
        )

    async def _get_figs(_db, _pid):
        return [
            SimpleNamespace(
                id=uuid.UUID(fid),
                page=1,
                caption=fig.caption,
                width=fig.width,
                height=fig.height,
                image_path=str(saved_fig),
            )
        ]

    monkeypatch.setattr(redis_service, "get_redis", _fake_get_redis)
    monkeypatch.setattr(paper_router, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(paper_router, "get_chat", _get_chat)
    monkeypatch.setattr(paper_router, "get_paper_analysis", _get_paper)
    monkeypatch.setattr(paper_router, "get_paper_figures", _get_figs)
    app.dependency_overrides[get_db] = _dummy_db
    app.dependency_overrides[get_current_user] = lambda: {"sub": "user-a"}

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r_ok = await client.get(f"/api/v1/chats/{cid}/papers/{pid}/figures/{fid}.png")
            assert r_ok.status_code == 200
            assert r_ok.headers["content-type"] == "image/png"
            assert r_ok.content.startswith(b"\x89PNG\r\n\x1a\n")

            app.dependency_overrides[get_current_user] = lambda: {"sub": "user-b"}
            assert (
                await client.get(f"/api/v1/chats/{cid}/papers/{pid}/figures/{fid}.png")
            ).status_code == 404
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_docling_failure_falls_back_gracefully_to_pymupdf(monkeypatch) -> None:
    def _boom(self, _pdf_path: str):
        raise RuntimeError("offline docling weights unavailable")

    monkeypatch.setattr(DoclingParser, "parse", _boom)
    chunks, parsed_doc = await parse_pdf_document(
        str(TWO_COL_FIXTURE),
        chat_id="chat-fb",
        paper_id="paper-fb",
        source_filename=TWO_COL_FIXTURE.name,
        backend="docling",
    )
    assert parsed_doc.parser_name == "pymupdf"
    assert any(c.metadata.get("type") == "table" for c in chunks)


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
async def test_parser_eval_runner_compares_backends() -> None:
    report = await run_parser_eval(
        pdf_paths=[TWO_COL_FIXTURE, FIGURE_FIXTURE],
        backends=["legacy", "pymupdf"],
    )
    assert report["metadata"]["pdf_count"] == 2
    metrics = report["metrics"]
    assert metrics["legacy"]["failure_rate"] == 0.0
    assert metrics["pymupdf"]["failure_rate"] == 0.0
    assert metrics["pymupdf"]["total_tables"] >= 1.0
    assert metrics["pymupdf"]["total_figures"] >= 1.0
    assert metrics["pymupdf"]["avg_ref_chars"] > 0.0
