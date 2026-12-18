"""Unit & API tests for Phase 7 source citations, sentence support, and PDF page rendering."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.documents import Document

from api import chat_router, paper_router
from api.deps import get_current_user
from api.main import app
from src.research_intelligence_system.agents import hallucination_detector
from src.research_intelligence_system.core import qa_system
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.rag import pdf_parser, reranker, retriever
from src.research_intelligence_system.services import chat_service, redis_service
from tests.fakes import FakeCrossEncoder, FakeLLM


@pytest.mark.asyncio
async def test_chunk_provenance_includes_ids_and_char_offsets() -> None:
    text = "Abstract\n" + ("SparseSciBERT achieves strong scientific claim verification. " * 12)
    docs = [Document(page_content=text, metadata={"page": 0})]
    chunks = await pdf_parser.create_text_chunks(
        docs,
        chat_id="chat-p7",
        paper_id="paper-p7",
        source_filename="paper.pdf",
    )
    assert len(chunks) >= 1
    first = chunks[0]
    assert first.metadata["page"] == 0
    assert first.metadata["page_number"] == 1
    assert first.metadata["chunk_id"] == "paper-p7:p1:c0"
    assert first.metadata["start_char"] == 0
    assert first.metadata["end_char"] == len(first.page_content)


def test_sanitize_citations_drops_nonexistent_markers() -> None:
    raw = "SparseSciBERT achieves 74.2 F1 [1] and outperforms baselines [9] with [0] gains."
    cleaned = qa_system.sanitize_citations(raw, num_sources=2)
    assert "[1]" in cleaned
    assert "[9]" not in cleaned
    assert "[0]" not in cleaned


@pytest.mark.asyncio
async def test_retrieve_context_with_sources_and_qa_markers(monkeypatch) -> None:
    doc = Document(
        page_content="SparseSciBERT achieves 74.2 F1 on SciFact using sliding window attention.",
        metadata={
            "paper_id": "paper-1",
            "source_filename": "sparsescibert.pdf",
            "page": 3,
            "chunk_id": "paper-1:p4:c0",
        },
    )

    class _FakeBM25:
        def invoke(self, _q: str):
            return [doc]

    async def _fake_get_bm25(_cid: str):
        return _FakeBM25()

    async def _fake_dense(_q: str, k: int = 20, chat_id=None, paper_ids=None):
        return [(doc, 0.92)]

    monkeypatch.setattr(retriever, "_get_bm25", _fake_get_bm25)
    monkeypatch.setattr(retriever, "async_search_with_score", _fake_dense)
    monkeypatch.setattr(retriever, "_get_graph_context", lambda _c, _q: "")
    monkeypatch.setattr(reranker._RerankerModel, "get", classmethod(lambda cls: FakeCrossEncoder()))

    ctx, sources = await retriever.retrieve_context_with_sources("SparseSciBERT SciFact", "chat-1")
    assert "[1] (sparsescibert.pdf, p. 4)" in ctx
    assert len(sources) == 1
    assert sources[0]["paper_id"] == "paper-1"
    assert sources[0]["filename"] == "sparsescibert.pdf"
    assert sources[0]["page"] == 4
    assert sources[0]["chunk_id"] == "paper-1:p4:c0"

    qa_system.invalidate_qa_cache("chat-1")

    async def _fake_gather(_q: str, _cid: str, _web: bool):
        return ctx, sources, "", ""

    monkeypatch.setattr(qa_system, "_gather_context", _fake_gather)
    monkeypatch.setattr(
        qa_system,
        "load_llm",
        lambda _lid: FakeLLM(
            handler=lambda _p: "1. **Result**: Achieves 74.2 F1 [1], unmatched claim [7]."
        ),
    )

    res = await qa_system.run_qa_system("What F1?", "chat-1", "llama-3.1-8b-instant")
    assert "[1]" in res["answer"]
    assert "[7]" not in res["answer"]
    assert res["sources"] == sources


@pytest.mark.asyncio
async def test_hallucination_detector_tracks_best_page_and_chunk_id(monkeypatch) -> None:
    monkeypatch.setattr(hallucination_detector, "_get_model", lambda: FakeCrossEncoder())
    chunks = [
        {
            "text": "SparseSciBERT achieves 74.2 F1 on SciFact claim verification.",
            "page": 3,
            "chunk_id": "p1:p3:c0",
        },
        {
            "text": "Experiments evaluate 256-token sliding windows across biomedical abstracts.",
            "page": 5,
            "chunk_id": "p1:p5:c0",
        },
    ]
    summary = (
        "SparseSciBERT achieves 74.2 F1 on SciFact claim verification. "
        "Completely fabricated observation concerning quantum astrophysics telescopes."
    )
    res = await hallucination_detector.compute_hallucination_score(summary, chunks)
    details = res["sentence_details"]
    assert len(details) == 2
    assert details[0]["is_supported"] is True
    assert details[0]["best_page"] == 3
    assert details[0]["best_chunk_id"] == "p1:p3:c0"
    assert details[1]["is_supported"] is False


@pytest.mark.asyncio
async def test_chat_message_stream_and_pdf_page_endpoint(monkeypatch, fake_redis, tmp_path) -> None:
    cid = str(uuid.uuid4())
    other_cid = str(uuid.uuid4())
    pid = str(uuid.uuid4())
    chat_dir = tmp_path / cid
    chat_dir.mkdir(parents=True)
    pdf_dest = chat_dir / f"{uuid.uuid4().hex}_sample_paper.pdf"
    shutil.copyfile(Path("tests/fixtures/sample_paper.pdf"), pdf_dest)

    async def _dummy_db():
        yield None

    async def _fake_get_redis():
        return fake_redis

    monkeypatch.setattr(redis_service, "get_redis", _fake_get_redis)
    app.dependency_overrides[get_db] = _dummy_db
    app.dependency_overrides[get_current_user] = lambda: {"sub": "user-a"}

    async def _get_chat(_db, req_cid, uid):
        return (
            SimpleNamespace(id=uuid.UUID(req_cid)) if req_cid == cid and uid == "user-a" else None
        )

    async def _get_paper(_db, req_pid):
        if req_pid == pid:
            return SimpleNamespace(
                id=uuid.UUID(pid),
                chat_id=uuid.UUID(cid),
                filename=pdf_dest.name,
            )
        return None

    saved_messages = []

    async def _fake_save_msg(_db, chat_id, role, content, source="", confidence="", sources=None):
        rec = SimpleNamespace(
            role=role,
            content=content,
            source=source,
            confidence=confidence,
            sources=sources or [],
        )
        saved_messages.append(rec)
        return rec

    sources_payload = [
        {
            "index": 1,
            "paper_id": pid,
            "filename": "sample_paper.pdf",
            "page": 1,
            "chunk_id": f"{pid}:p1:c0",
            "snippet": "SparseSciBERT",
            "score": 0.91,
        }
    ]

    async def _fake_run_qa(**_kw):
        return {
            "answer": "1. **Result**: SparseSciBERT improves SciFact [1].",
            "source": "rag",
            "confidence": 0.9,
            "sources": sources_payload,
        }

    async def _fake_stream_qa(**_kw):
        yield "SparseSciBERT improves SciFact [1] [8]."
        yield {"type": "sources", "sources": sources_payload}

    monkeypatch.setattr(chat_router, "get_chat", _get_chat)
    monkeypatch.setattr(paper_router, "get_chat", _get_chat)
    monkeypatch.setattr(paper_router, "get_paper_analysis", _get_paper)
    monkeypatch.setattr(paper_router, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(chat_service, "save_message", _fake_save_msg)
    monkeypatch.setattr(chat_service, "run_qa_system", _fake_run_qa)
    monkeypatch.setattr(chat_service, "stream_qa_with_sources", _fake_stream_qa)

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Non-streaming /message includes sources
            r_msg = await client.post(
                f"/api/v1/chats/{cid}/message",
                json={"message": "What does it show?"},
            )
            assert r_msg.status_code == 200
            assert r_msg.json()["sources"] == sources_payload

            # 2. Streaming /stream emits sources event before [DONE] and sanitizes [8]
            r_stream = await client.post(
                f"/api/v1/chats/{cid}/stream",
                json={"message": "Stream it"},
            )
            assert r_stream.status_code == 200
            assert "event: sources" in r_stream.text
            assert "data: [DONE]" in r_stream.text
            sources_line = [ln for ln in r_stream.text.splitlines() if '"sources":' in ln][0]
            evt_json = json.loads(sources_line.removeprefix("data: "))
            assert evt_json["sources"] == sources_payload
            assert "[1]" in evt_json["answer"]
            assert "[8]" not in evt_json["answer"]

            # 3. Page PNG endpoint renders with highlight and enforces bounds & ownership
            r_png = await client.get(
                f"/api/v1/chats/{cid}/papers/{pid}/page/1.png",
                params={"highlight": "SparseSciBERT"},
            )
            assert r_png.status_code == 200
            assert r_png.headers["content-type"] == "image/png"
            assert r_png.content.startswith(b"\x89PNG\r\n\x1a\n")

            assert (
                await client.get(f"/api/v1/chats/{cid}/papers/{pid}/page/0.png")
            ).status_code == 400
            assert (
                await client.get(f"/api/v1/chats/{cid}/papers/{pid}/page/99.png")
            ).status_code == 404
            assert (
                await client.get(f"/api/v1/chats/{other_cid}/papers/{pid}/page/1.png")
            ).status_code == 404

            app.dependency_overrides[get_current_user] = lambda: {"sub": "user-b"}
            assert (
                await client.get(f"/api/v1/chats/{cid}/papers/{pid}/page/1.png")
            ).status_code == 404
    finally:
        app.dependency_overrides.clear()
