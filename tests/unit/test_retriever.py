"""Unit tests for RRF fusion, section inference, and hybrid retrieval."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from src.research_intelligence_system.constants import RRF_K
from src.research_intelligence_system.rag import reranker, retriever
from tests.fakes import FakeCrossEncoder


def test_rrf_fuse_blends_ranks_with_k60() -> None:
    assert RRF_K == 60
    d1 = Document(page_content="Doc one shared across dense and bm25", metadata={"paper_id": "p1"})
    d2 = Document(page_content="Doc two only top dense", metadata={"paper_id": "p1"})
    d3 = Document(page_content="Doc three only top bm25", metadata={"paper_id": "p2"})

    # d1 is rank 1 in dense (1/62) + rank 1 in bm25 (1/62) = 2/62 > 1/61
    fused = retriever._rrf_fuse(
        dense=[(d2, 0.9), (d1, 0.8)],
        bm25=[d3, d1],
    )
    assert fused[0].page_content == d1.page_content
    assert len(fused) == 3


def test_infer_section_and_entity_extraction() -> None:
    assert retriever._infer_section("What methodology is used?") == "methodology"
    assert retriever._infer_section("What results were reported?") == "results"
    assert retriever._infer_section("Tell me something general") is None

    entities = retriever._extract_query_entities("How does SparseSciBERT compare on SciFact?")
    assert "SparseSciBERT" in entities
    assert "SciFact" in entities


@pytest.mark.asyncio
async def test_retrieve_documents_async_filters_paper_ids_and_reranks(monkeypatch) -> None:
    doc_p1 = Document(
        page_content="SparseSciBERT achieves 74.2 F1 on SciFact.",
        metadata={"paper_id": "p1"},
    )
    doc_p2 = Document(
        page_content="GraphFormer achieves 75.6 accuracy on OGBN-Arxiv.",
        metadata={"paper_id": "p2"},
    )

    class _FakeBM25:
        def invoke(self, _q: str):
            return [doc_p1, doc_p2]

    async def _fake_get_bm25(_cid: str):
        return _FakeBM25()

    async def _fake_dense(_q: str, k: int = 20, chat_id=None, paper_ids=None):
        docs = [(doc_p1, 0.9), (doc_p2, 0.8)]
        if paper_ids:
            docs = [(d, s) for d, s in docs if d.metadata["paper_id"] in paper_ids]
        return docs

    monkeypatch.setattr(retriever, "_get_bm25", _fake_get_bm25)
    monkeypatch.setattr(retriever, "async_search_with_score", _fake_dense)
    monkeypatch.setattr(
        retriever, "_get_graph_context", lambda _c, _q: "SparseSciBERT evaluated on SciFact"
    )
    monkeypatch.setattr(reranker._RerankerModel, "get", classmethod(lambda cls: FakeCrossEncoder()))

    context = await retriever.retrieve_documents_async(
        "SparseSciBERT SciFact",
        chat_id="chat-1",
        paper_ids=["p1"],
    )
    assert "SparseSciBERT achieves 74.2 F1" in context
    assert "GraphFormer" not in context
    assert "Knowledge Graph Context" in context
