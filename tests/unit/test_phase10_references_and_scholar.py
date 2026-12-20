"""Unit tests for Phase 10: reference parsing, scholarly resolution,
bibliographic coupling discovery, Neo4j CITES edges, API endpoints, and
literature review bibliography formatting."""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
from httpx import ASGITransport, AsyncClient

from src.research_intelligence_system.agents.literature_review_agent import format_bibliography
from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService
from src.research_intelligence_system.tools.openalex import OpenAlexSource, _reconstruct_abstract
from src.research_intelligence_system.tools.reference_parser import (
    discover_related_papers,
    parse_references_raw,
    resolve_references_batch,
)
from src.research_intelligence_system.tools.scholar import (
    ScholarSource,
    cache_get,
    cache_set,
    clear_memory_cache,
)
from src.research_intelligence_system.tools.semantic_scholar import SemanticScholarSource


class _FakeResp:
    def __init__(self, status_code: int, payload: Dict[str, Any]):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Dict[str, Any]:
        return self._payload


class _FakeRedis:
    def __init__(self):
        self.data: Dict[str, str] = {}

    def get(self, key: str):
        return self.data.get(key)

    def setex(self, key: str, ttl: int, val: str):
        self.data[key] = val


class _FakeScholarSource(ScholarSource):
    def __init__(
        self,
        name: str,
        search_items: Optional[List[Dict[str, Any]]] = None,
        by_doi: Optional[Dict[str, Dict[str, Any]]] = None,
        by_title: Optional[Dict[str, Dict[str, Any]]] = None,
        by_arxiv: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.name = name
        self._search = search_items or []
        self._doi = by_doi or {}
        self._title = by_title or {}
        self._arxiv = by_arxiv or {}

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        return list(self._search)[:max_results]

    async def lookup_by_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        return self._doi.get(doi.lower())

    async def lookup_by_arxiv_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        return self._arxiv.get(arxiv_id.lower())

    async def lookup_by_title(
        self, title: str, year: Optional[int] = None
    ) -> Optional[Dict[str, Any]]:
        t = title.lower()
        for k, v in self._title.items():
            if k in t or t in k:
                return v
        return None


def test_parse_references_raw_numbered_doi_arxiv_and_llm_repair():
    raw = """References
[1] Vaswani, A., Shazeer, N. (2017). Attention Is All You Need. NeurIPS. arXiv:1706.03762.
[2] Devlin, J., Chang, M. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL. https://doi.org/10.18653/v1/N19-1423
[3] Short.
"""
    parsed = parse_references_raw(raw)
    assert len(parsed) == 2  # "[3] Short." dropped (<20 chars)
    assert parsed[0]["ref_index"] == 1
    assert parsed[0]["year"] == 2017
    assert parsed[0]["arxiv_id"] == "1706.03762"
    assert "Attention Is All You Need" in parsed[0]["title"]
    assert parsed[1]["doi"] == "10.18653/v1/n19-1423"

    # LLM repair hook fills weak title
    class _FakeLLM:
        def invoke(self, _prompt: str):
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "items": [
                            {
                                "index": 0,
                                "title": "Repaired Title From LLM",
                                "authors": ["Smith"],
                                "year": 2022,
                                "doi": "10.1000/xyz",
                                "arxiv_id": "",
                            }
                        ]
                    }
                )
            )

    weak = "1. X Y Z 2022. https://example.org/very-long-opaque-ref-string"
    repaired = parse_references_raw(weak, llm=_FakeLLM())
    assert repaired[0]["year"] == 2022


def test_openalex_and_semantic_scholar_clients_with_24h_cache():
    clear_memory_cache()
    fake_redis = _FakeRedis()
    calls = {"oa": 0, "s2": 0}

    def oa_get(url, params=None, headers=None, timeout=None):
        calls["oa"] += 1
        return _FakeResp(
            200,
            {
                "id": "https://openalex.org/W123",
                "doi": "https://doi.org/10.1000/test",
                "title": "Sample Transformer Paper",
                "publication_year": 2023,
                "abstract_inverted_index": {"Transformers": [0], "scale": [1], "well": [2]},
                "authorships": [{"author": {"display_name": "Alice Smith"}}],
                "primary_location": {
                    "landing_page_url": "https://arxiv.org/abs/2301.00001",
                    "source": {"display_name": "ICML"},
                },
                "ids": {"arxiv": "https://arxiv.org/abs/2301.00001"},
                "cited_by_count": 42,
                "referenced_works": ["https://openalex.org/W999"],
            },
        )

    assert _reconstruct_abstract({"Hello": [0], "world": [1]}) == "Hello world"

    oa = OpenAlexSource(
        email="dev@example.com",
        redis_client=fake_redis,
        http_get=oa_get,
        min_interval_s=0.0,
    )
    import asyncio

    res1 = asyncio.run(oa.lookup_by_doi("10.1000/test"))
    res2 = asyncio.run(oa.lookup_by_doi("10.1000/test"))
    assert res1 is not None and res1["abstract"] == "Transformers scale well"
    assert res1["arxiv_id"] == "2301.00001"
    assert res1["referenced_ids"] == ["W999"]
    assert res2 == res1
    assert calls["oa"] == 1  # second hit served from 24h Redis cache

    def s2_get(url, params=None, headers=None, timeout=None):
        calls["s2"] += 1
        return _FakeResp(
            200,
            {
                "paperId": "s2-abc",
                "title": "Sample Graph Paper",
                "abstract": "Graph neural networks.",
                "year": 2022,
                "authors": [{"name": "Bob Lee"}],
                "externalIds": {"DOI": "10.2000/gnn", "ArXiv": "2201.01234"},
                "venue": "NeurIPS",
                "url": "https://www.semanticscholar.org/paper/s2-abc",
                "citationCount": 15,
            },
        )

    s2 = SemanticScholarSource(
        api_key="test-key",
        redis_client=fake_redis,
        http_get=s2_get,
        min_interval_s=0.0,
    )
    s2_res = asyncio.run(s2.lookup_by_arxiv_id("2201.01234"))
    assert s2_res is not None
    assert s2_res["doi"] == "10.2000/gnn"
    assert s2_res["source"] == "semantic_scholar"

    cache_set("test", "op", "k", {"ok": True}, redis_client=fake_redis)
    assert cache_get("test", "op", "k", redis_client=fake_redis) == {"ok": True}


@pytest.mark.asyncio
async def test_resolve_references_fallback_and_cross_link():
    entries = [
        {
            "ref_index": 1,
            "raw_text": "[1] First Paper 2021 doi:10.1000/one",
            "title": "First Paper",
            "doi": "10.1000/one",
            "arxiv_id": "",
            "year": 2021,
        },
        {
            "ref_index": 2,
            "raw_text": "[2] Second Uploaded Paper 2022 arXiv:2202.02222",
            "title": "Second Uploaded Paper",
            "doi": "",
            "arxiv_id": "2202.02222",
            "year": 2022,
        },
        {
            "ref_index": 3,
            "raw_text": "[3] Unknown Mystery Pamphlet 1999",
            "title": "Unknown Mystery Pamphlet",
            "doi": "",
            "arxiv_id": "",
            "year": 1999,
        },
    ]

    oa = _FakeScholarSource(
        "openalex",
        by_doi={
            "10.1000/one": {
                "title": "First Paper",
                "doi": "10.1000/one",
                "arxiv_id": "",
                "year": 2021,
                "external_id": "W1",
                "source": "openalex",
            }
        },
    )
    s2 = _FakeScholarSource(
        "semantic_scholar",
        by_arxiv={
            "2202.02222": {
                "title": "Second Uploaded Paper",
                "doi": "",
                "arxiv_id": "2202.02222",
                "year": 2022,
                "external_id": "s2-2",
                "source": "semantic_scholar",
            }
        },
    )
    uploaded = [
        {"paper_id": "p-self", "title": "Main Paper"},
        {"paper_id": "p-other", "title": "Second Uploaded Paper", "arxiv_id": "2202.02222"},
    ]

    batch = await resolve_references_batch(
        entries,
        uploaded_papers=uploaded,
        self_paper_id="p-self",
        sources=[oa, s2],
    )
    assert batch["resolved_count"] == 2
    assert batch["unresolved_count"] == 1
    assert batch["resolution_rate"] == pytest.approx(0.6667, abs=1e-3)
    refs = batch["references"]
    assert refs[0]["resolved_source"] == "openalex"
    assert refs[1]["resolved_source"] == "semantic_scholar"
    assert refs[1]["linked_paper_id"] == "p-other"
    assert refs[2]["resolved"] is False


@pytest.mark.asyncio
async def test_discover_related_papers_dedupes_and_ranks_by_coupling():
    oa = _FakeScholarSource(
        "openalex",
        search_items=[
            {
                "title": "BERT Optimization Study",
                "abstract": "Optimizing BERT on SciFact",
                "doi": "10.1000/shared",
                "year": 2023,
                "source": "openalex",
                "referenced_ids": ["W10", "W11", "W12"],
                "citation_count": 50,
            },
            {
                "title": "Unrelated Survey",
                "abstract": "General notes",
                "doi": "10.1000/other",
                "year": 2021,
                "source": "openalex",
                "referenced_ids": [],
                "citation_count": 5,
            },
        ],
    )
    s2 = _FakeScholarSource(
        "semantic_scholar",
        search_items=[
            {
                "title": "BERT Optimization Study",
                "abstract": "Richer abstract about BERT on SciFact",
                "doi": "10.1000/shared",
                "arxiv_id": "2305.99999",
                "year": 2023,
                "source": "semantic_scholar",
                "citation_count": 55,
            }
        ],
    )
    resolved_refs = [
        {"external_id": "W10", "doi": "", "title": "Ref A"},
        {"external_id": "W11", "doi": "", "title": "Ref B"},
    ]
    results = await discover_related_papers(
        entities={"models": ["BERT"], "datasets": ["SciFact"]},
        title="Current Paper",
        resolved_references=resolved_refs,
        sources=[oa, s2],
        max_results=5,
    )
    assert len(results) == 2
    top = results[0]
    assert top["title"] == "BERT Optimization Study"
    assert sorted(top["sources"]) == ["openalex", "semantic_scholar"]
    assert top["bibliographic_coupling"] == 2
    assert "2 shared ref(s)" in top["why_suggested"]
    assert "verified in 2 sources" in top["why_suggested"]


def test_neo4j_create_citation_edges_and_filter():
    executed: List[tuple] = []

    class _FakeTx:
        def run(self, query: str, **params):
            executed.append((query, params))

        def commit(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    class _FakeSession:
        def begin_transaction(self):
            return _FakeTx()

        def run(self, query: str, **params):
            executed.append((query, params))
            if "RETURN count(n) AS total" in query:
                return [{"total": 1}]
            if "elementId(n) AS id" in query:
                return [{"id": "n1", "name": "Paper 1", "labels": ["Paper"], "paper_id": "p1"}]
            if "RETURN count(r) AS total" in query:
                return [{"total": 1}]
            return []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    svc = object.__new__(Neo4jService)
    svc.driver = SimpleNamespace(session=lambda: _FakeSession())

    created = svc.create_citation_edges(
        "chat-1",
        "paper-1",
        [
            {"title": "Sibling Paper", "linked_paper_id": "paper-2", "resolved": True},
            {
                "title": "External Paper",
                "external_id": "W123",
                "doi": "10.1000/ext",
                "year": 2020,
                "resolved": True,
                "resolved_source": "openalex",
            },
        ],
    )
    assert created == 2
    queries_joined = "\n".join(q for q, _ in executed)
    assert "MERGE (src)-[r:CITES]->(dst)" in queries_joined
    assert "MERGE (ext:ExternalPaper" in queries_joined

    executed.clear()
    svc.get_chat_graph("chat-1", include_citations=False)
    assert any("NOT 'ExternalPaper' IN labels(n)" in q for q, _ in executed)
    assert any("type(r) <> 'CITES'" in q for q, _ in executed)


def test_format_bibliography_dedupes_resolved_only():
    bib = format_bibliography(
        [
            {
                "title": "Attention Is All You Need",
                "authors": ["Vaswani", "Shazeer"],
                "year": 2017,
                "venue": "NeurIPS",
                "arxiv_id": "1706.03762",
                "resolved": True,
                "resolved_source": "openalex",
            },
            {
                "title": "Attention Is All You Need",
                "authors": ["Vaswani"],
                "year": 2017,
                "arxiv_id": "1706.03762",
                "resolved": True,
            },
            {"title": "Unresolved Draft", "resolved": False},
        ]
    )
    assert len(bib) == 1
    assert bib[0]["index"] == 1
    assert "arXiv:1706.03762" in bib[0]["formatted"]


@pytest.mark.asyncio
async def test_phase10_api_references_and_graph_citations_param(monkeypatch):
    from api import graph_router, paper_router
    from api.deps import get_current_user
    from api.main import app
    from src.research_intelligence_system.database.database import get_db

    chat_id = str(uuid.uuid4())
    paper_id = str(uuid.uuid4())
    ref_id = str(uuid.uuid4())

    fake_chat = SimpleNamespace(id=uuid.UUID(chat_id), user_id=uuid.uuid4())
    fake_paper = SimpleNamespace(id=uuid.UUID(paper_id), chat_id=uuid.UUID(chat_id))
    fake_ref = SimpleNamespace(
        id=uuid.UUID(ref_id),
        ref_index=1,
        title="Attention Is All You Need",
        authors=["Vaswani"],
        year=2017,
        doi="",
        arxiv_id="1706.03762",
        venue="NeurIPS",
        url="https://arxiv.org/abs/1706.03762",
        resolved=True,
        resolved_source="openalex",
        citation_count=99999,
        linked_paper_id=None,
        raw_text="[1] Vaswani et al. (2017).",
    )

    async def _fake_get_chat(_db, _cid, _uid):
        return fake_chat

    async def _fake_get_paper(_db, _pid):
        return fake_paper

    async def _fake_get_refs(_db, _pid):
        return [fake_ref]

    captured: Dict[str, Any] = {}

    def _fake_fetch_graph(chat_id, paper_id, min_confidence, limit, include_citations=True):
        captured["include_citations"] = include_citations
        return {
            "nodes": [],
            "edges": [],
            "total_nodes": 0,
            "total_edges": 0,
            "truncated": False,
            "limit": limit,
        }

    monkeypatch.setattr(paper_router, "get_chat", _fake_get_chat)
    monkeypatch.setattr(paper_router, "get_paper_analysis", _fake_get_paper)
    monkeypatch.setattr(paper_router, "get_paper_references", _fake_get_refs)
    monkeypatch.setattr(graph_router, "get_chat", _fake_get_chat)
    monkeypatch.setattr(graph_router, "_fetch_graph_sync", _fake_fetch_graph)

    app.dependency_overrides[get_current_user] = lambda: {"sub": str(uuid.uuid4())}
    app.dependency_overrides[get_db] = lambda: SimpleNamespace()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r1 = await client.get(f"/api/v1/chats/{chat_id}/papers/{paper_id}/references")
            assert r1.status_code == 200
            body = r1.json()
            assert body["total"] == 1
            assert body["resolved"] == 1
            assert body["references"][0]["arxiv_id"] == "1706.03762"

            r2 = await client.get(f"/api/v1/chats/{chat_id}/graph?include_citations=false")
            assert r2.status_code == 200
            assert captured["include_citations"] is False
    finally:
        app.dependency_overrides.clear()
