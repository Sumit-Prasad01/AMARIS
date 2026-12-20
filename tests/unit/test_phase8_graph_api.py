"""Unit & API tests for Phase 8 graph API, evolution tracker, and Streamlit graph helpers."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient
from neo4j.exceptions import ServiceUnavailable

from api import graph_router
from api.deps import get_current_user
from api.main import app
from frontend.graph_ui import (
    build_gaps_delta_figure,
    build_growth_figure,
    build_velocity_figure,
    compute_highlight_set,
    filter_graph_elements,
)
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
)
from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService
from src.research_intelligence_system.services import redis_service


def _make_snapshots(pid1: str, pid2: str):
    return [
        SimpleNamespace(
            paper_id=uuid.UUID(pid1),
            snapshot_order=1,
            paper_year=2023,
            node_count=4,
            edge_count=3,
            node_delta=4,
            edge_delta=3,
            gap_count=2,
            gaps_closed=0,
            gaps_opened=2,
            closure_rate=0.0,
            velocity=0.0,
            snapshot_data={
                "gap_keys": ["multilingual scifact", "long context 8k"],
                "gaps_detail": [
                    {
                        "key": "multilingual scifact",
                        "text": "Multilingual SciFact evaluation is missing.",
                        "novelty": 8.0,
                        "evidence_score": 0.72,
                        "paper_id": pid1,
                    },
                    {
                        "key": "long context 8k",
                        "text": "8k-token document benchmarks are untested.",
                        "novelty": 7.0,
                        "evidence_score": 0.65,
                        "paper_id": pid1,
                    },
                ],
            },
        ),
        SimpleNamespace(
            paper_id=uuid.UUID(pid2),
            snapshot_order=2,
            paper_year=2024,
            node_count=7,
            edge_count=8,
            node_delta=3,
            edge_delta=5,
            gap_count=2,
            gaps_closed=1,
            gaps_opened=1,
            closure_rate=0.5,
            velocity=0.5,
            snapshot_data={
                "gap_keys": ["multilingual scifact", "citation graph"],
                "gaps_detail": [
                    {
                        "key": "multilingual scifact",
                        "text": "Multilingual SciFact evaluation is missing.",
                        "novelty": 8.5,
                        "evidence_score": 0.80,
                        "paper_id": pid2,
                    },
                    {
                        "key": "citation graph",
                        "text": "Citation graph reasoning is missing.",
                        "novelty": 6.5,
                        "evidence_score": 0.55,
                        "paper_id": pid2,
                    },
                ],
            },
        ),
    ]


def test_neo4j_get_chat_graph_empty_and_populated() -> None:
    svc = Neo4jService.__new__(Neo4jService)

    # Empty graph
    svc._run = lambda _q, **_p: [{"total": 0}]
    empty = svc.get_chat_graph("chat-empty")
    assert empty == {
        "nodes": [],
        "edges": [],
        "total_nodes": 0,
        "total_edges": 0,
        "truncated": False,
        "limit": 300,
    }

    # Populated & truncated graph
    calls = []

    def _fake_run(query: str, **params):
        calls.append((query, params))
        if "count(n)" in query:
            return [{"total": 3}]
        if "count(r)" in query:
            return [{"total": 1}]
        if "elementId(n) AS id" in query:
            return [
                {
                    "id": "n1",
                    "name": "SparseSciBERT",
                    "labels": ["Model"],
                    "paper_id": "p1",
                    "filename": None,
                },
                {
                    "id": "n2",
                    "name": "SciFact",
                    "labels": ["Dataset"],
                    "paper_id": "p1",
                    "filename": None,
                },
            ]
        return [
            {
                "source": "n1",
                "target": "n2",
                "relation": "EVALUATED_ON",
                "paper_id": "p1",
                "confidence": 0.9,
                "faithfulness_score": 0.85,
            }
        ]

    svc._run = _fake_run
    res = svc.get_chat_graph("chat-1", paper_id="p1", min_confidence=0.5, limit=2)
    assert res["total_nodes"] == 3
    assert len(res["nodes"]) == 2
    assert res["truncated"] is True
    assert res["edges"][0]["relation"] == "EVALUATED_ON"
    assert res["edges"][0]["faithfulness_score"] == pytest.approx(0.85)
    assert any(p.get("min_confidence") == 0.5 and p.get("paper_id") == "p1" for _, p in calls)


def test_evolution_tracker_curve_persistent_gaps_and_velocity() -> None:
    pid1, pid2 = str(uuid.uuid4()), str(uuid.uuid4())
    snaps = _make_snapshots(pid1, pid2)
    names = {pid1: "paper_one.pdf", pid2: "paper_two.pdf"}

    curve = GraphEvolutionTracker.get_evolution_curve(snaps, paper_names=names)
    assert len(curve) == 2
    assert curve[0]["paper_label"] == "paper_one.pdf"
    assert curve[1]["node_delta"] == 3
    assert curve[1]["closure_rate"] == 0.5

    persistent = GraphEvolutionTracker.get_persistent_gaps(
        snaps, min_appearances=2, paper_names=names
    )
    assert len(persistent) == 1
    assert persistent[0]["appearances"] == 2
    assert persistent[0]["evidence_score"] == pytest.approx(0.76)
    assert persistent[0]["novelty_score"] == pytest.approx(8.25)
    assert persistent[0]["supporting_papers"] == ["paper_one.pdf", "paper_two.pdf"]

    stats = GraphEvolutionTracker.get_velocity_stats(snaps)
    assert stats["avg_velocity"] == pytest.approx(0.25)
    assert stats["peak_velocity"] == pytest.approx(0.5)
    assert stats["peak_at_order"] == 2
    assert stats["total_closed"] == 1
    assert stats["total_opened"] == 3


@pytest.mark.asyncio
async def test_graph_api_routes_ownership_empty_and_unavailable(monkeypatch, fake_redis) -> None:
    cid = str(uuid.uuid4())
    pid1, pid2 = str(uuid.uuid4()), str(uuid.uuid4())
    snaps = _make_snapshots(pid1, pid2)

    async def _dummy_db():
        yield SimpleNamespace()

    async def _fake_get_redis():
        return fake_redis

    async def _get_chat(_db, req_cid, uid):
        return (
            SimpleNamespace(id=uuid.UUID(req_cid)) if req_cid == cid and uid == "user-a" else None
        )

    async def _get_snaps(_db, req_cid):
        return snaps if req_cid == cid else []

    async def _get_analyses(_db, _cid):
        return [
            SimpleNamespace(id=uuid.UUID(pid1), filename="abc123_first.pdf"),
            SimpleNamespace(id=uuid.UUID(pid2), filename="def456_second.pdf"),
        ]

    graph_state = {"mode": "populated"}

    def _fake_fetch_graph(chat_id, paper_id, min_confidence, limit, include_citations=True):
        if graph_state["mode"] == "down":
            raise ServiceUnavailable("neo4j down")
        if graph_state["mode"] == "empty":
            return {
                "nodes": [],
                "edges": [],
                "total_nodes": 0,
                "total_edges": 0,
                "truncated": False,
                "limit": limit,
            }
        return {
            "nodes": [
                {"id": "n1", "name": "BERT", "type": "Model", "paper_id": pid1, "filename": None},
                {
                    "id": "n2",
                    "name": "SQuAD",
                    "type": "Dataset",
                    "paper_id": pid1,
                    "filename": None,
                },
            ],
            "edges": [
                {
                    "source": "n1",
                    "target": "n2",
                    "relation": "EVALUATED_ON",
                    "paper_id": pid1,
                    "confidence": 0.95,
                    "faithfulness_score": 0.88,
                }
            ],
            "total_nodes": 2,
            "total_edges": 1,
            "truncated": False,
            "limit": limit,
        }

    monkeypatch.setattr(redis_service, "get_redis", _fake_get_redis)
    monkeypatch.setattr(graph_router, "get_chat", _get_chat)
    monkeypatch.setattr(graph_router, "get_snapshots", _get_snaps)
    monkeypatch.setattr(graph_router, "get_paper_analyses", _get_analyses)
    monkeypatch.setattr(graph_router, "_fetch_graph_sync", _fake_fetch_graph)
    app.dependency_overrides[get_db] = _dummy_db
    app.dependency_overrides[get_current_user] = lambda: {"sub": "user-a"}

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r_graph = await client.get(f"/api/v1/chats/{cid}/graph")
            assert r_graph.status_code == 200
            body = r_graph.json()
            assert len(body["nodes"]) == 2
            assert body["edges"][0]["faithfulness_score"] == pytest.approx(0.88)

            # Invalid paper_id -> 400
            assert (
                await client.get(f"/api/v1/chats/{cid}/graph", params={"paper_id": "not-a-uuid"})
            ).status_code == 400

            # Empty graph -> 200 with empty lists
            graph_state["mode"] = "empty"
            r_empty = await client.get(f"/api/v1/chats/{cid}/graph")
            assert r_empty.status_code == 200
            assert r_empty.json()["nodes"] == []

            # Neo4j unavailable -> 503
            graph_state["mode"] = "down"
            assert (await client.get(f"/api/v1/chats/{cid}/graph")).status_code == 503

            # Evolution & persistent gaps
            r_evo = await client.get(f"/api/v1/chats/{cid}/graph/evolution")
            assert r_evo.status_code == 200
            assert r_evo.json()["snapshot_count"] == 2
            assert r_evo.json()["velocity_stats"]["total_closed"] == 1

            r_pg = await client.get(
                f"/api/v1/chats/{cid}/graph/persistent-gaps", params={"min_appearances": 2}
            )
            assert r_pg.status_code == 200
            assert len(r_pg.json()["gaps"]) == 1
            assert r_pg.json()["gaps"][0]["evidence_score"] == pytest.approx(0.76)

            # Ownership check -> 404
            app.dependency_overrides[get_current_user] = lambda: {"sub": "user-b"}
            assert (await client.get(f"/api/v1/chats/{cid}/graph")).status_code == 404
            assert (await client.get(f"/api/v1/chats/{cid}/graph/evolution")).status_code == 404
            assert (
                await client.get(f"/api/v1/chats/{cid}/graph/persistent-gaps")
            ).status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_frontend_graph_helpers_and_plotly_charts() -> None:
    nodes = [
        {"id": "1", "name": "BERT", "type": "Model", "paper_id": "p1"},
        {"id": "2", "name": "SciFact", "type": "Dataset", "paper_id": "p1"},
        {"id": "3", "name": "BLEU", "type": "Metric", "paper_id": "p2"},
    ]
    edges = [
        {
            "source": "1",
            "target": "2",
            "relation": "EVALUATED_ON",
            "paper_id": "p1",
            "confidence": 0.9,
        },
        {"source": "1", "target": "3", "relation": "ACHIEVES", "paper_id": "p2", "confidence": 0.4},
    ]

    fn, fe = filter_graph_elements(
        nodes,
        edges,
        node_types={"Model", "Dataset"},
        relations={"EVALUATED_ON"},
        min_confidence=0.5,
    )
    assert len(fn) == 2
    assert len(fe) == 1

    hl = compute_highlight_set(nodes, edges, "scifact")
    assert hl == {"1", "2"}

    pid1, pid2 = str(uuid.uuid4()), str(uuid.uuid4())
    curve = GraphEvolutionTracker.get_evolution_curve(_make_snapshots(pid1, pid2))
    assert len(build_growth_figure(curve).data) == 2
    assert len(build_gaps_delta_figure(curve).data) == 2
    assert len(build_velocity_figure(curve).data) == 2
