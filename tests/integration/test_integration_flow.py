"""Integration tests against live PostgreSQL, Redis, Qdrant, and Neo4j using fakes for LLMs/HF models."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from api.main import app
from src.research_intelligence_system.agents import (
    comparison_agent,
    critic_agent,
    cross_paper_gap_detection,
    extraction_agent,
    gap_detection_agent,
    hallucination_detector,
    literature_review_agent,
    orchestrator_agent,
    summarizer_agent,
)
from src.research_intelligence_system.constants import COLLECTION_NAME
from src.research_intelligence_system.core import groq_limiter
from src.research_intelligence_system.database.chat_repository import create_chat, delete_chat
from src.research_intelligence_system.database.database import AsyncSessionLocal, engine
from src.research_intelligence_system.database.models import User
from src.research_intelligence_system.database.job_repository import (
    ConcurrentAnalysisError,
    create_job,
    get_completed_stage_keys,
    get_job,
    recover_stale_jobs,
)
from src.research_intelligence_system.database.paper_repository import (
    get_comparison,
    get_latest_analysis_run_with_stages,
    get_literature_review,
    get_paper_analysis,
    get_snapshots,
    get_triples_for_chat,
)
from src.research_intelligence_system.knowledge_graph import (
    graph_builder,
    neo4j_service,
    triple_extractor,
)
from src.research_intelligence_system.pipeline.paper_processing_pipeline import ingest_pdf
from src.research_intelligence_system.rag import vector_store
from src.research_intelligence_system.services import auth_service, redis_service
from src.research_intelligence_system.services.chat_service import delete_chat_session
from tests.fakes import FakeCrossEncoder, FakeEmbeddings, FakeLLM

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _reset_async_clients():
    """Dispose SQLAlchemy pool and Redis singleton so each test loop starts clean."""
    yield
    await engine.dispose()
    if redis_service._redis is not None:
        await redis_service._redis.aclose()
        redis_service._redis = None


@pytest.mark.asyncio
async def test_auth_and_chat_ownership_flow() -> None:
    email_a = f"int_a_{uuid.uuid4().hex[:8]}@example.com"
    user_a = f"inta_{uuid.uuid4().hex[:8]}"
    email_b = f"int_b_{uuid.uuid4().hex[:8]}@example.com"
    user_b = f"intb_{uuid.uuid4().hex[:8]}"
    pw = "IntegrationPass123!"

    chat_id = None
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        assert (
            await client.post(
                "/api/v1/auth/register",
                json={"email": email_a, "username": user_a, "password": pw},
            )
        ).status_code == 201
        assert (
            await client.post(
                "/api/v1/auth/register",
                json={"email": email_b, "username": user_b, "password": pw},
            )
        ).status_code == 201

        tok_a = (
            await client.post("/api/v1/auth/login", json={"email": email_a, "password": pw})
        ).json()["access_token"]
        tok_b = (
            await client.post("/api/v1/auth/login", json={"email": email_b, "password": pw})
        ).json()["access_token"]

        h_a = {"Authorization": f"Bearer {tok_a}"}
        h_b = {"Authorization": f"Bearer {tok_b}"}

        c_resp = await client.post("/api/v1/chats", headers=h_a, json={"title": "Owned Chat"})
        assert c_resp.status_code == 201
        chat_id = c_resp.json()["id"]

        # User B cannot access User A's chat
        assert (
            await client.get(f"/api/v1/chats/{chat_id}/history", headers=h_b)
        ).status_code == 404
        assert (await client.get(f"/api/v1/chats/{chat_id}/status", headers=h_b)).status_code == 404
        assert (
            await client.get(f"/api/v1/chats/{chat_id}/analysis-status", headers=h_b)
        ).status_code == 404
        assert (await client.delete(f"/api/v1/chats/{chat_id}", headers=h_b)).status_code == 404

        # Logout blocklists JWT
        assert (await client.post("/api/v1/auth/logout", headers=h_a)).status_code == 200
        assert (await client.get("/api/v1/chats", headers=h_a)).status_code == 401

    # Cleanup
    async with AsyncSessionLocal() as db:
        for email in (email_a, email_b):
            u = await db.scalar(__import__("sqlalchemy").select(User).where(User.email == email))
            if u:
                await db.delete(u)
        await db.commit()


@pytest.mark.asyncio
async def test_ingest_orchestrator_and_neo4j_cleanup_with_fakes(monkeypatch) -> None:
    fake_llm = FakeLLM()
    fake_emb = FakeEmbeddings()
    fake_ce = FakeCrossEncoder()

    # Inject fake embeddings cleanly (without loading SentenceTransformer from disk/hub)
    monkeypatch.setattr(vector_store._store, "_embeddings", fake_emb)
    monkeypatch.setattr(vector_store._store, "_db", None)
    monkeypatch.setattr(hallucination_detector, "_get_model", lambda: fake_ce)

    # Patch LLM factories, BART, arXiv, and rate-limiter sleeps
    for mod in (
        extraction_agent,
        summarizer_agent,
        critic_agent,
        triple_extractor,
        gap_detection_agent,
        comparison_agent,
        literature_review_agent,
        cross_paper_gap_detection,
    ):
        monkeypatch.setattr(mod, "_get_llm", lambda _llm_id: fake_llm)

    monkeypatch.setattr(
        summarizer_agent,
        "_bart_summarize",
        lambda text, max_tokens, min_tokens=30: text[:200],
    )

    async def _noop_wait(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(groq_limiter, "wait_for_groq", _noop_wait)
    monkeypatch.setattr(groq_limiter, "sync_wait_for_groq", lambda *_a, **_kw: None)
    for mod in (
        extraction_agent,
        summarizer_agent,
        triple_extractor,
        gap_detection_agent,
    ):
        monkeypatch.setattr(mod, "wait_for_groq", _noop_wait)
    for mod in (critic_agent, comparison_agent, literature_review_agent):
        monkeypatch.setattr(mod, "sync_wait_for_groq", lambda *_a, **_kw: None)

    async def _fake_arxiv(self, **_kwargs):
        return [
            {
                "title": "Related SciBERT Paper",
                "arxiv_id": "2401.00001",
                "year": 2024,
                "url": "https://arxiv.org/abs/2401.00001",
                "abstract": "SciBERT evaluated on SciFact achieves 69.8 F1.",
                "similarity": 0.85,
            }
        ]

    monkeypatch.setattr(orchestrator_agent.ArxivService, "search_by_entities", _fake_arxiv)
    monkeypatch.setattr(orchestrator_agent, "_ARXIV_DELAY", 0)

    async with AsyncSessionLocal() as db:
        user = User(
            email=f"int_orch_{uuid.uuid4().hex[:8]}@example.com",
            username=f"intorch_{uuid.uuid4().hex[:8]}",
            password=auth_service.hash_password("IntegrationPass123!"),
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
        chat = await create_chat(db, str(user.id), title="Integration Orchestrator")
        chat_id = str(chat.id)

    try:
        async with AsyncSessionLocal() as db:
            p1 = await ingest_pdf(
                chat_id,
                str(Path("tests/fixtures/sample_paper.pdf")),
                db=db,
                source_filename="sample_paper.pdf",
            )
            p2 = await ingest_pdf(
                chat_id,
                str(Path("tests/fixtures/sample_paper_2.pdf")),
                db=db,
                source_filename="sample_paper_2.pdf",
            )

            # Verify Qdrant points carry chat_id and paper_id
            pts, _ = vector_store._store.client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=Filter(
                    must=[FieldCondition(key="metadata.chat_id", match=MatchValue(value=chat_id))]
                ),
                limit=20,
                with_payload=True,
            )
            assert {pt.payload["metadata"]["paper_id"] for pt in pts} == {p1, p2}

            # Run full orchestrator with fakes
            result = await orchestrator_agent.OrchestratorAgent().run_full_analysis(
                chat_id=chat_id,
                paper_ids=[p1],
                db=db,
            )
            assert result["errors"] == []

            pa = await get_paper_analysis(db, p1)
            assert pa is not None and pa.analysis_status == "complete"
            supported = await get_triples_for_chat(db, chat_id, supported_only=True)
            assert len(supported) == len(pa.triples)
            assert await get_comparison(db, chat_id) is not None
            assert await get_literature_review(db, chat_id) is not None
            assert len(await get_snapshots(db, chat_id)) == 1
            run_data = await get_latest_analysis_run_with_stages(db, chat_id)
            assert run_data is not None
            assert run_data["status"] == "complete"
            assert run_data["duration_ms"] >= 0
            assert len(run_data["stages"]) >= 8
            assert any(s["total_tokens"] and s["total_tokens"] > 0 for s in run_data["stages"])

            # Durable job lifecycle + partial unique index + checkpoint resume
            j1 = await create_job(
                db,
                chat_id=chat_id,
                job_type="analyze",
                payload={"paper_ids": [p1], "llm_id": "llama-3.3-70b-versatile", "resume": True},
            )
            j1_id = str(j1.id)
            with pytest.raises(ConcurrentAnalysisError):
                await create_job(
                    db,
                    chat_id=chat_id,
                    job_type="analyze",
                    payload={"paper_ids": [p1]},
                )

            from src.research_intelligence_system import worker

            res_worker = await worker.run_analysis(j1_id, worker_id="int-worker-1")
            assert res_worker["status"] == "succeeded"
            done_job = await get_job(db, j1_id)
            assert done_job is not None and done_job.status == "succeeded"
            completed = await get_completed_stage_keys(db, chat_id)
            assert (p1, "entity_extraction") in completed

            # Stale job recovery on simulated crashed worker
            j_stale = await create_job(db, chat_id=chat_id, job_type="ingest", payload={})
            j_stale_id = str(j_stale.id)
            from src.research_intelligence_system.database.job_repository import claim_job_running

            await claim_job_running(db, j_stale_id, "dead-worker")
            recovered = await recover_stale_jobs(db, stale_after_seconds=0)
            assert recovered >= 1
            recovered_row = await get_job(db, j_stale_id)
            assert recovered_row is not None and recovered_row.status == "failed"

        neo = neo4j_service.Neo4jService()
        assert len(neo._run("MATCH (n {chat_id: $cid}) RETURN n", cid=chat_id)) > 0

        await graph_builder.GraphBuilder().delete_paper_graph(p1)
        assert len(neo._run("MATCH (p:Paper {paper_id: $pid}) RETURN p", pid=p1)) == 0
    finally:
        await delete_chat_session(chat_id)
        assert (
            len(
                neo4j_service.Neo4jService()._run("MATCH (n {chat_id: $cid}) RETURN n", cid=chat_id)
            )
            == 0
        )
        async with AsyncSessionLocal() as db:
            await delete_chat(db, chat_id, str(user.id))
            usr = await db.get(User, user.id)
            if usr:
                await db.delete(usr)
            await db.commit()
