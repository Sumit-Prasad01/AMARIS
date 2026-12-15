"""Unit tests for Phase 5 durable job queue, checkpointing/resume, retries, cancel, and shared limiter."""

from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from api import paper_router
from api.deps import get_current_user
from api.main import app
from src.research_intelligence_system import worker
from src.research_intelligence_system.agents import orchestrator_agent
from src.research_intelligence_system.core import groq_limiter
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.services import redis_service
from tests.fakes import FakeRedis


class _Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def time(self) -> float:
        return self.now

    def advance(self, sec: float) -> None:
        self.now += sec


@pytest.mark.asyncio
async def test_shared_redis_groq_limiter_across_two_workers(monkeypatch) -> None:
    shared_redis = FakeRedis()
    clock = _Clock(now=2000.0)

    async def _get_shared():
        return shared_redis

    sleeps: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(seconds)

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    worker_a = groq_limiter.GroqRateLimiter(redis_getter=_get_shared, clock=clock.time)
    worker_b = groq_limiter.GroqRateLimiter(redis_getter=_get_shared, clock=clock.time)
    model = "llama-3.1-8b-instant"  # TPM budget = 5100

    await worker_a.wait_for_budget(model, "extraction", estimated_tokens=4000)
    await worker_a.async_notify_complete()

    # Worker B sees Worker A's 4000-token reservation + recent completion in FakeRedis
    await worker_b.wait_for_budget(model, "lit_review_generate", estimated_tokens=2000)
    assert len(sleeps) >= 1
    assert sum(sleeps) >= 60.0

    # Check shared sorted set recorded both calls
    entries = await shared_redis.zrange(f"groq:usage:{model}", 0, -1, withscores=True)
    assert len(entries) >= 1


@pytest.mark.asyncio
async def test_orchestrator_checkpoint_resume_and_force(monkeypatch) -> None:
    chat_id = str(uuid.uuid4())
    paper_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())

    completed_store: set[tuple[str | None, str]] = set()
    recorded_stages: list[dict] = []
    call_counts = {"extract": 0, "summarize": 0, "critic": 0}
    critic_should_fail = {"flag": True}

    persisted_paper = SimpleNamespace(
        id=uuid.UUID(paper_id),
        filename="paper.pdf",
        entities={},
        summaries={},
        refined_summary="",
        quality_score=0.0,
        missing_entities=[],
        critic_validated=False,
        triples=[],
        similar_papers=[],
        research_gaps=[],
        missing_edges=[],
        future_directions=[],
        novelty_score=0.0,
    )

    async def _async_val(v):
        return v

    async def _get_completed(_db, _cid):
        return set(completed_store)

    async def _create_js(
        _db,
        job_id,
        chat_id,
        stage,
        paper_id=None,
        status="running",
        attempts=1,
        output_pointer=None,
    ):
        sid = str(uuid.uuid4())
        recorded_stages.append({"id": sid, "stage": stage, "paper_id": paper_id, "status": status})
        return SimpleNamespace(id=uuid.UUID(sid))

    async def _finish_js(
        _db, stage_id, status, duration_ms, attempts=1, output_pointer=None, error=None
    ):
        rec = next(r for r in recorded_stages if r["id"] == stage_id)
        rec["status"] = status
        rec["attempts"] = attempts
        if status == "succeeded":
            completed_store.add((rec["paper_id"], rec["stage"]))

    monkeypatch.setattr(orchestrator_agent, "get_completed_stage_keys", _get_completed)
    monkeypatch.setattr(orchestrator_agent, "create_job_stage", _create_js)
    monkeypatch.setattr(orchestrator_agent, "finish_job_stage", _finish_js)
    monkeypatch.setattr(orchestrator_agent, "is_job_cancelled", lambda *_a: _async_val(False))
    monkeypatch.setattr(
        orchestrator_agent,
        "create_analysis_run",
        lambda *_a: _async_val(SimpleNamespace(id=uuid.uuid4())),
    )
    monkeypatch.setattr(
        orchestrator_agent, "finish_analysis_run", lambda *_a, **_kw: _async_val(None)
    )
    monkeypatch.setattr(
        orchestrator_agent, "set_analysis_status", lambda *_a, **_kw: _async_val(None)
    )
    monkeypatch.setattr(
        orchestrator_agent, "get_paper_analysis", lambda *_a: _async_val(persisted_paper)
    )
    monkeypatch.setattr(
        orchestrator_agent, "get_paper_analyses", lambda *_a: _async_val([persisted_paper])
    )
    monkeypatch.setattr(
        orchestrator_agent, "_fetch_sections", lambda *_a: _async_val({"abstract": "Paper text."})
    )
    monkeypatch.setattr(orchestrator_agent, "save_triples", lambda *_a, **_kw: _async_val(None))
    monkeypatch.setattr(
        orchestrator_agent, "save_similar_papers", lambda *_a, **_kw: _async_val(None)
    )
    monkeypatch.setattr(orchestrator_agent, "save_comparison", lambda *_a, **_kw: _async_val(None))
    monkeypatch.setattr(
        orchestrator_agent, "save_literature_review", lambda *_a, **_kw: _async_val(None)
    )
    monkeypatch.setattr(orchestrator_agent, "get_comparison", lambda *_a: _async_val(None))
    monkeypatch.setattr(orchestrator_agent, "get_literature_review", lambda *_a: _async_val(None))
    monkeypatch.setattr(orchestrator_agent, "notify_groq_complete", lambda: None)

    fake_redis = FakeRedis()
    monkeypatch.setattr(redis_service, "get_redis", lambda: _async_val(fake_redis))

    async def _save_ent(_db, _pid, ext):
        persisted_paper.entities = ext

    async def _save_sum(_db, _pid, sums):
        persisted_paper.summaries = sums

    async def _save_critic(_db, _pid, **kw):
        persisted_paper.refined_summary = kw["refined_summary"]
        persisted_paper.quality_score = kw["quality_score"]

    monkeypatch.setattr(orchestrator_agent, "save_entities", _save_ent)
    monkeypatch.setattr(orchestrator_agent, "save_summaries", _save_sum)
    monkeypatch.setattr(orchestrator_agent, "save_critic_output", _save_critic)

    class _Ext:
        def __init__(self, **_kw):
            pass

        async def extract(self, _pid, _sec):
            call_counts["extract"] += 1
            return {
                "models": ["SparseSciBERT"],
                "datasets": [],
                "metrics": [],
                "methods": [],
                "tasks": [],
            }

    class _Sum:
        def __init__(self, **_kw):
            pass

        async def summarize(self, _pid, _sec, _ent):
            call_counts["summarize"] += 1
            return {"comprehensive": "Resumed summary text.", "overall": "Resumed summary text."}

    class _Critic:
        def __init__(self, **_kw):
            pass

        async def evaluate(self, _pid, sums, _ent, chunks=None):
            call_counts["critic"] += 1
            if critic_should_fail["flag"]:
                raise ValueError("Simulated critic crash")
            return {
                "refined_summary": sums.get("overall", ""),
                "quality_score": 8.5,
                "missing_entities": [],
                "critic_validated": True,
            }

    class _EmptyTr:
        def __init__(self, **_kw):
            pass

        async def extract(self, *_a):
            return []

    class _NoGap:
        def __init__(self, **_kw):
            pass

        async def detect(self, **_kw):
            return {
                "research_gaps": [],
                "missing_edges": [],
                "future_directions": [],
                "novelty_score": 0.0,
            }

    class _Comp:
        def __init__(self, **_kw):
            pass

        async def compare(self, **_kw):
            return {}

    class _Lit:
        def __init__(self, **_kw):
            pass

        async def generate(self, **_kw):
            return {}

    monkeypatch.setattr(orchestrator_agent, "ExtractionAgent", _Ext)
    monkeypatch.setattr(orchestrator_agent, "SummarizerAgent", _Sum)
    monkeypatch.setattr(orchestrator_agent, "CriticAgent", _Critic)
    monkeypatch.setattr(orchestrator_agent, "TripleExtractor", _EmptyTr)
    monkeypatch.setattr(orchestrator_agent, "GapDetectionAgent", _NoGap)
    monkeypatch.setattr(orchestrator_agent, "ComparisonAgent", _Comp)
    monkeypatch.setattr(orchestrator_agent, "LiteratureReviewAgent", _Lit)
    monkeypatch.setattr(
        orchestrator_agent,
        "compute_hallucination_score",
        lambda **_kw: _async_val(
            {"hallucination_score": 0.0, "faithfulness_score": 1.0, "hallucinated_sentences": []}
        ),
    )
    monkeypatch.setattr(
        orchestrator_agent,
        "filter_triples_by_faithfulness",
        lambda tr, _ch: _async_val(
            {"filtered_triples": tr, "all_triples": tr, "kept_count": len(tr), "removed_count": 0}
        ),
    )
    monkeypatch.setattr(
        orchestrator_agent,
        "score_gap_evidence",
        lambda gaps, _ch: _async_val({"scored_gaps": gaps, "low_confidence_count": 0}),
    )
    monkeypatch.setattr(
        orchestrator_agent.GraphBuilder, "build", lambda *_a, **_kw: _async_val(None)
    )
    monkeypatch.setattr(
        orchestrator_agent, "_fetch_similar_papers", lambda *_a, **_kw: _async_val([])
    )
    monkeypatch.setattr(
        orchestrator_agent.GraphEvolutionTracker, "snapshot", lambda *_a, **_kw: _async_val(None)
    )

    # Run 1: Stage 3 & 4 succeed; Stage 5 (critic) crashes before completing
    res1 = await orchestrator_agent.OrchestratorAgent().run_full_analysis(
        chat_id=chat_id,
        paper_ids=[paper_id],
        db=SimpleNamespace(),
        resume=True,
        force=False,
        job_id=job_id,
    )
    assert res1["errors"]
    assert call_counts == {"extract": 1, "summarize": 1, "critic": 1}
    assert (paper_id, "entity_extraction") in completed_store
    assert (paper_id, "summarization") in completed_store
    assert (paper_id, "critic") not in completed_store

    # Run 2 (resume=True): Stage 3 & 4 must NOT rerun; Stage 5 succeeds using persisted summary
    critic_should_fail["flag"] = False
    res2 = await orchestrator_agent.OrchestratorAgent().run_full_analysis(
        chat_id=chat_id,
        paper_ids=[paper_id],
        db=SimpleNamespace(),
        resume=True,
        force=False,
        job_id=job_id,
    )
    assert res2["errors"] == []
    assert call_counts == {"extract": 1, "summarize": 1, "critic": 2}
    assert res2["results"][paper_id]["critic_result"]["refined_summary"] == "Resumed summary text."

    # Run 3 (force=True): clears prior skip behavior and reruns completed stages
    await orchestrator_agent.OrchestratorAgent().run_full_analysis(
        chat_id=chat_id,
        paper_ids=[paper_id],
        db=SimpleNamespace(),
        resume=False,
        force=True,
        job_id=job_id,
    )
    assert call_counts == {"extract": 2, "summarize": 2, "critic": 3}


@pytest.mark.asyncio
async def test_transient_retry_vs_validation_error(monkeypatch) -> None:
    async def _fast_sleep(_s):
        return None

    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

    attempts = {"transient": 0, "validation": 0}

    async def _flaky() -> str:
        attempts["transient"] += 1
        if attempts["transient"] < 3:
            raise RuntimeError("HTTP 429 rate limit exceeded")
        return "ok"

    val, count = await orchestrator_agent._retry_transient(
        _flaky, stage="extraction", max_attempts=3
    )
    assert val == "ok" and count == 3

    async def _bad_input() -> str:
        attempts["validation"] += 1
        raise ValueError("Invalid paper ID")

    with pytest.raises(ValueError, match="Invalid paper ID"):
        await orchestrator_agent._retry_transient(_bad_input, stage="extraction", max_attempts=3)
    assert attempts["validation"] == 1


@pytest.mark.asyncio
async def test_cancel_between_stages_and_durable_routes(monkeypatch) -> None:
    fake_redis = FakeRedis()

    async def _fake_get_redis():
        return fake_redis

    monkeypatch.setattr(redis_service, "get_redis", _fake_get_redis)

    # Check cancel flag stops orchestrator before running stages
    job_id = str(uuid.uuid4())
    await worker.signal_job_cancel(job_id)
    assert await fake_redis.exists(f"job:cancel:{job_id}") == 1

    res = await orchestrator_agent.OrchestratorAgent().run_full_analysis(
        chat_id=str(uuid.uuid4()),
        paper_ids=[str(uuid.uuid4())],
        db=SimpleNamespace(),
        resume=False,
        force=False,
        job_id=job_id,
    )
    assert res["cancelled"] is True

    # Durable route behavior: analyze 409 conflict, cancel, status vocabulary mapping
    cid = str(uuid.uuid4())
    app.dependency_overrides[get_current_user] = lambda: {"sub": "u-5"}

    async def _dummy_db():
        yield SimpleNamespace()

    app.dependency_overrides[get_db] = _dummy_db
    active_job = SimpleNamespace(
        id=uuid.UUID(job_id),
        status="running",
        error="",
        stages=[],
    )

    async def _get_chat(_db, req_cid, _uid):
        return SimpleNamespace(id=uuid.UUID(req_cid), llm_id="llama-3.1-8b-instant")

    async def _async_val(v):
        return v

    monkeypatch.setattr(paper_router, "get_chat", _get_chat)
    monkeypatch.setattr(
        paper_router,
        "get_active_job",
        lambda _db, _cid, jt: _async_val(active_job if jt == "analyze" else None),
    )
    monkeypatch.setattr(
        paper_router,
        "get_paper_analyses",
        lambda *_a: _async_val([SimpleNamespace(id=uuid.uuid4())]),
    )
    monkeypatch.setattr(
        paper_router,
        "get_latest_job",
        lambda *_a: _async_val(
            SimpleNamespace(id=uuid.UUID(job_id), status="queued", error="", stages=[])
        ),
    )
    monkeypatch.setattr(
        paper_router, "get_latest_analysis_run_with_stages", lambda *_a: _async_val(None)
    )
    monkeypatch.setattr(paper_router, "request_job_cancel", lambda *_a: _async_val(active_job))
    monkeypatch.setattr(paper_router, "signal_job_cancel", worker.signal_job_cancel)

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r_conflict = await client.post(f"/api/v1/chats/{cid}/analyze")
            assert r_conflict.status_code == 409

            r_status = await client.get(f"/api/v1/chats/{cid}/analysis-status")
            assert r_status.status_code == 200
            assert r_status.json()["status"] == "running"
            assert r_status.json()["job_status"] == "queued"

            r_cancel = await client.post(f"/api/v1/chats/{cid}/analysis/cancel")
            assert r_cancel.status_code == 200
            assert r_cancel.json()["status"] == "cancelling"
    finally:
        app.dependency_overrides.clear()

    # Verify no process-local status dictionaries remain in paper_router
    assert not hasattr(paper_router, "_ingest_status")
    assert not hasattr(paper_router, "_analysis_status")

    # Verify Redis enqueue_job pushes JSON payload
    await worker.enqueue_job(job_id, "analyze")
    raw = await fake_redis.lpop(worker.JOB_QUEUE_KEY)
    assert raw is not None
    assert json.loads(raw) == {"job_id": job_id, "job_type": "analyze"}
