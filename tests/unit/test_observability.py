"""Unit tests for structured logging, context correlation, token tracking, and stage timings."""

from __future__ import annotations

import json
import logging
import uuid
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from api import chat_router, deps
from api.main import app
from src.research_intelligence_system.agents import orchestrator_agent
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.utils.logger import ContextTextFormatter, JsonFormatter
from src.research_intelligence_system.utils.observability import (
    begin_stage_usage,
    chat_id_var,
    end_stage_usage,
    paper_id_var,
    record_llm_usage,
    request_id_var,
    run_in_context,
    user_id_var,
)
from tests.fakes import FakeAIMessage


def test_json_and_text_formatters_include_correlation_ids() -> None:
    req_tok = request_id_var.set("req-123")
    usr_tok = user_id_var.set("usr-456")
    chat_tok = chat_id_var.set("chat-789")
    pap_tok = paper_id_var.set("paper-101")
    try:
        record = logging.LogRecord(
            name="amaris.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=10,
            msg="hello %s",
            args=("world",),
            exc_info=None,
        )
        json_line = JsonFormatter().format(record)
        parsed = json.loads(json_line)
        assert parsed["level"] == "INFO"
        assert parsed["logger"] == "amaris.test"
        assert parsed["message"] == "hello world"
        assert parsed["request_id"] == "req-123"
        assert parsed["user_id"] == "usr-456"
        assert parsed["chat_id"] == "chat-789"
        assert parsed["paper_id"] == "paper-101"

        text_line = ContextTextFormatter("%(levelname)s - %(message)s").format(record)
        assert "INFO - hello world" in text_line
        assert "request_id=req-123" in text_line
        assert "chat_id=chat-789" in text_line
    finally:
        paper_id_var.reset(pap_tok)
        chat_id_var.reset(chat_tok)
        user_id_var.reset(usr_tok)
        request_id_var.reset(req_tok)


@pytest.mark.asyncio
async def test_stage_usage_and_run_in_context() -> None:
    req_tok = request_id_var.set("req-exec-1")
    stage_tok = begin_stage_usage()
    try:

        def _worker() -> str:
            assert request_id_var.get() == "req-exec-1"
            record_llm_usage(
                "llama-3.3-70b-versatile",
                FakeAIMessage(
                    content="ok",
                    usage_metadata={"input_tokens": 12, "output_tokens": 8, "total_tokens": 20},
                ),
            )
            record_llm_usage(
                "llama-3.3-70b-versatile",
                SimpleNamespace(
                    response_metadata={
                        "model_name": "llama-3.3-70b-versatile",
                        "token_usage": {
                            "prompt_tokens": 5,
                            "completion_tokens": 3,
                            "total_tokens": 8,
                        },
                    }
                ),
            )
            return "done"

        assert await run_in_context(None, _worker) == "done"
        usage = end_stage_usage(stage_tok)
        assert usage == {
            "model_name": "llama-3.3-70b-versatile",
            "input_tokens": 17,
            "output_tokens": 11,
            "total_tokens": 28,
        }
    finally:
        request_id_var.reset(req_tok)


@pytest.mark.asyncio
async def test_request_id_propagates_across_request_logs(monkeypatch) -> None:
    cid = str(uuid.uuid4())

    async def _fake_decode(_token: str):
        return {"sub": "user-trace"}

    async def _dummy_db():
        yield None

    app.dependency_overrides[get_db] = _dummy_db
    monkeypatch.setattr(deps, "decode_token", _fake_decode)

    async def _get(_db, req_cid, uid):
        chat_router.logger.info("fetched chat inside handler")
        return (
            SimpleNamespace(id=uuid.UUID(cid)) if req_cid == cid and uid == "user-trace" else None
        )

    async def _history(_cid, _db):
        return []

    monkeypatch.setattr(chat_router, "get_chat", _get)
    monkeypatch.setattr(chat_router, "load_chat_history", _history)

    records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(JsonFormatter().format(record))

    handler = _CaptureHandler()
    logging.getLogger().addHandler(handler)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get(
                f"/api/v1/chats/{cid}/history",
                headers={
                    "Authorization": "Bearer fake-jwt",
                    "X-Request-ID": "trace-abc-999",
                },
            )
        assert resp.status_code == 200
        assert resp.headers["x-request-id"] == "trace-abc-999"
        matched = [json.loads(line) for line in records if "fetched chat inside handler" in line]
        assert matched
        assert matched[0]["request_id"] == "trace-abc-999"
        assert matched[0]["chat_id"] == cid
        assert matched[0]["user_id"] == "user-trace"
    finally:
        logging.getLogger().removeHandler(handler)
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_orchestrator_persists_stage_runs_and_tokens(monkeypatch) -> None:
    chat_id = str(uuid.uuid4())
    paper_id = str(uuid.uuid4())
    created_stages: list[dict] = []
    finished_stages: list[dict] = []
    finished_runs: list[dict] = []

    async def _create_run(_db, cid, llm_id):
        return SimpleNamespace(id=uuid.uuid4(), chat_id=cid, llm_id=llm_id)

    async def _finish_run(_db, run_id, status, duration_ms, error=""):
        finished_runs.append(
            {"run_id": run_id, "status": status, "duration_ms": duration_ms, "error": error}
        )

    async def _create_stage(_db, run_id, cid, stage, paper_id=None):
        sid = str(uuid.uuid4())
        created_stages.append({"id": sid, "stage": stage, "paper_id": paper_id})
        return SimpleNamespace(id=uuid.UUID(sid))

    async def _finish_stage(
        _db,
        stage_id,
        status,
        duration_ms,
        model_name=None,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        error=None,
    ):
        finished_stages.append(
            {
                "stage_id": stage_id,
                "status": status,
                "duration_ms": duration_ms,
                "model_name": model_name,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "error": error,
            }
        )

    monkeypatch.setattr(orchestrator_agent, "create_analysis_run", _create_run)
    monkeypatch.setattr(orchestrator_agent, "finish_analysis_run", _finish_run)
    monkeypatch.setattr(orchestrator_agent, "create_stage_run", _create_stage)
    monkeypatch.setattr(orchestrator_agent, "finish_stage_run", _finish_stage)

    async def _noop_async(*_a, **_kw):
        return None

    monkeypatch.setattr(orchestrator_agent, "set_analysis_status", _noop_async)
    monkeypatch.setattr(
        orchestrator_agent,
        "get_paper_analysis",
        lambda _db, _pid: _async_return(SimpleNamespace(id=uuid.UUID(paper_id), filename="p.pdf")),
    )
    monkeypatch.setattr(
        orchestrator_agent,
        "get_paper_analyses",
        lambda _db, _cid: _async_return(
            [SimpleNamespace(id=uuid.UUID(paper_id), filename="p.pdf")]
        ),
    )
    monkeypatch.setattr(
        orchestrator_agent,
        "_fetch_sections",
        lambda _cid, _pid: _async_return({"abstract": "Test abstract."}),
    )
    monkeypatch.setattr(orchestrator_agent, "save_entities", _noop_async)
    monkeypatch.setattr(orchestrator_agent, "save_summaries", _noop_async)
    monkeypatch.setattr(orchestrator_agent, "save_critic_output", _noop_async)
    monkeypatch.setattr(orchestrator_agent, "save_hallucination", _noop_async)
    monkeypatch.setattr(orchestrator_agent, "save_triples", _noop_async)
    monkeypatch.setattr(orchestrator_agent, "save_similar_papers", _noop_async)
    monkeypatch.setattr(orchestrator_agent, "save_gaps", _noop_async)
    monkeypatch.setattr(orchestrator_agent, "save_comparison", _noop_async)
    monkeypatch.setattr(orchestrator_agent, "save_literature_review", _noop_async)
    monkeypatch.setattr(orchestrator_agent, "notify_groq_complete", lambda: None)

    class _FakeExtract:
        def __init__(self, llm_id: str) -> None:
            self.llm_id = llm_id

        async def extract(self, _pid, _sec):
            record_llm_usage(
                self.llm_id,
                FakeAIMessage(
                    content="{}",
                    usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                ),
            )
            return {
                "models": ["SciBERT"],
                "datasets": [],
                "metrics": [],
                "methods": [],
                "tasks": [],
            }

    class _FakeSummarize:
        def __init__(self, **_kw) -> None:
            pass

        async def summarize(self, _pid, _sec, _ent):
            return {"comprehensive": "Summary text", "overall": "Summary text"}

    class _FakeCritic:
        def __init__(self, **_kw) -> None:
            pass

        async def evaluate(self, _pid, _sum, _ent, chunks=None):
            return {
                "refined_summary": "Summary text",
                "quality_score": 8.0,
                "missing_entities": [],
                "critic_validated": True,
            }

    class _FakeTriples:
        def __init__(self, **_kw) -> None:
            pass

        async def extract(self, _pid, _sec, _ent):
            return []

    class _FakeGap:
        def __init__(self, **_kw) -> None:
            pass

        async def detect(self, **_kw):
            return {
                "research_gaps": [],
                "missing_edges": [],
                "future_directions": [],
                "novelty_score": 7.5,
            }

    class _FakeComp:
        def __init__(self, **_kw) -> None:
            pass

        async def compare(self, **_kw):
            return {
                "comparison_table": {},
                "ranking": "",
                "evolution_trends": "",
                "positioning": "",
            }

    class _FakeLit:
        def __init__(self, **_kw) -> None:
            pass

        async def generate(self, **_kw):
            return {"themes": [], "review_text": "", "overall_quality": 8.0}

    monkeypatch.setattr(orchestrator_agent, "ExtractionAgent", _FakeExtract)
    monkeypatch.setattr(orchestrator_agent, "SummarizerAgent", _FakeSummarize)
    monkeypatch.setattr(orchestrator_agent, "CriticAgent", _FakeCritic)
    monkeypatch.setattr(orchestrator_agent, "TripleExtractor", _FakeTriples)
    monkeypatch.setattr(orchestrator_agent, "GapDetectionAgent", _FakeGap)
    monkeypatch.setattr(orchestrator_agent, "ComparisonAgent", _FakeComp)
    monkeypatch.setattr(orchestrator_agent, "LiteratureReviewAgent", _FakeLit)
    monkeypatch.setattr(
        orchestrator_agent,
        "compute_hallucination_score",
        lambda **_kw: _async_return(
            {"hallucination_score": 0.0, "faithfulness_score": 1.0, "hallucinated_sentences": []}
        ),
    )
    monkeypatch.setattr(
        orchestrator_agent.GraphBuilder,
        "build",
        lambda *_a, **_kw: _async_return(None),
    )
    monkeypatch.setattr(
        orchestrator_agent,
        "_fetch_similar_papers",
        lambda *_a, **_kw: _async_return([]),
    )
    monkeypatch.setattr(
        orchestrator_agent.GraphEvolutionTracker,
        "snapshot",
        lambda *_a, **_kw: _async_return(None),
    )

    result = await orchestrator_agent.OrchestratorAgent(
        llm_id="llama-3.3-70b-versatile"
    ).run_full_analysis(
        chat_id=chat_id,
        paper_ids=[paper_id],
        db=SimpleNamespace(),
    )
    assert result["errors"] == []
    assert len(finished_runs) == 1
    assert finished_runs[0]["status"] == "complete"
    assert finished_runs[0]["duration_ms"] >= 0
    stage_names = [s["stage"] for s in created_stages]
    assert "entity_extraction" in stage_names
    assert "comparison" in stage_names
    assert "literature_review" in stage_names
    ext_id = next(s["id"] for s in created_stages if s["stage"] == "entity_extraction")
    ext_done = next(s for s in finished_stages if s["stage_id"] == ext_id)
    assert ext_done["status"] == "complete"
    assert ext_done["model_name"] == "llama-3.3-70b-versatile"
    assert ext_done["total_tokens"] == 15


async def _async_return(val):
    return val
