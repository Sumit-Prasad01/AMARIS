"""Unit tests for Phase 11: chat settings PATCH, DELETE paper endpoint,
resilient frontend API client (GET retry + JWT refresh + expiry), state helpers,
and Streamlit AppTest smoke tests with mocked API calls."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from httpx import ASGITransport, AsyncClient


class _FakeResp:
    def __init__(self, status_code: int, payload: Any = None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}

    def json(self) -> Any:
        return self._payload


@pytest.mark.asyncio
async def test_patch_chat_settings_and_delete_paper_endpoints(monkeypatch):
    from api import chat_router, paper_router
    from api.deps import get_current_user
    from api.main import app
    from src.research_intelligence_system.database.database import get_db

    cid = str(uuid.uuid4())
    pid = str(uuid.uuid4())
    uid = str(uuid.uuid4())
    updated: Dict[str, Any] = {}
    deleted_papers: List[str] = []

    async def _fake_get_chat(_db, req_cid, req_uid):
        return SimpleNamespace(id=uuid.UUID(req_cid), user_id=uuid.UUID(req_uid))

    async def _fake_update_settings(_db, _cid, title=None, llm_id=None, allow_search=None):
        updated.update({"title": title, "llm_id": llm_id, "allow_search": allow_search})

    async def _fake_get_paper(_db, req_pid):
        if req_pid == pid:
            return SimpleNamespace(
                id=uuid.UUID(pid), chat_id=uuid.UUID(cid), filename="sample.pdf"
            )
        return None

    async def _fake_delete_paper(_db, req_cid, req_pid):
        if req_cid == cid and req_pid == pid:
            deleted_papers.append(req_pid)
            return True
        return False

    from src.research_intelligence_system.knowledge_graph import neo4j_service
    from src.research_intelligence_system.rag import retriever, vector_store

    monkeypatch.setattr(chat_router, "get_chat", _fake_get_chat)
    monkeypatch.setattr(chat_router, "update_chat_settings", _fake_update_settings)
    monkeypatch.setattr(paper_router, "get_chat", _fake_get_chat)
    monkeypatch.setattr(paper_router, "get_paper_analysis", _fake_get_paper)
    monkeypatch.setattr(paper_router, "delete_paper_analysis", _fake_delete_paper)
    monkeypatch.setattr(paper_router, "_resolve_paper_pdf_path", lambda *_: None)
    monkeypatch.setattr(vector_store._store, "delete_by_paper", lambda _pid: None)
    monkeypatch.setattr(
        neo4j_service,
        "Neo4jService",
        lambda: SimpleNamespace(delete_paper_graph=lambda _pid: None),
    )
    monkeypatch.setattr(retriever, "invalidate_retriever_cache", lambda _cid: None)

    app.dependency_overrides[get_current_user] = lambda: {"sub": uid}
    app.dependency_overrides[get_db] = lambda: SimpleNamespace()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            r_patch = await client.patch(
                f"/api/v1/chats/{cid}",
                json={"llm_id": "google/gemma-4-31b-it:free", "allow_search": True},
            )
            assert r_patch.status_code == 200
            assert updated["llm_id"] == "google/gemma-4-31b-it:free"
            assert updated["allow_search"] is True

            r_del = await client.delete(f"/api/v1/chats/{cid}/papers/{pid}")
            assert r_del.status_code == 200
            assert r_del.json()["deleted"] is True
            assert deleted_papers == [pid]

            r_missing = await client.delete(f"/api/v1/chats/{cid}/papers/{uuid.uuid4()}")
            assert r_missing.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_api_client_get_retry_auto_refresh_and_session_expiry(monkeypatch):
    from frontend import api_client, state

    store: Dict[str, Any] = {}
    monkeypatch.setattr(api_client.st, "session_state", store)
    monkeypatch.setattr(state.st, "session_state", store)
    monkeypatch.setattr(api_client.time, "sleep", lambda *_: None)
    toasts: List[str] = []
    monkeypatch.setattr(api_client, "_notify_error", lambda msg, icon="⚠️": toasts.append(msg))

    state.init_state("openrouter/free")
    state.set_auth("old-tok", "ref-tok", user="alice")

    attempts = {"get": 0, "post": 0}

    class _FakeSession:
        def get(self, url, headers=None, timeout=None, **kw):
            attempts["get"] += 1
            if attempts["get"] == 1:
                return _FakeResp(503, {"detail": "transient"})
            if attempts["get"] == 2:
                return _FakeResp(401, {"detail": "expired"})
            assert headers["Authorization"] == "Bearer new-tok"
            return _FakeResp(200, {"ok": True})

        def post(self, url, json=None, headers=None, timeout=None, **kw):
            attempts["post"] += 1
            if url.endswith("/auth/refresh"):
                if json["refresh_token"] == "ref-tok":
                    return _FakeResp(
                        200, {"access_token": "new-tok", "refresh_token": "ref-tok-2"}
                    )
                return _FakeResp(401, {"detail": "revoked"})
            return _FakeResp(500, {"detail": "err"})

    sess = _FakeSession()
    resp = api_client.api_request("http://api", "get", "/chats", session=sess)
    assert resp is not None and resp.status_code == 200
    assert state.get_token() == "new-tok"
    assert state.get_refresh_token() == "ref-tok-2"

    # Now simulate refresh failure -> clears auth and marks session_expired=True
    class _ExpiredSession:
        def get(self, *a, **kw):
            return _FakeResp(401, {"detail": "expired"})

        def post(self, *a, **kw):
            return _FakeResp(401, {"detail": "revoked"})

    r_exp = api_client.api_request("http://api", "get", "/chats", session=_ExpiredSession())
    assert r_exp is not None and r_exp.status_code == 401
    assert state.get_token() is None
    assert state.is_session_expired() is True
    assert any("Session expired" in m for m in toasts)


def test_filter_chat_messages_helper():
    from frontend.state import filter_chat_messages

    msgs = [
        {"role": "user", "content": "What is BERT?"},
        {"role": "assistant", "content": "BERT is a Transformer encoder."},
        {"role": "user", "content": "Compare with GPT."},
    ]
    assert len(filter_chat_messages(msgs, "")) == 3
    hits = filter_chat_messages(msgs, "transformer")
    assert len(hits) == 1 and hits[0]["role"] == "assistant"


def test_streamlit_apptest_session_expired_and_authenticated_view(monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from frontend import api_client

    app_path = str(Path(__file__).resolve().parents[2] / "frontend" / "app.py")

    # 1. Unauthenticated + session expired banner
    at_login = AppTest.from_file(app_path, default_timeout=15)
    at_login.session_state["session_expired"] = True
    at_login.run()
    assert not at_login.exception
    assert any("session expired" in w.value.lower() for w in at_login.warning)

    # 2. Authenticated chat view with mocked API responses
    cid = "chat-demo-1"
    pid = "paper-demo-1"

    def _mock_request(backend_url, method, path, show_error=True, **kw):
        if path == "/chats":
            return _FakeResp(
                200,
                [{"id": cid, "title": "Transformers", "llm_id": "openrouter/free", "allow_search": False}],
            )
        if path.endswith("/analysis-status"):
            return _FakeResp(200, {"status": "complete", "stages": []})
        if path.endswith("/analysis"):
            return _FakeResp(
                200,
                {
                    "papers": [
                        {
                            "paper_id": pid,
                            "filename": "abc_attention.pdf",
                            "quality_score": 8.5,
                            "faithfulness_score": 0.92,
                            "hallucination_score": 0.08,
                            "refined_summary": "Attention replaces recurrence.",
                            "summaries": {},
                            "entities": {"models": ["Transformer"]},
                            "research_gaps": [{"gap": "Long context cost", "novelty_score": 7.5}],
                            "future_directions": ["Sparse attention"],
                            "triples": [],
                            "similar_papers": [],
                            "figures": [],
                            "references": [],
                            "summary_sentence_support": [],
                        }
                    ],
                    "comparison": {},
                    "literature_review": {},
                    "cross_paper_gaps": {},
                },
            )
        return _FakeResp(200, {})

    monkeypatch.setattr(api_client, "api_request", _mock_request)
    monkeypatch.setattr(
        api_client,
        "fetch_chats_cached",
        lambda _url, _tok: [
            {"id": cid, "title": "Transformers", "llm_id": "openrouter/free", "allow_search": False}
        ],
    )
    monkeypatch.setattr(
        api_client,
        "fetch_analysis_cached",
        lambda _url, _tok, _cid: _mock_request(_url, "get", f"/chats/{_cid}/analysis").json(),
    )

    at = AppTest.from_file(app_path, default_timeout=15)
    at.session_state["token"] = "tok-valid"
    at.session_state["user"] = "alice"
    at.session_state["current_chat_id"] = cid
    at.session_state["chats_loaded"] = True
    at.session_state["chats"] = {
        cid: {
            "title": "Transformers",
            "messages": [
                {"role": "user", "content": "Explain attention"},
                {"role": "assistant", "content": "Self-attention weighs token pairs."},
            ],
            "ready": True,
            "analyzed": True,
            "llm_id": "openrouter/free",
            "allow_search": False,
        }
    }
    at.run()
    assert not at.exception
    assert any("Transformers" in m.value for m in at.markdown)
    assert any("Quality 8.5/10" in m.value for m in at.markdown)
