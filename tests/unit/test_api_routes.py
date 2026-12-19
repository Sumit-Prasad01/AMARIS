"""API route unit tests using httpx.AsyncClient + ASGITransport (no external DBs)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from api import auth_router, chat_router, health_router, paper_router
from api.deps import get_current_user
from api.main import app
from src.research_intelligence_system.constants import MAX_MB
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.services import redis_service


async def _dummy_db():
    yield None


@pytest.fixture(autouse=True)
def _override_deps(monkeypatch, fake_redis):
    async def _fake_get_redis():
        return fake_redis

    monkeypatch.setattr(redis_service, "get_redis", _fake_get_redis)
    app.dependency_overrides[get_db] = _dummy_db
    yield
    app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_health_ok_and_degraded(monkeypatch) -> None:
    async def _ok() -> bool:
        return True

    async def _down() -> bool:
        return False

    monkeypatch.setattr(health_router, "check_db_health", _ok)
    monkeypatch.setattr(health_router, "check_redis_health", _ok)
    monkeypatch.setattr(health_router, "check_qdrant_health", _ok)
    monkeypatch.setattr(health_router, "check_neo4j_health", _ok)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_live = await client.get("/api/v1/health/live")
        assert r_live.status_code == 200
        assert r_live.json() == {"status": "ok"}

        r_ready = await client.get("/api/v1/health/ready")
        assert r_ready.status_code == 200
        ready_body = r_ready.json()
        assert ready_body["status"] == "ok"
        assert ready_body["postgresql"] == "ok"
        assert ready_body["redis"] == "ok"
        assert ready_body["qdrant"] == "ok"
        assert ready_body["neo4j"] == "ok"
        assert isinstance(ready_body["openrouter"]["configured"], bool)
        assert isinstance(ready_body["tavily"]["configured"], bool)

        r = await client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["database"] == "ok"
    assert r.json()["redis"] == "ok"

    # Simulate Qdrant down: /health/live stays 200, /health/ready returns 503
    monkeypatch.setattr(health_router, "check_qdrant_health", _down)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_live2 = await client.get("/api/v1/health/live")
        r_ready2 = await client.get("/api/v1/health/ready")
        r2 = await client.get("/api/v1/health")
    assert r_live2.status_code == 200
    assert r_ready2.status_code == 503
    assert r_ready2.json()["status"] == "degraded"
    assert r_ready2.json()["qdrant"] == "unreachable"
    assert r2.status_code == 200
    assert r2.json()["status"] == "degraded"


@pytest.mark.asyncio
async def test_auth_register_login_session_logout(monkeypatch) -> None:
    user_obj = SimpleNamespace(
        id=uuid.uuid4(),
        email="alice@example.com",
        username="alice",
    )

    async def _reg(_db, email, username, _pw):
        if email == "dup@example.com":
            raise ValueError("Email already registered.")
        return user_obj

    async def _login(_db, email, pw):
        return "jwt-abc" if email == "alice@example.com" and pw == "secret" else None

    async def _create_sess(tok, email):
        return "sess-123"

    async def _get_sess(sid):
        return {"token": "jwt-abc", "user": "alice@example.com"} if sid == "sess-123" else None

    logged_out = []

    async def _logout(tok):
        logged_out.append(tok)

    monkeypatch.setattr(auth_router, "register_user", _reg)
    monkeypatch.setattr(auth_router, "login_user", _login)
    monkeypatch.setattr(auth_router, "create_session", _create_sess)
    monkeypatch.setattr(auth_router, "get_session", _get_sess)
    monkeypatch.setattr(auth_router, "logout_user", _logout)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "alice@example.com", "username": "alice", "password": "secret"},
        )
        assert r_reg.status_code == 201

        r_dup = await client.post(
            "/api/v1/auth/register",
            json={"email": "dup@example.com", "username": "alice", "password": "secret"},
        )
        assert r_dup.status_code == 400

        r_bad = await client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "wrong"},
        )
        assert r_bad.status_code == 401

        r_ok = await client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "secret"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["session_id"] == "sess-123"

        assert (await client.get("/api/v1/auth/session/sess-123")).status_code == 200
        assert (await client.get("/api/v1/auth/session/missing")).status_code == 401

        r_out = await client.post(
            "/api/v1/auth/logout",
            headers={"Authorization": "Bearer jwt-abc"},
        )
        assert r_out.status_code == 200
        assert logged_out == ["jwt-abc"]


@pytest.mark.asyncio
async def test_upload_validation_dedupe_and_status_ownership(monkeypatch, tmp_path) -> None:
    owner_chat_id = str(uuid.uuid4())
    app.dependency_overrides[get_current_user] = lambda: {"sub": "user-a", "email": "a@example.com"}

    async def _get_chat(_db, cid, uid):
        if cid == owner_chat_id and uid == "user-a":
            return SimpleNamespace(id=uuid.UUID(cid), llm_id="llama-3.1-8b-instant")
        return None

    dup_hash_seen = {"flag": False}

    async def _get_by_hash(_db, _cid, _h):
        if dup_hash_seen["flag"]:
            return SimpleNamespace(id=uuid.uuid4(), filename="dup.pdf")
        return None

    async def _fake_job(_db, chat_id, job_type, payload=None, paper_id=None):
        return SimpleNamespace(id=uuid.uuid4(), chat_id=chat_id, job_type=job_type)

    async def _fake_enqueue(*_args, **_kwargs):
        return None

    monkeypatch.setattr(paper_router, "get_chat", _get_chat)
    monkeypatch.setattr(paper_router, "get_paper_by_hash", _get_by_hash)
    monkeypatch.setattr(paper_router, "create_job", _fake_job)
    monkeypatch.setattr(paper_router, "enqueue_job", _fake_enqueue)
    monkeypatch.setattr(paper_router, "BASE_DIR", str(tmp_path))

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Wrong extension -> 400
        r1 = await client.post(
            f"/api/v1/chats/{owner_chat_id}/upload",
            files={"file": ("notes.txt", b"%PDF-1.4", "text/plain")},
        )
        assert r1.status_code == 400

        # Missing %PDF- magic bytes -> 400
        r2 = await client.post(
            f"/api/v1/chats/{owner_chat_id}/upload",
            files={"file": ("fake.pdf", b"not-a-pdf", "application/pdf")},
        )
        assert r2.status_code == 400

        # Oversized -> 413
        monkeypatch.setattr(paper_router, "MAX_MB", 0)
        r3 = await client.post(
            f"/api/v1/chats/{owner_chat_id}/upload",
            files={"file": ("big.pdf", b"%PDF-1.4 payload", "application/pdf")},
        )
        assert r3.status_code == 413
        monkeypatch.setattr(paper_router, "MAX_MB", MAX_MB)

        # Duplicate -> 409
        dup_hash_seen["flag"] = True
        r4 = await client.post(
            f"/api/v1/chats/{owner_chat_id}/upload",
            files={"file": ("paper.pdf", b"%PDF-1.4 content", "application/pdf")},
        )
        assert r4.status_code == 409
        assert r4.json()["duplicate"] is True

        # Non-owner on /status and /analysis-status -> 404
        app.dependency_overrides[get_current_user] = lambda: {
            "sub": "user-b",
            "email": "b@example.com",
        }
        assert (await client.get(f"/api/v1/chats/{owner_chat_id}/status")).status_code == 404
        assert (
            await client.get(f"/api/v1/chats/{owner_chat_id}/analysis-status")
        ).status_code == 404


@pytest.mark.asyncio
async def test_chat_crud_routes(monkeypatch) -> None:
    app.dependency_overrides[get_current_user] = lambda: {"sub": "user-a"}
    cid = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    fake_chat = SimpleNamespace(
        id=uuid.UUID(cid),
        title="New Chat",
        llm_id="llama-3.1-8b-instant",
        created_at=now,
        updated_at=now,
    )

    async def _create(_db, _uid, _title, _llm, _search):
        return fake_chat

    async def _list(_db, _uid):
        return [fake_chat]

    async def _get(_db, req_cid, uid):
        return fake_chat if req_cid == cid and uid == "user-a" else None

    async def _delete(_db, req_cid, uid):
        return req_cid == cid and uid == "user-a"

    async def _noop(*_a, **_kw):
        return None

    monkeypatch.setattr(chat_router, "create_chat", _create)
    monkeypatch.setattr(chat_router, "get_user_chats", _list)
    monkeypatch.setattr(chat_router, "get_chat", _get)
    monkeypatch.setattr(chat_router, "delete_chat", _delete)
    monkeypatch.setattr(chat_router, "delete_chat_session", _noop)
    monkeypatch.setattr(chat_router, "invalidate_retriever_cache", lambda _c: None)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_create = await client.post("/api/v1/chats", json={"title": "New Chat"})
        assert r_create.status_code == 201 and r_create.json()["id"] == cid

        r_list = await client.get("/api/v1/chats")
        assert r_list.status_code == 200 and len(r_list.json()) == 1

        r_del = await client.delete(f"/api/v1/chats/{cid}")
        assert r_del.status_code == 200

        r_missing = await client.get(f"/api/v1/chats/{uuid.uuid4()}/history")
        assert r_missing.status_code == 404


@pytest.mark.asyncio
async def test_request_id_header_and_analysis_status_stages(monkeypatch) -> None:
    cid = str(uuid.uuid4())
    app.dependency_overrides[get_current_user] = lambda: {"sub": "user-a"}

    async def _get(_db, req_cid, uid):
        return SimpleNamespace(id=uuid.UUID(cid)) if req_cid == cid and uid == "user-a" else None

    async def _latest(_db, req_cid):
        return {
            "run_id": str(uuid.uuid4()),
            "status": "complete",
            "error": None,
            "llm_id": "llama-3.3-70b-versatile",
            "duration_ms": 125.5,
            "started_at": "2026-01-01T00:00:00+00:00",
            "finished_at": "2026-01-01T00:00:00+00:00",
            "stages": [
                {
                    "stage": "entity_extraction",
                    "paper_id": str(uuid.uuid4()),
                    "status": "complete",
                    "duration_ms": 42.0,
                    "model_name": "llama-3.3-70b-versatile",
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "total_tokens": 150,
                    "error": None,
                    "started_at": "2026-01-01T00:00:00+00:00",
                    "finished_at": "2026-01-01T00:00:00+00:00",
                }
            ],
        }

    class _DummyAsyncSession:
        pass

    async def _db_with_session():
        yield _DummyAsyncSession()

    async def _no_job(_db, _cid, _jt):
        return None

    app.dependency_overrides[get_db] = _db_with_session
    monkeypatch.setattr(paper_router, "get_chat", _get)
    monkeypatch.setattr(paper_router, "get_latest_job", _no_job)
    monkeypatch.setattr(paper_router, "get_latest_analysis_run_with_stages", _latest)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_default_id = await client.get("/api/v1/health/live")
        assert "x-request-id" in r_default_id.headers
        assert len(r_default_id.headers["x-request-id"]) >= 8

        r_status = await client.get(
            f"/api/v1/chats/{cid}/analysis-status",
            headers={"X-Request-ID": "req-trace-42"},
        )
    assert r_status.status_code == 200
    assert r_status.headers["x-request-id"] == "req-trace-42"
    body = r_status.json()
    assert body["status"] == "complete"
    assert body["duration_ms"] == 125.5
    assert len(body["stages"]) == 1
    assert body["stages"][0]["stage"] == "entity_extraction"
    assert body["stages"][0]["total_tokens"] == 150
