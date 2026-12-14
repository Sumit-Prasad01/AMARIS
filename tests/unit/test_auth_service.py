"""Unit tests for password hashing, JWT lifecycle, and Redis blocklisting."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from jose import jwt

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import ALGORITHM
from src.research_intelligence_system.services import auth_service, redis_service


def test_password_hash_and_verify() -> None:
    hashed = auth_service.hash_password("StrongPassword123!")
    assert hashed != "StrongPassword123!"
    assert auth_service.verify_password("StrongPassword123!", hashed) is True
    assert auth_service.verify_password("WrongPassword", hashed) is False


@pytest.mark.asyncio
async def test_jwt_create_decode_and_blocklist(monkeypatch, fake_redis) -> None:
    async def _fake_get_redis():
        return fake_redis

    monkeypatch.setattr(redis_service, "get_redis", _fake_get_redis)

    token = auth_service.create_token("user-1", "u@example.com", "researcher")
    payload = await auth_service.decode_token(token)
    assert payload is not None
    assert payload["sub"] == "user-1"
    assert payload["email"] == "u@example.com"

    await auth_service.logout_user(token)
    assert await auth_service.decode_token(token) is None


@pytest.mark.asyncio
async def test_expired_and_tampered_tokens_return_none(monkeypatch, fake_redis) -> None:
    async def _fake_get_redis():
        return fake_redis

    monkeypatch.setattr(redis_service, "get_redis", _fake_get_redis)

    expired = jwt.encode(
        {
            "sub": "u1",
            "jti": "jti-expired",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
        },
        settings.SECRET_KEY,
        algorithm=ALGORITHM,
    )
    assert await auth_service.decode_token(expired) is None
    assert await auth_service.decode_token("not.a.jwt") is None
