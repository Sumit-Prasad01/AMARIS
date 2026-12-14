"""Shared pytest configuration and fake fixtures."""

from __future__ import annotations

import os

from dotenv import load_dotenv

# Load local .env first (for integration tests) before setting dummy unit-test fallbacks.
load_dotenv()

# Prevent import-time model loading/downloads during tests.
os.environ.setdefault("AMARIS_DISABLE_PREWARM", "1")
os.environ.setdefault("SECRET_KEY", "test-secret-key-for-unit-tests-only")
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://test:test@127.0.0.1:5432/test_db",
)

import pytest  # noqa: E402

from tests.fakes import FakeCrossEncoder, FakeEmbeddings, FakeLLM, FakeRedis  # noqa: E402


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


@pytest.fixture
def fake_cross_encoder() -> FakeCrossEncoder:
    return FakeCrossEncoder()


@pytest.fixture
def fake_redis() -> FakeRedis:
    return FakeRedis()
