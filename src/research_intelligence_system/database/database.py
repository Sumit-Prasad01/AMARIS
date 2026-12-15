from __future__ import annotations

import asyncio
from typing import AsyncGenerator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import AsyncAdaptedQueuePool

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.database.models import Base
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

# ── Engine ────────────────────────────────────────────────────────────────────
# AsyncAdaptedQueuePool — connection pooling for better performance vs NullPool
# pool_size=5: keep 5 connections alive
# max_overflow=10: allow up to 10 extra under load
# pool_pre_ping=True: verify connections before use (handles dropped connections)
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,
    poolclass=AsyncAdaptedQueuePool,
    pool_size=5,
    max_overflow=10,
    pool_timeout=30,
    pool_pre_ping=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def init_db() -> None:
    """Create all tables on startup."""
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Database tables ready.")
    except Exception as e:
        logger.error(f"Database init failed: {e}")
        raise


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def check_db_health(timeout_s: float = 2.0) -> bool:
    """Health check — returns True if DB is reachable."""

    async def _ping() -> bool:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        return True

    try:
        return await asyncio.wait_for(_ping(), timeout=timeout_s)
    except Exception as e:
        logger.warning(f"Database health check failed: {e}")
        return False
