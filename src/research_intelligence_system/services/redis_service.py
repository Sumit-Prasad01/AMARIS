from __future__ import annotations

import asyncio
import uuid
import json
import threading
from typing import List, Optional, Tuple

import redis.asyncio as aioredis

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import (
    LOGIN_LOCKOUT_SECONDS,
    MAX_MEMORY_MSGS,
    MSG_TTL,
    SESSION_TTL,
)
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_redis: Optional[aioredis.Redis] = None
_redis_lock = threading.Lock()


async def get_redis() -> aioredis.Redis:
    global _redis
    if _redis is None:
        with _redis_lock:
            if _redis is None:
                _redis = await aioredis.from_url(
                    settings.REDIS_URL,
                    decode_responses=True,
                    socket_connect_timeout=5,
                    socket_timeout=5,
                    retry_on_timeout=True,
                )
                logger.info("Redis connected.")
    return _redis


async def check_redis_health(timeout_s: float = 2.0) -> bool:
    async def _ping() -> bool:
        r = await get_redis()
        return bool(await r.ping())

    try:
        return await asyncio.wait_for(_ping(), timeout=timeout_s)
    except Exception as e:
        logger.warning(f"Redis health check failed: {e}")
        return False


# ── Chat memory ───────────────────────────────────────────────────────────────
def _key(chat_id: str) -> str:
    return f"chat_memory:{chat_id}"


async def push_message(chat_id: str, role: str, content: str) -> None:
    """Append message and keep only last MAX_MEMORY_MSGS — uses pipeline for 1 round trip."""
    r   = await get_redis()
    key = _key(chat_id)
    msg = json.dumps({"role": role, "content": content})
    async with r.pipeline(transaction=True) as pipe:
        await pipe.rpush(key, msg)
        await pipe.ltrim(key, -MAX_MEMORY_MSGS, -1)
        await pipe.expire(key, MSG_TTL)
        await pipe.execute()


async def get_memory(chat_id: str) -> List[dict]:
    r   = await get_redis()
    raw = await r.lrange(_key(chat_id), 0, -1)
    return [json.loads(m) for m in raw]


async def clear_memory(chat_id: str) -> None:
    r = await get_redis()
    await r.delete(_key(chat_id))


# ── JWT blocklist ─────────────────────────────────────────────────────────────
async def blocklist_token(jti: str, ttl_seconds: int) -> None:
    r = await get_redis()
    await r.setex(f"blocklist:{jti}", ttl_seconds, "1")


async def is_token_blocked(jti: str) -> bool:
    r = await get_redis()
    return await r.exists(f"blocklist:{jti}") == 1

# ── Refresh tokens ────────────────────────────────────────────────────────────
async def store_refresh_token(jti: str, user_id: str, ttl_seconds: int) -> None:
    r = await get_redis()
    await r.setex(f"refresh:{jti}", max(1, ttl_seconds), user_id)


async def consume_refresh_token(jti: str) -> Optional[str]:
    """Atomically read and delete a refresh token JTI (enforces single-use rotation)."""
    r = await get_redis()
    key = f"refresh:{jti}"
    if hasattr(r, "getdel"):
        return await r.getdel(key)
    val = await r.get(key)
    if val is not None:
        await r.delete(key)
    return val


async def revoke_refresh_token(jti: str) -> None:
    r = await get_redis()
    await r.delete(f"refresh:{jti}")


# ── Rate limiting & login protection ──────────────────────────────────────────
async def check_rate_limit(bucket: str, limit: int, window_seconds: int) -> Tuple[bool, int]:
    """Fixed-window Redis rate limiter returning (allowed, retry_after_seconds)."""
    try:
        r = await get_redis()
        key = f"rl:{bucket}"
        count = int(await r.incr(key))
        if count == 1:
            await r.expire(key, window_seconds)
        ttl_val = int(await r.ttl(key))
        retry_after = ttl_val if ttl_val > 0 else window_seconds
        return count <= limit, retry_after
    except Exception as e:
        logger.warning(f"[RATE LIMIT] Redis unavailable for {bucket}, allowing request: {e}")
        return True, 0


async def get_login_failures(key: str) -> Tuple[int, int]:
    try:
        r = await get_redis()
        rkey = f"login_fail:{key}"
        raw = await r.get(rkey)
        count = int(raw) if raw else 0
        ttl_val = int(await r.ttl(rkey)) if count > 0 else 0
        return count, max(1, ttl_val) if ttl_val > 0 else LOGIN_LOCKOUT_SECONDS
    except Exception as e:
        logger.warning(f"[LOGIN LOCKOUT] Redis read failed: {e}")
        return 0, 0


async def record_login_failure(
    key: str, window_seconds: int = LOGIN_LOCKOUT_SECONDS
) -> Tuple[int, int]:
    try:
        r = await get_redis()
        rkey = f"login_fail:{key}"
        count = int(await r.incr(rkey))
        if count == 1:
            await r.expire(rkey, window_seconds)
        ttl_val = int(await r.ttl(rkey))
        return count, ttl_val if ttl_val > 0 else window_seconds
    except Exception as e:
        logger.warning(f"[LOGIN LOCKOUT] Redis write failed: {e}")
        return 0, 0


async def clear_login_failures(key: str) -> None:
    try:
        r = await get_redis()
        await r.delete(f"login_fail:{key}")
    except Exception as e:
        logger.warning(f"[LOGIN LOCKOUT] Redis clear failed: {e}")


# ── User Session ──────────────────────────────────────────────────────────────
async def create_session(
    token: str,
    user: str,
    refresh_token: Optional[str] = None,
    ua_hash: Optional[str] = None,
) -> str:
    session_id = str(uuid.uuid4())
    r = await get_redis()
    payload = {
        "token": token,
        "user": user,
        "refresh_token": refresh_token,
        "ua_hash": ua_hash,
    }
    await r.setex(f"session:{session_id}", SESSION_TTL, json.dumps(payload))
    return session_id


async def get_session(session_id: str, consume: bool = True) -> Optional[dict]:
    r = await get_redis()
    key = f"session:{session_id}"
    if consume and hasattr(r, "getdel"):
        raw = await r.getdel(key)
    else:
        raw = await r.get(key)
        if raw and consume:
            await r.delete(key)
    return json.loads(raw) if raw else None


async def delete_session(session_id: str) -> None:
    r = await get_redis()
    await r.delete(f"session:{session_id}")
