"""
groq_limiter.py — Shared Redis-backed Groq API rate limit manager

Two-layer protection against Groq 429s across workers:
1. Rolling 60s token bucket per model stored in Redis sorted set `groq:usage:{model}`
   (members encoded as `<tokens>:<uuid>` with timestamp scores; atomic via Lua script
   on Redis or async lock fallback on FakeRedis).
2. Shared inter-stage completion gap (`_MIN_INTER_STAGE_GAP`) stored at `groq:last_call`.

Preserves exact public interface (`GroqRateLimiter`, `get_limiter`, `wait_for_groq`,
`notify_groq_complete`, `sync_wait_for_groq`, `STAGE_TOKENS`) and local in-memory
fallback when Redis is disabled/unavailable in unit tests.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
import uuid
from typing import Any, Awaitable, Callable, Dict, Optional

import redis.asyncio as aioredis

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

# ── Per-model TPM budgets (85% of free-tier limit) ────────────────────────────
_MODEL_TPM: Dict[str, int] = {
    "llama-3.1-8b-instant":                         5100,
    "llama-3.3-70b-versatile":                      5100,
    "llama3-70b-8192":                              5100,
    "openai/gpt-oss-120b":                          5100,
    "meta-llama/llama-4-scout-17b-16e-instruct":    5100,
}
_DEFAULT_TPM = 5100

# ── Token estimates per stage (calibrated from observed usage) ────────────────
STAGE_TOKENS: Dict[str, int] = {
    "extraction":          1200,
    "summarization":        900,
    "critic":              1100,
    "critic_refine":        900,
    "triples":             1800,
    "gap_detection":       1900,
    "comparison":          1500,
    "lit_review_themes":    800,
    "lit_review_generate": 2000,
    "qa":                  1000,
}

_MIN_INTER_STAGE_GAP: float = 4.0

# Atomic Lua script: cleanup expired window, sum active tokens + check inter-stage gap.
# Returns {0, 0} if reserved, else {1, wait_seconds_string}.
_RESERVE_LUA = """
local usage_key = KEYS[1]
local last_key  = KEYS[2]
local now       = tonumber(ARGV[1])
local window    = tonumber(ARGV[2])
local est_tok   = tonumber(ARGV[3])
local budget    = tonumber(ARGV[4])
local min_gap   = tonumber(ARGV[5])
local member    = ARGV[6]

local cutoff = now - window
redis.call('ZREMRANGEBYSCORE', usage_key, '-inf', cutoff)
local entries = redis.call('ZRANGE', usage_key, 0, -1, 'WITHSCORES')

local used = 0
local earliest = nil
for i = 1, #entries, 2 do
    local mem = entries[i]
    local sc  = tonumber(entries[i + 1])
    local sep = string.find(mem, ':')
    local tok = tonumber(string.sub(mem, 1, sep - 1)) or 0
    used = used + tok
    if earliest == nil or sc < earliest then
        earliest = sc
    end
end

local token_wait = 0
if (used + est_tok) > budget and earliest ~= nil then
    token_wait = math.max(0, window - (now - earliest) + 1.0)
end

local last_raw = redis.call('GET', last_key)
local gap_wait = 0
if last_raw then
    gap_wait = math.max(0, min_gap - (now - tonumber(last_raw)))
end

local wait = math.max(token_wait, gap_wait)
if wait > 0 then
    return {'1', tostring(wait)}
end

redis.call('ZADD', usage_key, now, member)
redis.call('EXPIRE', usage_key, math.ceil(window) + 10)
return {'0', '0'}
"""


def _parse_member_tokens(member: str) -> int:
    try:
        return int(member.split(":", 1)[0])
    except (ValueError, IndexError):
        return 0


class GroqRateLimiter:
    """Shared Redis-backed (with local fallback) Groq TPM & inter-call gap limiter."""

    def __init__(
        self,
        redis_getter: Optional[Callable[[], Awaitable[Any]]] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self._lock            = threading.Lock()
        self._async_lock: Optional[asyncio.Lock] = None
        self._usage:          Dict[str, list] = {}
        self._window          = 60.0
        self._last_call:      float = 0.0
        self._redis_getter    = redis_getter
        self._clock           = clock
        self._lua_script:     Any = None

    def _now_local(self) -> float:
        return self._clock() if self._clock else time.monotonic()

    def _now_shared(self) -> float:
        return self._clock() if self._clock else time.time()

    def _use_redis(self) -> bool:
        if self._redis_getter is not None:
            return True
        return os.getenv("AMARIS_DISABLE_PREWARM") != "1"

    async def _get_redis(self) -> Optional[Any]:
        if not self._use_redis():
            return None
        if self._redis_getter is not None:
            return await self._redis_getter()
        from src.research_intelligence_system.services.redis_service import get_redis

        return await get_redis()

    def _clean_window(self, model: str) -> None:
        cutoff = self._now_local() - self._window
        self._usage[model] = [
            (t, tok) for t, tok in self._usage.get(model, []) if t > cutoff
        ]

    def _used_tokens(self, model: str) -> int:
        self._clean_window(model)
        return sum(tok for _, tok in self._usage.get(model, []))

    def _budget(self, model: str) -> int:
        return _MODEL_TPM.get(model, _DEFAULT_TPM)

    def reserve(self, model: str, tokens: int) -> None:
        with self._lock:
            entries = self._usage.setdefault(model, [])
            entries.append((self._now_local(), tokens))
            entries.sort(key=lambda x: x[0])

    def notify_complete(self) -> None:
        """Set _last_call = NOW locally and propagate completion timestamp to Redis."""
        with self._lock:
            self._last_call = self._now_local()
        if not self._use_redis():
            return
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.async_notify_complete())
        except RuntimeError:
            # Sync thread outside event loop: write via short-lived Redis client if configured
            if self._redis_getter is None and settings.REDIS_URL:
                try:
                    import redis as sync_redis

                    client = sync_redis.Redis.from_url(
                        settings.REDIS_URL,
                        socket_connect_timeout=1.5,
                        socket_timeout=1.5,
                    )
                    try:
                        client.set("groq:last_call", str(self._now_shared()), ex=120)
                    finally:
                        client.close()
                except Exception as exc:
                    logger.debug(f"[GROQ LIMITER] sync Redis last_call update skipped: {exc}")

    async def async_notify_complete(self) -> None:
        try:
            r = await self._get_redis()
            if r is None:
                return
            await r.set("groq:last_call", str(self._now_shared()), ex=120)
        except Exception as exc:
            logger.debug(f"[GROQ LIMITER] Redis notify_complete skipped: {exc}")

    def wait_needed(self, model: str, estimated_tokens: int) -> float:
        with self._lock:
            now    = self._now_local()
            used   = self._used_tokens(model)
            budget = self._budget(model)

            token_wait = 0.0
            if used + estimated_tokens > budget:
                entries = self._usage.get(model, [])
                if entries:
                    token_wait = max(0.0, self._window - (now - entries[0][0]) + 1.0)

            gap_wait = max(0.0, _MIN_INTER_STAGE_GAP - (now - self._last_call))
            return max(token_wait, gap_wait)

    async def _try_redis_reserve(
        self, r: Any, model: str, tokens: int
    ) -> float:
        """Attempt atomic reservation in Redis; returns 0.0 on success or wait seconds."""
        usage_key = f"groq:usage:{model}"
        last_key = "groq:last_call"
        now = self._now_shared()
        budget = self._budget(model)
        member = f"{tokens}:{uuid.uuid4().hex}"

        if hasattr(r, "register_script"):
            if self._lua_script is None:
                self._lua_script = r.register_script(_RESERVE_LUA)
            res = await self._lua_script(
                keys=[usage_key, last_key],
                args=[now, self._window, tokens, budget, _MIN_INTER_STAGE_GAP, member],
            )
            status = str(res[0].decode() if isinstance(res[0], bytes) else res[0])
            if status == "0":
                return 0.0
            wait_raw = res[1].decode() if isinstance(res[1], bytes) else res[1]
            return float(wait_raw)

        # FakeRedis / non-Lua sorted-set path guarded by async lock
        if self._async_lock is None:
            self._async_lock = asyncio.Lock()
        async with self._async_lock:
            cutoff = now - self._window
            await r.zremrangebyscore(usage_key, float("-inf"), cutoff)
            entries = await r.zrange(usage_key, 0, -1, withscores=True)
            used = sum(_parse_member_tokens(str(m)) for m, _ in entries)
            earliest = min((float(sc) for _, sc in entries), default=None)

            token_wait = 0.0
            if used + tokens > budget and earliest is not None:
                token_wait = max(0.0, self._window - (now - earliest) + 1.0)

            last_raw = await r.get(last_key)
            gap_wait = 0.0
            if last_raw is not None:
                gap_wait = max(0.0, _MIN_INTER_STAGE_GAP - (now - float(last_raw)))

            wait = max(token_wait, gap_wait)
            if wait > 0:
                return wait

            await r.zadd(usage_key, {member: now})
            await r.expire(usage_key, int(self._window) + 10)
            return 0.0

    async def _redis_wait_and_reserve(
        self, r: Any, model: str, stage: str, tokens: int
    ) -> None:
        while True:
            wait = await self._try_redis_reserve(r, model, tokens)
            if wait <= 0:
                self.reserve(model, tokens)
                return
            logger.info(f"[GROQ LIMITER] shared stage={stage} waiting {wait:.1f}s")
            await asyncio.sleep(wait)

    async def wait_for_budget(
        self,
        model:            str,
        stage:            str,
        estimated_tokens: Optional[int] = None,
    ) -> None:
        tokens = estimated_tokens or STAGE_TOKENS.get(stage, 2000)
        try:
            r = await self._get_redis()
        except Exception as exc:
            logger.debug(f"[GROQ LIMITER] Redis lookup failed, using local fallback: {exc}")
            r = None

        if r is not None:
            try:
                await self._redis_wait_and_reserve(r, model, stage, tokens)
                return
            except Exception as exc:
                logger.warning(f"[GROQ LIMITER] Redis limiter failed, using local fallback: {exc}")

        wait = self.wait_needed(model, tokens)
        if wait > 0:
            logger.info(f"[GROQ LIMITER] stage={stage} waiting {wait:.1f}s")
            await asyncio.sleep(wait)
        self.reserve(model, tokens)


# ── Singleton ─────────────────────────────────────────────────────────────────
_limiter = GroqRateLimiter()


def get_limiter() -> GroqRateLimiter:
    return _limiter


async def wait_for_groq(model: str, stage: str) -> None:
    """Async: call BEFORE llm.invoke(). Pair with notify_groq_complete() after."""
    await _limiter.wait_for_budget(model, stage)


def notify_groq_complete() -> None:
    """Call AFTER llm.invoke() — in both success AND exception paths."""
    _limiter.notify_complete()


def sync_wait_for_groq(model: str, stage: str) -> None:
    """Sync version for LangGraph nodes in executor threads."""
    loop = asyncio.new_event_loop()
    try:
        if _limiter._redis_getter is None and _limiter._use_redis() and settings.REDIS_URL:
            async def _run_with_loop_redis() -> None:
                client = await aioredis.from_url(
                    settings.REDIS_URL,
                    decode_responses=True,
                    socket_connect_timeout=3,
                    socket_timeout=3,
                )
                try:
                    scoped = GroqRateLimiter(redis_getter=lambda: _async_val(client))
                    tokens = STAGE_TOKENS.get(stage, 2000)
                    await scoped._redis_wait_and_reserve(client, model, stage, tokens)
                    _limiter.reserve(model, tokens)
                finally:
                    await client.aclose()

            loop.run_until_complete(_run_with_loop_redis())
        else:
            loop.run_until_complete(wait_for_groq(model, stage))
    finally:
        loop.close()


async def _async_val(val: Any) -> Any:
    return val
