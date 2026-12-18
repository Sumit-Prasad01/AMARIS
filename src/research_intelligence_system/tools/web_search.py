from __future__ import annotations

import asyncio
import hashlib
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional

from langchain_community.tools.tavily_search import TavilySearchResults

from src.research_intelligence_system.constants import (
    CACHE_TTL,
    CB_FAIL_LIMIT,
    CB_RESET_TIMEOUT,
    MIN_RESULT_CHARS,
    TAVILY_MAX_RESULTS,
)
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.prompt_guard import sanitize_untrusted_text

logger = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tavily")
_MAX_CACHE_SIZE = 256
_cache: Dict[str, tuple] = {}
_cache_lock = threading.Lock()
_QUERY_CLEAN_RE = re.compile(r"[^\w\s\-]")
_MULTI_WS_RE = re.compile(r"\s+")


# ── Circuit breaker ───────────────────────────────────────────────────────────
class _CircuitBreaker:
    def __init__(self, limit: int, reset: float):
        self._limit = limit
        self._reset = reset
        self._fails = 0
        self._opened_at: Optional[float] = None
        self._lock = threading.Lock()

    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at and time.time() - self._opened_at > self._reset:
                self._fails = 0
                self._opened_at = None
            return self._opened_at is not None

    def record_success(self):
        with self._lock:
            self._fails = 0
            self._opened_at = None

    def record_failure(self):
        with self._lock:
            self._fails += 1
            if self._fails >= self._limit:
                self._opened_at = time.time()
                logger.warning("[WEB SEARCH] circuit breaker opened")


_cb = _CircuitBreaker(CB_FAIL_LIMIT, CB_RESET_TIMEOUT)


# ── Singleton Tavily tool ─────────────────────────────────────────────────────
class _TavilyTool:
    _instance: Optional[TavilySearchResults] = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> TavilySearchResults:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = TavilySearchResults(max_results=TAVILY_MAX_RESULTS)
        return cls._instance


# ── Helpers ───────────────────────────────────────────────────────────────────
def _optimize(query: str) -> str:
    query = _QUERY_CLEAN_RE.sub(" ", query.strip())
    return _MULTI_WS_RE.sub(" ", query) + " research paper"


def _clean(results) -> str:
    if isinstance(results, str):
        return sanitize_untrusted_text(results, source="web_search")
    if not isinstance(results, list):
        return ""
    texts = [
        sanitize_untrusted_text(r["content"].strip(), source="web_search")
        for r in results
        if isinstance(r, dict) and len(r.get("content", "").strip()) >= MIN_RESULT_CHARS
    ]
    return "\n\n".join(texts[:TAVILY_MAX_RESULTS])


def _cache_key(query: str) -> str:
    return hashlib.md5(query.lower().encode()).hexdigest()


# ── Sync core ─────────────────────────────────────────────────────────────────
def run_web_search(query: str) -> str:
    if _cb.is_open():
        logger.warning("[WEB SEARCH] circuit open — skipping")
        return ""

    now = time.time()
    key = _cache_key(query)
    with _cache_lock:
        entry = _cache.get(key)
        if entry and now - entry[1] < CACHE_TTL:
            logger.info("[WEB SEARCH] cache hit")
            return entry[0]

    try:
        logger.info(f"[WEB SEARCH] query={query!r}")
        results = _TavilyTool.get().invoke({"query": _optimize(query)})
        text = _clean(results) if results else ""
        _cb.record_success()
        with _cache_lock:
            if len(_cache) >= _MAX_CACHE_SIZE:
                expired = [k for k, (_, ts) in _cache.items() if now - ts >= CACHE_TTL]
                for k in expired:
                    del _cache[k]
                if len(_cache) >= _MAX_CACHE_SIZE:
                    oldest = min(_cache, key=lambda k: _cache[k][1])
                    del _cache[oldest]
            _cache[key] = (text, now)
        return text
    except Exception as e:
        _cb.record_failure()
        logger.error(f"[WEB SEARCH] failed: {e}")
        return ""


# ── Async wrapper ─────────────────────────────────────────────────────────────
async def async_web_search(query: str) -> str:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_POOL, run_web_search, query)


def sync_web_search(query: str) -> str:
    """Sync wrapper for use in non-async contexts (comparison_agent)."""
    return run_web_search(query)
