"""
scholar.py — Shared ScholarSource interface, 24h Redis caching, polite rate
limiting, and title/identifier normalization helpers for OpenAlex, Semantic
Scholar, and arXiv.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_CACHE_TTL = 86400  # 24 hours
_MEM_CACHE_MAX = 512
_mem_cache: Dict[str, Tuple[Any, float]] = {}
_mem_lock = threading.Lock()
_rate_locks: Dict[str, threading.Lock] = {}
_last_call_ts: Dict[str, float] = {}
_meta_lock = threading.Lock()

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\s*[:\s/]\s*|arxiv\.org/(?:abs|pdf)/)(\d{4}\.\d{4,5}(?:v\d+)?)",
    re.IGNORECASE,
)
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)", re.IGNORECASE)


def normalize_title(title: str) -> str:
    """Lowercase alphanumeric normalization for fuzzy/exact title deduping."""
    return _NON_ALNUM_RE.sub(" ", (title or "").lower()).strip()


def normalize_doi(doi: Optional[str]) -> str:
    if not doi:
        return ""
    cleaned = doi.strip()
    cleaned = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", cleaned, flags=re.IGNORECASE)
    return cleaned.rstrip(".,;)]}").lower()


def normalize_arxiv_id(arxiv_id: Optional[str]) -> str:
    if not arxiv_id:
        return ""
    cleaned = arxiv_id.strip()
    cleaned = re.sub(r"^https?://arxiv\.org/(?:abs|pdf)/", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^arxiv:", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\.pdf$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"v\d+$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.rstrip(".,;)]}").lower()


def extract_doi(text: str) -> str:
    m = _DOI_RE.search(text or "")
    return normalize_doi(m.group(1)) if m else ""


def extract_arxiv_id(text: str) -> str:
    m = _ARXIV_ID_RE.search(text or "")
    return normalize_arxiv_id(m.group(1)) if m else ""


def title_similarity(a: str, b: str) -> float:
    """Token Jaccard similarity between two normalized paper titles."""
    ta = set(normalize_title(a).split())
    tb = set(normalize_title(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# ── Polite per-source rate limiting ───────────────────────────────────────────
def polite_wait(source_name: str, min_interval_s: float) -> None:
    """Sleep if needed so consecutive HTTP calls to `source_name` stay polite."""
    if min_interval_s <= 0:
        return
    with _meta_lock:
        lock = _rate_locks.setdefault(source_name, threading.Lock())
    with lock:
        now = time.monotonic()
        last = _last_call_ts.get(source_name, 0.0)
        wait_for = min_interval_s - (now - last)
        if wait_for > 0:
            time.sleep(wait_for)
        _last_call_ts[source_name] = time.monotonic()


# ── Redis (24h) + in-memory fallback cache ────────────────────────────────────
def _get_redis_client() -> Any:
    try:
        import redis

        url = settings.REDIS_URL
        if not url:
            return None
        return redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=0.5)
    except Exception:
        return None


def _make_cache_key(source: str, op: str, query: str) -> str:
    digest = hashlib.sha256(f"{source}:{op}:{query}".encode("utf-8")).hexdigest()[:32]
    return f"scholar:{source}:{op}:{digest}"


def cache_get(
    source: str,
    op: str,
    query: str,
    redis_client: Any = None,
) -> Optional[Any]:
    key = _make_cache_key(source, op, query)
    client = redis_client if redis_client is not None else _get_redis_client()
    if client is not None:
        try:
            raw = client.get(key)
            if raw is not None:
                return json.loads(raw)
        except Exception as exc:
            logger.debug(f"[SCHOLAR] redis cache get skipped ({source}): {exc}")

    with _mem_lock:
        entry = _mem_cache.get(key)
        if entry and entry[1] > time.monotonic():
            return entry[0]
        _mem_cache.pop(key, None)
    return None


def cache_set(
    source: str,
    op: str,
    query: str,
    value: Any,
    ttl_seconds: Optional[int] = None,
    redis_client: Any = None,
) -> None:
    ttl = int(ttl_seconds if ttl_seconds is not None else settings.SCHOLAR_CACHE_TTL_SECONDS)
    if ttl <= 0:
        return
    key = _make_cache_key(source, op, query)
    client = redis_client if redis_client is not None else _get_redis_client()
    if client is not None:
        try:
            client.setex(key, ttl, json.dumps(value))
        except Exception as exc:
            logger.debug(f"[SCHOLAR] redis cache set skipped ({source}): {exc}")

    with _mem_lock:
        if len(_mem_cache) >= _MEM_CACHE_MAX:
            now = time.monotonic()
            expired = [k for k, (_, exp) in _mem_cache.items() if exp <= now]
            for k in expired:
                del _mem_cache[k]
            if len(_mem_cache) >= _MEM_CACHE_MAX:
                oldest = min(_mem_cache, key=lambda k: _mem_cache[k][1])
                del _mem_cache[oldest]
        _mem_cache[key] = (value, time.monotonic() + ttl)


def clear_memory_cache() -> None:
    """Clear the process-local scholar fallback cache (useful for tests)."""
    with _mem_lock:
        _mem_cache.clear()


# ── Unified interface ─────────────────────────────────────────────────────────
class ScholarSource(ABC):
    """Common interface for scholarly metadata providers."""

    name: str = "scholar"

    @abstractmethod
    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Search scholarly papers matching `query`."""

    @abstractmethod
    async def lookup_by_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        """Resolve a single paper by DOI."""

    @abstractmethod
    async def lookup_by_title(
        self,
        title: str,
        year: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Resolve a single paper by title (and optional publication year)."""


class ArxivScholarAdapter(ScholarSource):
    """Adapter exposing existing ArxivService through the ScholarSource protocol."""

    name = "arxiv"

    def __init__(self, service: Any = None, redis_client: Any = None):
        if service is None:
            from src.research_intelligence_system.tools.arxiv_service import ArxivService

            service = ArxivService()
        self.service = service
        self.redis_client = redis_client

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        cached = cache_get(self.name, "search", f"{query}:{max_results}", self.redis_client)
        if cached is not None:
            return cached
        results = await self.service.search(query, max_results=max_results)
        normalized = [
            {
                "title": r.get("title", ""),
                "abstract": r.get("abstract", ""),
                "authors": list(r.get("authors") or []),
                "year": r.get("year") or None,
                "doi": extract_doi(r.get("doi", "") or r.get("abstract", "")),
                "arxiv_id": normalize_arxiv_id(r.get("arxiv_id")),
                "url": r.get("url", ""),
                "venue": "arXiv",
                "citation_count": r.get("citation_count"),
                "external_id": normalize_arxiv_id(r.get("arxiv_id")) or "",
                "source": "arxiv",
                "referenced_ids": [],
            }
            for r in (results or [])
        ]
        if normalized:
            cache_set(self.name, "search", f"{query}:{max_results}", normalized, redis_client=self.redis_client)
        return normalized

    async def lookup_by_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        return None

    async def lookup_by_arxiv_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        norm = normalize_arxiv_id(arxiv_id)
        if not norm:
            return None
        cached = cache_get(self.name, "arxiv_id", norm, self.redis_client)
        if cached is not None:
            return cached or None
        results = await self.service.search(f"id:{norm}", max_results=1)
        if not results:
            results = await self.service.search(norm, max_results=2)
        for r in results or []:
            rid = normalize_arxiv_id(r.get("arxiv_id"))
            if rid == norm or norm in (r.get("url") or ""):
                item = {
                    "title": r.get("title", ""),
                    "abstract": r.get("abstract", ""),
                    "authors": list(r.get("authors") or []),
                    "year": r.get("year") or None,
                    "doi": "",
                    "arxiv_id": rid or norm,
                    "url": r.get("url") or f"https://arxiv.org/abs/{norm}",
                    "venue": "arXiv",
                    "citation_count": None,
                    "external_id": rid or norm,
                    "source": "arxiv",
                    "referenced_ids": [],
                }
                cache_set(self.name, "arxiv_id", norm, item, redis_client=self.redis_client)
                return item
        return None

    async def lookup_by_title(
        self,
        title: str,
        year: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        clean = (title or "").strip()
        if len(clean) < 6:
            return None
        results = await self.search(clean[:120], max_results=3)
        best: Optional[Dict[str, Any]] = None
        best_sim = 0.0
        for r in results:
            sim = title_similarity(clean, r.get("title", ""))
            if sim > best_sim:
                best_sim = sim
                best = r
        if best and best_sim >= 0.72:
            if year and best.get("year") and abs(int(best["year"]) - int(year)) > 2:
                return None
            return best
        return None


async def run_in_scholar_thread(fn, *args, **kwargs):
    """Run blocking HTTP lookup in a thread without stalling the event loop."""
    return await asyncio.to_thread(fn, *args, **kwargs)
