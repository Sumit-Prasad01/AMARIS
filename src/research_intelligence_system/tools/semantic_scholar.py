"""
semantic_scholar.py — Semantic Scholar Graph API ScholarSource client.
Supports search, DOI lookup, arXiv ID lookup, title lookup, 24h Redis caching,
and polite rate limiting.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import requests

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.tools.scholar import (
    ScholarSource,
    cache_get,
    cache_set,
    normalize_arxiv_id,
    normalize_doi,
    polite_wait,
    run_in_scholar_thread,
    title_similarity,
)
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_S2_BASE = "https://api.semanticscholar.org/graph/v1/paper"
_S2_FIELDS = "paperId,title,abstract,year,authors,externalIds,venue,url,citationCount"


def _normalize_paper(paper: Dict[str, Any]) -> Dict[str, Any]:
    ext = paper.get("externalIds") or {}
    doi = normalize_doi(ext.get("DOI"))
    arxiv_id = normalize_arxiv_id(ext.get("ArXiv"))
    authors = [
        str(a["name"])
        for a in (paper.get("authors") or [])[:5]
        if isinstance(a, dict) and a.get("name")
    ]
    pid = str(paper.get("paperId") or "")
    url = (
        str(paper.get("url") or "")
        or (f"https://doi.org/{doi}" if doi else "")
        or (f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else "")
    )
    return {
        "title": str(paper.get("title") or "").strip(),
        "abstract": str(paper.get("abstract") or "")[:600],
        "authors": authors,
        "year": paper.get("year") or None,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "url": url,
        "venue": str(paper.get("venue") or ""),
        "citation_count": paper.get("citationCount"),
        "external_id": pid or doi or arxiv_id,
        "source": "semantic_scholar",
        "referenced_ids": [],
    }


class SemanticScholarSource(ScholarSource):
    """ScholarSource implementation backed by the Semantic Scholar Graph API."""

    name = "semantic_scholar"

    def __init__(
        self,
        api_key: Optional[str] = None,
        redis_client: Any = None,
        http_get: Optional[Callable[..., Any]] = None,
        min_interval_s: Optional[float] = None,
        timeout_s: float = 12.0,
    ):
        self.api_key = (api_key if api_key is not None else settings.SEMANTIC_SCHOLAR_API_KEY) or ""
        self.redis_client = redis_client
        self._http_get = http_get or requests.get
        self.min_interval_s = (
            min_interval_s if min_interval_s is not None else (0.15 if self.api_key else 1.0)
        )
        self.timeout_s = timeout_s

    def _headers(self) -> Dict[str, str]:
        headers = {"Accept": "application/json", "User-Agent": "AMARIS/1.0"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    def _get_json(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        polite_wait(self.name, self.min_interval_s)
        try:
            resp = self._http_get(
                url,
                params=params,
                headers=self._headers(),
                timeout=self.timeout_s,
            )
            if resp.status_code == 404:
                return None
            if resp.status_code == 429:
                logger.warning("[S2] rate limited (429)")
                return None
            if resp.status_code != 200:
                logger.warning(f"[S2] HTTP {resp.status_code} for {url}")
                return None
            return resp.json()
        except Exception as exc:
            logger.warning(f"[S2] request failed: {exc}")
            return None

    async def search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        clean = (query or "").strip()[:200]
        if not clean:
            return []
        cache_q = f"{clean}:{max_results}"
        cached = cache_get(self.name, "search", cache_q, self.redis_client)
        if cached is not None:
            return cached

        def _do() -> List[Dict[str, Any]]:
            data = self._get_json(
                f"{_S2_BASE}/search",
                params={
                    "query": clean,
                    "limit": max(1, min(int(max_results), 20)),
                    "fields": _S2_FIELDS,
                },
            )
            if not data:
                return []
            items = data.get("data") or []
            return [p for p in (_normalize_paper(it) for it in items) if p["title"]]

        results = await run_in_scholar_thread(_do)
        if results:
            cache_set(self.name, "search", cache_q, results, redis_client=self.redis_client)
        return results

    async def lookup_by_doi(self, doi: str) -> Optional[Dict[str, Any]]:
        norm = normalize_doi(doi)
        if not norm:
            return None
        cached = cache_get(self.name, "doi", norm, self.redis_client)
        if cached is not None:
            return cached or None

        def _do() -> Optional[Dict[str, Any]]:
            data = self._get_json(f"{_S2_BASE}/DOI:{norm}", params={"fields": _S2_FIELDS})
            if not data or not data.get("title"):
                return None
            return _normalize_paper(data)

        result = await run_in_scholar_thread(_do)
        cache_set(self.name, "doi", norm, result or {}, redis_client=self.redis_client)
        return result

    async def lookup_by_arxiv_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        norm = normalize_arxiv_id(arxiv_id)
        if not norm:
            return None
        cached = cache_get(self.name, "arxiv_id", norm, self.redis_client)
        if cached is not None:
            return cached or None

        def _do() -> Optional[Dict[str, Any]]:
            data = self._get_json(f"{_S2_BASE}/ARXIV:{norm}", params={"fields": _S2_FIELDS})
            if not data or not data.get("title"):
                return None
            return _normalize_paper(data)

        result = await run_in_scholar_thread(_do)
        cache_set(self.name, "arxiv_id", norm, result or {}, redis_client=self.redis_client)
        return result

    async def lookup_by_title(
        self,
        title: str,
        year: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        clean = (title or "").strip()
        if len(clean) < 6:
            return None
        cache_q = f"{clean.lower()}:{year or ''}"
        cached = cache_get(self.name, "title", cache_q, self.redis_client)
        if cached is not None:
            return cached or None

        candidates = await self.search(clean[:160], max_results=4)
        best: Optional[Dict[str, Any]] = None
        best_sim = 0.0
        for item in candidates:
            sim = title_similarity(clean, item.get("title", ""))
            if year and item.get("year") and abs(int(item["year"]) - int(year)) <= 1:
                sim += 0.05
            if sim > best_sim:
                best_sim = sim
                best = item
        if best and title_similarity(clean, best.get("title", "")) >= 0.72:
            cache_set(self.name, "title", cache_q, best, redis_client=self.redis_client)
            return best
        cache_set(self.name, "title", cache_q, {}, redis_client=self.redis_client)
        return None
