"""
openalex.py — OpenAlex ScholarSource client (free, no key required).
Supports search, DOI lookup, title lookup, 24h Redis caching, and polite rate limiting.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

import requests

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.tools.scholar import (
    ScholarSource,
    cache_get,
    cache_set,
    extract_arxiv_id,
    normalize_doi,
    polite_wait,
    run_in_scholar_thread,
    title_similarity,
)
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_OPENALEX_BASE = "https://api.openalex.org/works"
_SELECT_FIELDS = (
    "id,doi,title,publication_year,abstract_inverted_index,authorships,"
    "primary_location,ids,cited_by_count,referenced_works"
)


def _reconstruct_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    pos_map: Dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(positions, list):
            continue
        for p in positions:
            if isinstance(p, int) and p >= 0:
                pos_map[p] = word
    if not pos_map:
        return ""
    return " ".join(pos_map[i] for i in sorted(pos_map.keys()))[:600]


def _normalize_work(work: Dict[str, Any]) -> Dict[str, Any]:
    raw_id = str(work.get("id") or "")
    short_id = raw_id.rsplit("/", 1)[-1] if raw_id else ""
    doi = normalize_doi(work.get("doi"))
    ids = work.get("ids") or {}
    arxiv_id = extract_arxiv_id(str(ids.get("arxiv") or ""))
    primary_loc = work.get("primary_location") or {}
    source_obj = primary_loc.get("source") or {}
    venue = str(source_obj.get("display_name") or "")
    if not arxiv_id:
        landing = str(primary_loc.get("landing_page_url") or "")
        arxiv_id = extract_arxiv_id(landing)

    authors: List[str] = []
    for auth in (work.get("authorships") or [])[:5]:
        name = ((auth or {}).get("author") or {}).get("display_name")
        if name:
            authors.append(str(name))

    url = (
        str(primary_loc.get("landing_page_url") or "")
        or (f"https://doi.org/{doi}" if doi else "")
        or raw_id
    )
    ref_ids = [
        str(r).rsplit("/", 1)[-1]
        for r in (work.get("referenced_works") or [])[:60]
        if r
    ]

    return {
        "title": str(work.get("title") or "").strip(),
        "abstract": _reconstruct_abstract(work.get("abstract_inverted_index")),
        "authors": authors,
        "year": work.get("publication_year") or None,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "url": url,
        "venue": venue,
        "citation_count": work.get("cited_by_count"),
        "external_id": short_id or doi or arxiv_id,
        "source": "openalex",
        "referenced_ids": ref_ids,
    }


class OpenAlexSource(ScholarSource):
    """ScholarSource implementation backed by the public OpenAlex Works API."""

    name = "openalex"

    def __init__(
        self,
        email: Optional[str] = None,
        redis_client: Any = None,
        http_get: Optional[Callable[..., Any]] = None,
        min_interval_s: float = 0.15,
        timeout_s: float = 12.0,
    ):
        self.email = (email if email is not None else settings.OPENALEX_EMAIL) or ""
        self.redis_client = redis_client
        self._http_get = http_get or requests.get
        self.min_interval_s = min_interval_s
        self.timeout_s = timeout_s

    def _headers(self) -> Dict[str, str]:
        ua = f"AMARIS/1.0 (mailto:{self.email})" if self.email else "AMARIS/1.0"
        return {"User-Agent": ua, "Accept": "application/json"}

    def _get_json(self, url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        polite_wait(self.name, self.min_interval_s)
        req_params = dict(params or {})
        if self.email:
            req_params["mailto"] = self.email
        try:
            resp = self._http_get(
                url,
                params=req_params,
                headers=self._headers(),
                timeout=self.timeout_s,
            )
            if resp.status_code == 404:
                return None
            if resp.status_code != 200:
                logger.warning(f"[OPENALEX] HTTP {resp.status_code} for {url}")
                return None
            return resp.json()
        except Exception as exc:
            logger.warning(f"[OPENALEX] request failed: {exc}")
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
                _OPENALEX_BASE,
                params={
                    "search": clean,
                    "per-page": max(1, min(int(max_results), 25)),
                    "select": _SELECT_FIELDS,
                },
            )
            if not data:
                return []
            works = data.get("results") or []
            return [w for w in (_normalize_work(item) for item in works) if w["title"]]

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
            data = self._get_json(
                f"{_OPENALEX_BASE}/https://doi.org/{norm}",
                params={"select": _SELECT_FIELDS},
            )
            if not data or not data.get("title"):
                return None
            return _normalize_work(data)

        result = await run_in_scholar_thread(_do)
        cache_set(self.name, "doi", norm, result or {}, redis_client=self.redis_client)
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

        candidates = await self.search(clean[:160], max_results=5)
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
