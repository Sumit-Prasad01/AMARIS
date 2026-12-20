"""
reference_parser.py — Parse `references_raw` into structured citations, resolve
them via OpenAlex -> Semantic Scholar -> arXiv, cross-link against uploaded
papers, and merge/rank multi-source related-paper discoveries with
bibliographic coupling.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, Dict, List, Optional, Sequence, Set

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.tools.openalex import OpenAlexSource
from src.research_intelligence_system.tools.scholar import (
    ArxivScholarAdapter,
    ScholarSource,
    extract_arxiv_id,
    extract_doi,
    normalize_arxiv_id,
    normalize_doi,
    normalize_title,
    title_similarity,
)
from src.research_intelligence_system.tools.semantic_scholar import SemanticScholarSource
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.text_utils import clean_paper_title, parse_llm_json

logger = get_logger(__name__)

_REF_MARKER_RE = re.compile(r"^\s*(?:\[(\d{1,3})\]|(\d{1,3})\.)\s+")
_YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-3]\d)[a-z]?\b")
_TRAILING_DOT_RE = re.compile(r"\.\s+")
_HEADING_ONLY_RE = re.compile(r"^\s*(?:references|bibliography)\s*$", re.IGNORECASE)
_MULTI_WS_RE = re.compile(r"\s+")


def _split_reference_entries(references_raw: str) -> List[str]:
    """Split a raw References section into individual citation strings."""
    text = (references_raw or "").strip()
    if not text:
        return []

    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not _HEADING_ONLY_RE.match(ln)]
    if not lines:
        return []

    # Case 1: numbered markers ([1] ..., or 1. ...)
    marker_hits = sum(1 for ln in lines if _REF_MARKER_RE.match(ln))
    if marker_hits >= 1:
        entries: List[str] = []
        buf: List[str] = []
        for ln in lines:
            if _REF_MARKER_RE.match(ln):
                if buf:
                    entries.append(" ".join(buf))
                buf = [ln]
            else:
                if buf:
                    buf.append(ln)
                else:
                    buf = [ln]
        if buf:
            entries.append(" ".join(buf))
        return [e for e in entries if len(e) >= 20]

    # Case 2: blank-line separated blocks
    blocks = [
        _MULTI_WS_RE.sub(" ", b).strip()
        for b in re.split(r"\n\s*\n", text)
        if not _HEADING_ONLY_RE.match(b.strip())
    ]
    blocks = [b for b in blocks if len(b) >= 20]
    if len(blocks) > 1:
        return blocks

    # Case 3: one reference per line
    if len(lines) > 1:
        return [ln for ln in lines if len(ln) >= 20]
    return [text] if len(text) >= 20 else []


def _extract_fields_heuristic(raw: str, fallback_idx: int) -> Dict[str, Any]:
    cleaned = _MULTI_WS_RE.sub(" ", raw).strip()
    m = _REF_MARKER_RE.match(cleaned)
    if m:
        ref_index = int(m.group(1) or m.group(2))
        body = cleaned[m.end() :].strip()
    else:
        ref_index = fallback_idx
        body = cleaned

    doi = extract_doi(body)
    arxiv_id = extract_arxiv_id(body)
    year_match = _YEAR_RE.search(body)
    year = int(year_match.group(1)) if year_match else None

    authors_part = ""
    title = ""

    # Common style A: "Authors (2020). Title text. Venue..."
    paren_yr = re.search(r"\(\s*(19[5-9]\d|20[0-3]\d)[a-z]?\s*\)\.?\s*", body)
    if paren_yr:
        authors_part = body[: paren_yr.start()].strip(" ,.")
        after = body[paren_yr.end() :].strip()
        title = _TRAILING_DOT_RE.split(after, maxsplit=1)[0].strip(" .\"“”")
    else:
        # Common style B: "Authors. Title text. Venue, 2020."
        segments = [s.strip(" \"“”") for s in _TRAILING_DOT_RE.split(body) if s.strip()]
        if len(segments) >= 2:
            # Skip short initial segments like "A." / "J." when grouping authors
            if len(segments[0]) > 15 and "," in segments[0]:
                authors_part = segments[0]
                title = segments[1]
            elif len(segments) >= 3 and _YEAR_RE.fullmatch(segments[1]):
                authors_part = segments[0]
                title = segments[2]
            else:
                # Pick longest plausible title segment not containing 'et al' or URL
                cand = [
                    s
                    for s in segments[:4]
                    if "http" not in s.lower()
                    and "arxiv:" not in s.lower()
                    and "doi:" not in s.lower()
                    and len(s) >= 12
                ]
                title = cand[1] if len(cand) >= 2 else (cand[0] if cand else segments[0])
                authors_part = segments[0] if cand and title != segments[0] else ""
        else:
            title = body[:200]

    # Strip trailing venue/arxiv hints from extracted title
    title = re.sub(r"\s*(?:In\s+|arXiv:\s*|doi:\s*).*$", "", title, flags=re.IGNORECASE).strip(" .;,")
    if len(title) > 250:
        title = title[:250].rsplit(" ", 1)[0]

    authors: List[str] = []
    if authors_part:
        raw_auths = re.split(r",\s*|\s+and\s+|\s*&\s*", authors_part)
        authors = [a.strip(" .") for a in raw_auths if 2 <= len(a.strip(" .")) <= 60][:8]

    return {
        "ref_index": ref_index,
        "raw_text": cleaned[:1200],
        "title": title,
        "authors": authors,
        "year": year,
        "doi": doi,
        "arxiv_id": arxiv_id,
    }


def parse_references_raw(
    references_raw: str,
    llm: Any = None,
    max_entries: int = 80,
) -> List[Dict[str, Any]]:
    """Parse raw references text into structured reference dicts."""
    raw_entries = _split_reference_entries(references_raw)[:max_entries]
    if not raw_entries:
        return []

    parsed = [_extract_fields_heuristic(entry, i + 1) for i, entry in enumerate(raw_entries)]

    # Optional LLM repair for entries where heuristic failed to extract a clean title
    if llm is not None:
        weak_indices = [
            i for i, item in enumerate(parsed) if len(item.get("title", "")) < 10
        ][:20]
        if weak_indices:
            numbered = "\n".join(
                f"{idx}: {parsed[idx]['raw_text'][:300]}" for idx in weak_indices
            )
            prompt = (
                "Extract citation metadata as JSON only. Return a JSON object "
                '{"items": [{"index": int, "title": str, "authors": [str], '
                '"year": int|null, "doi": str, "arxiv_id": str}]}.\n\n'
                f"References:\n{numbered}"
            )
            try:
                resp = llm.invoke(prompt)
                data = parse_llm_json(getattr(resp, "content", str(resp)))
                for row in data.get("items", []) if isinstance(data, dict) else []:
                    idx = row.get("index")
                    if isinstance(idx, int) and 0 <= idx < len(parsed):
                        target = parsed[idx]
                        if row.get("title") and len(str(row["title"])) >= 6:
                            target["title"] = str(row["title"]).strip()[:250]
                        if row.get("authors") and isinstance(row["authors"], list):
                            target["authors"] = [str(a)[:60] for a in row["authors"][:8]]
                        if row.get("year") and str(row["year"]).isdigit():
                            target["year"] = int(row["year"])
                        if row.get("doi") and not target["doi"]:
                            target["doi"] = normalize_doi(str(row["doi"]))
                        if row.get("arxiv_id") and not target["arxiv_id"]:
                            target["arxiv_id"] = normalize_arxiv_id(str(row["arxiv_id"]))
            except Exception as exc:
                logger.warning(f"[REFS] optional LLM reference repair skipped: {exc}")

    return parsed


def default_scholar_sources(redis_client: Any = None) -> List[ScholarSource]:
    """Default fallback order: OpenAlex -> Semantic Scholar -> arXiv."""
    return [
        OpenAlexSource(redis_client=redis_client),
        SemanticScholarSource(redis_client=redis_client),
        ArxivScholarAdapter(redis_client=redis_client),
    ]


async def resolve_reference(
    entry: Dict[str, Any],
    sources: Optional[Sequence[ScholarSource]] = None,
) -> Dict[str, Any]:
    """Resolve a single parsed reference via OpenAlex -> Semantic Scholar -> arXiv."""
    providers = list(sources) if sources is not None else default_scholar_sources()
    doi = normalize_doi(entry.get("doi"))
    arxiv_id = normalize_arxiv_id(entry.get("arxiv_id"))
    title = str(entry.get("title") or "").strip()
    year = entry.get("year")
    match: Optional[Dict[str, Any]] = None

    # 1. Exact DOI lookup
    if doi:
        for src in providers:
            match = await src.lookup_by_doi(doi)
            if match:
                break

    # 2. Exact arXiv ID lookup
    if not match and arxiv_id:
        for src in providers:
            fn = getattr(src, "lookup_by_arxiv_id", None)
            if fn is not None:
                match = await fn(arxiv_id)
                if match:
                    break

    # 3. Title + year lookup
    if not match and len(title) >= 8:
        for src in providers:
            match = await src.lookup_by_title(title, year=year)
            if match:
                break

    if match:
        return {
            **entry,
            "title": match.get("title") or title,
            "authors": match.get("authors") or entry.get("authors") or [],
            "year": match.get("year") or year,
            "doi": match.get("doi") or doi,
            "arxiv_id": match.get("arxiv_id") or arxiv_id,
            "venue": match.get("venue") or "",
            "url": match.get("url") or (f"https://doi.org/{doi}" if doi else ""),
            "citation_count": match.get("citation_count"),
            "external_id": match.get("external_id") or match.get("doi") or match.get("arxiv_id") or "",
            "resolved": True,
            "resolved_source": match.get("source") or "",
            "referenced_ids": list(match.get("referenced_ids") or []),
            "linked_paper_id": None,
        }

    return {
        **entry,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "venue": "",
        "url": (
            f"https://doi.org/{doi}"
            if doi
            else f"https://arxiv.org/abs/{arxiv_id}"
            if arxiv_id
            else ""
        ),
        "citation_count": None,
        "external_id": doi or arxiv_id or normalize_title(title)[:80],
        "resolved": False,
        "resolved_source": "",
        "referenced_ids": [],
        "linked_paper_id": None,
    }


def _match_uploaded_paper(
    ref: Dict[str, Any],
    uploaded_papers: Sequence[Dict[str, Any]],
    self_paper_id: str = "",
) -> Optional[str]:
    """Cross-link a citation to another uploaded paper in the same chat if it matches."""
    ref_doi = normalize_doi(ref.get("doi"))
    ref_arxiv = normalize_arxiv_id(ref.get("arxiv_id"))
    ref_title = str(ref.get("title") or "")

    for paper in uploaded_papers:
        pid = str(paper.get("paper_id") or "")
        if not pid or pid == str(self_paper_id):
            continue
        p_doi = normalize_doi(paper.get("doi"))
        p_arxiv = normalize_arxiv_id(paper.get("arxiv_id"))
        p_title = str(paper.get("title") or paper.get("filename") or "")

        if ref_doi and p_doi and ref_doi == p_doi:
            return pid
        if ref_arxiv and p_arxiv and ref_arxiv == p_arxiv:
            return pid
        if ref_title and p_title and title_similarity(ref_title, clean_paper_title(p_title)) >= 0.80:
            return pid
    return None


async def resolve_references_batch(
    entries: Sequence[Dict[str, Any]],
    uploaded_papers: Optional[Sequence[Dict[str, Any]]] = None,
    self_paper_id: str = "",
    sources: Optional[Sequence[ScholarSource]] = None,
    max_resolve: Optional[int] = None,
    concurrency: int = 3,
) -> Dict[str, Any]:
    """Resolve references concurrently and cross-link uploaded papers in the chat."""
    limit = int(max_resolve if max_resolve is not None else settings.REFERENCE_MAX_RESOLVE)
    target_entries = list(entries)[:limit]
    if not target_entries:
        return {
            "references": [],
            "resolved_count": 0,
            "unresolved_count": 0,
            "resolution_rate": 0.0,
        }

    providers = list(sources) if sources is not None else default_scholar_sources()
    sem = asyncio.Semaphore(max(1, concurrency))

    async def _one(item: Dict[str, Any]) -> Dict[str, Any]:
        async with sem:
            try:
                resolved = await resolve_reference(item, sources=providers)
            except Exception as exc:
                logger.warning(f"[REFS] resolve failed: {exc}")
                resolved = {**item, "resolved": False, "resolved_source": "", "linked_paper_id": None}
            if uploaded_papers:
                resolved["linked_paper_id"] = _match_uploaded_paper(
                    resolved, uploaded_papers, self_paper_id=self_paper_id
                )
            return resolved

    results = await asyncio.gather(*[_one(e) for e in target_entries])
    resolved_count = sum(1 for r in results if r.get("resolved"))
    unresolved_count = len(results) - resolved_count
    rate = round(resolved_count / len(results), 4) if results else 0.0
    logger.info(
        f"[REFS] resolved {resolved_count}/{len(results)} ({rate:.0%}) "
        f"cross_linked={sum(1 for r in results if r.get('linked_paper_id'))}"
    )
    return {
        "references": list(results),
        "resolved_count": resolved_count,
        "unresolved_count": unresolved_count,
        "resolution_rate": rate,
    }


def _build_discovery_query(entities: Dict[str, Any], title: str = "") -> str:
    tokens: List[str] = []
    for key, cap in (("models", 2), ("datasets", 1), ("methods", 1)):
        for raw in (entities or {}).get(key, [])[:cap]:
            cleaned = re.sub(r"[^A-Za-z0-9\- ]+", " ", str(raw)).strip()
            if len(cleaned) >= 3 and cleaned.lower() not in {t.lower() for t in tokens}:
                tokens.append(cleaned)
    if not tokens and title:
        tokens = clean_paper_title(title).replace("-", " ").split()[:5]
    return " ".join(tokens)[:120].strip()


def _dedupe_key(item: Dict[str, Any]) -> str:
    doi = normalize_doi(item.get("doi"))
    if doi:
        return f"doi:{doi}"
    arxiv_id = normalize_arxiv_id(item.get("arxiv_id"))
    if arxiv_id:
        return f"arxiv:{arxiv_id}"
    return f"title:{normalize_title(item.get('title', ''))}"


async def discover_related_papers(
    entities: Dict[str, Any],
    title: str = "",
    resolved_references: Optional[Sequence[Dict[str, Any]]] = None,
    sources: Optional[Sequence[ScholarSource]] = None,
    max_results: int = 8,
    per_source: int = 5,
) -> List[Dict[str, Any]]:
    """
    Query arXiv, OpenAlex, and Semantic Scholar, dedupe by DOI/arXiv ID/title,
    and rank by combining entity-query relevance + bibliographic coupling with
    the uploaded paper's resolved references.
    """
    query = _build_discovery_query(entities, title=title)
    if not query:
        return []

    providers = list(sources) if sources is not None else [
        ArxivScholarAdapter(),
        OpenAlexSource(),
        SemanticScholarSource(),
    ]

    async def _fetch(src: ScholarSource) -> List[Dict[str, Any]]:
        try:
            return await src.search(query, max_results=per_source)
        except Exception as exc:
            logger.warning(f"[DISCOVER] {src.name} search failed: {exc}")
            return []

    batches = await asyncio.gather(*[_fetch(s) for s in providers])

    # Build bibliographic coupling set from the uploaded paper's resolved refs
    ref_ids: Set[str] = set()
    ref_dois: Set[str] = set()
    ref_titles: Set[str] = set()
    for r in resolved_references or []:
        if r.get("external_id"):
            ref_ids.add(str(r["external_id"]))
        if r.get("doi"):
            ref_dois.add(normalize_doi(r["doi"]))
        if r.get("title"):
            ref_titles.add(normalize_title(r["title"]))

    query_tokens = set(normalize_title(query).split())
    self_title_norm = normalize_title(clean_paper_title(title))

    merged: Dict[str, Dict[str, Any]] = {}
    for batch in batches:
        for item in batch:
            item_title = str(item.get("title") or "").strip()
            if not item_title:
                continue
            # Exclude the uploaded paper itself
            if self_title_norm and title_similarity(self_title_norm, item_title) >= 0.88:
                continue

            key = _dedupe_key(item)
            src_name = str(item.get("source") or "unknown")
            if key in merged:
                existing = merged[key]
                existing_sources = set(existing.get("sources") or [])
                existing_sources.add(src_name)
                existing["sources"] = sorted(existing_sources)
                # Prefer richer metadata
                for field in ("abstract", "doi", "arxiv_id", "venue", "url", "citation_count"):
                    if not existing.get(field) and item.get(field):
                        existing[field] = item[field]
                if item.get("referenced_ids"):
                    merged_refs = set(existing.get("referenced_ids") or [])
                    merged_refs.update(item["referenced_ids"])
                    existing["referenced_ids"] = sorted(merged_refs)
            else:
                merged[key] = {
                    **item,
                    "source": src_name,
                    "sources": [src_name],
                }

    ranked: List[Dict[str, Any]] = []
    for item in merged.values():
        text_tokens = set(
            normalize_title(f"{item.get('title', '')} {item.get('abstract', '')}").split()
        )
        overlap = len(query_tokens & text_tokens) / max(1, len(query_tokens))
        cand_refs = set(str(x) for x in (item.get("referenced_ids") or []))
        coupling = len(cand_refs & ref_ids) if ref_ids and cand_refs else 0
        cites_overlap_bonus = (
            1
            if (item.get("doi") and normalize_doi(item["doi"]) in ref_dois)
            or (item.get("title") and normalize_title(item["title"]) in ref_titles)
            else 0
        )
        multi_source_bonus = 0.15 * (len(item.get("sources") or []) - 1)
        score = round(overlap + 0.25 * min(coupling, 4) + 0.2 * cites_overlap_bonus + multi_source_bonus, 4)

        reasons: List[str] = []
        if overlap > 0:
            reasons.append(f"entity match ({overlap:.0%})")
        if coupling > 0:
            reasons.append(f"{coupling} shared ref(s)")
        if cites_overlap_bonus:
            reasons.append("cited by uploaded paper")
        if len(item.get("sources") or []) > 1:
            reasons.append(f"verified in {len(item['sources'])} sources")
        if not reasons:
            reasons.append(f"returned by {', '.join(item.get('sources') or ['search'])}")

        ranked.append(
            {
                "title": item.get("title", ""),
                "abstract": item.get("abstract", ""),
                "authors": item.get("authors", []),
                "year": item.get("year") or "",
                "doi": item.get("doi", ""),
                "arxiv_id": item.get("arxiv_id", ""),
                "url": item.get("url", ""),
                "venue": item.get("venue", ""),
                "citation_count": item.get("citation_count"),
                "source": item.get("source", "arxiv"),
                "sources": item.get("sources", []),
                "relevance_score": score,
                "bibliographic_coupling": coupling,
                "why_suggested": "; ".join(reasons),
            }
        )

    ranked.sort(
        key=lambda r: (
            r["relevance_score"],
            r["bibliographic_coupling"],
            int(r.get("citation_count") or 0),
        ),
        reverse=True,
    )
    return ranked[:max_results]
