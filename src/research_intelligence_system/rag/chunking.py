"""
chunking.py — Phase 16 retrieval-quality helpers:
- Contextual chunk header formatting (`Paper | Section | p. N`)
- Sentence-window chunking for chunking ablations
- Token-Jaccard MMR deduplication & diversification (0 API calls)
- Parent/neighbor chunk context expansion
- Lightweight query-side helpers (history rewrite + multi-query expansion)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_HASH_PREFIX_RE = re.compile(r"^[a-f0-9]{32}_")


def _clean_doc_label(filename: str) -> str:
    clean = _HASH_PREFIX_RE.sub("", str(filename or "").strip())
    clean = re.sub(r"\.pdf$", "", clean, flags=re.IGNORECASE)
    return clean.replace("_", " ").strip() or "Paper"


def format_contextual_header(
    source_filename: str = "",
    section: str = "",
    page_number: Optional[int] = None,
) -> str:
    """Format a compact contextual header prepended to embedded text."""
    parts: List[str] = []
    if source_filename:
        parts.append(_clean_doc_label(source_filename)[:60])
    if section:
        parts.append(str(section).strip().title())
    if page_number is not None and int(page_number) >= 1:
        parts.append(f"p. {int(page_number)}")
    return " | ".join(parts)


def prepend_contextual_header(
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Prepend `Paper | Section | p. N` header to `text` for higher-signal embeddings."""
    meta = metadata or {}
    header = format_contextual_header(
        source_filename=str(meta.get("source_filename") or meta.get("filename") or ""),
        section=str(meta.get("section") or ""),
        page_number=meta.get("page_number"),
    )
    if not header:
        return text
    return f"[{header}]\n{text}"


def build_sentence_window_chunks(
    text: str,
    window_size: int = 3,
    stride: int = 1,
    metadata: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    """Build overlapping sentence-window chunks for chunking-strategy experiments."""
    raw = (text or "").strip()
    if not raw:
        return []
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(raw) if len(s.strip()) >= 15]
    if not sents:
        return [Document(page_content=raw, metadata=dict(metadata or {}))]
    win = max(1, int(window_size))
    step = max(1, int(stride))
    base_meta = dict(metadata or {})
    docs: List[Document] = []
    for start in range(0, len(sents), step):
        window = sents[start : start + win]
        if not window:
            break
        docs.append(
            Document(
                page_content=" ".join(window),
                metadata={**base_meta, "chunk_strategy": f"sent_win_{win}_s{step}", "win_start": start},
            )
        )
        if start + win >= len(sents):
            break
    return docs


def _jaccard_tokens(a: str, b: str) -> float:
    ta = set(_TOKEN_RE.findall((a or "").lower()))
    tb = set(_TOKEN_RE.findall((b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def dedupe_and_mmr_diversify(
    ranked_items: Sequence[Tuple[int, str, float]],
    top_k: int = 5,
    lambda_mult: float = 0.75,
    dup_threshold: float = 0.85,
) -> List[Tuple[int, str, float]]:
    """
    Fast local MMR diversification over `(doc_idx, text, score)` tuples.
    Drops near-duplicates (>= `dup_threshold` Jaccard overlap) and balances
    relevance against novelty with zero extra model or API calls.
    """
    if not ranked_items or top_k <= 0:
        return []
    candidates = list(ranked_items)
    if len(candidates) <= 1:
        return candidates[:top_k]

    scores = [float(x[2]) for x in candidates]
    lo, hi = min(scores), max(scores)
    span = (hi - lo) if hi > lo else 1.0
    norm_rel = [(s - lo) / span for s in scores]

    selected_idx: List[int] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected_idx) < top_k:
        best_pos = -1
        best_mmr = -1e9
        for pos in remaining:
            cand_text = candidates[pos][1]
            max_sim = 0.0
            for s_pos in selected_idx:
                sim = _jaccard_tokens(cand_text, candidates[s_pos][1])
                if sim > max_sim:
                    max_sim = sim
            if selected_idx and max_sim >= dup_threshold:
                continue
            mmr = lambda_mult * norm_rel[pos] - (1.0 - lambda_mult) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_pos = pos
        if best_pos == -1:
            break
        selected_idx.append(best_pos)
        remaining.remove(best_pos)

    return [candidates[i] for i in selected_idx]


def expand_parent_context(
    selected_doc: Document,
    all_docs: Sequence[Document],
    neighbor_window: int = 1,
) -> str:
    """Expand a child chunk with neighboring chunks from the same paper & page/section."""
    meta = selected_doc.metadata or {}
    pid = str(meta.get("paper_id") or "")
    cid = str(meta.get("chunk_id") or "")
    if not pid or not cid or ":c" not in cid:
        return selected_doc.page_content

    same_paper = [d for d in all_docs if str((d.metadata or {}).get("paper_id") or "") == pid]
    if not same_paper:
        return selected_doc.page_content

    try:
        idx = next(i for i, d in enumerate(same_paper) if (d.metadata or {}).get("chunk_id") == cid)
    except StopIteration:
        return selected_doc.page_content

    lo = max(0, idx - neighbor_window)
    hi = min(len(same_paper), idx + neighbor_window + 1)
    return "\n\n".join(d.page_content.strip() for d in same_paper[lo:hi] if d.page_content.strip())


# ── Lightweight query-side helpers (0 API calls) ──────────────────────────────
_PRONOUN_RE = re.compile(r"\b(it|its|this|that|they|them|their|these|those)\b", re.IGNORECASE)


def rewrite_query_with_history(
    query: str,
    history: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Cheap rule-based standalone query rewrite when follow-up uses pronouns."""
    q = (query or "").strip()
    if not q or not history or not _PRONOUN_RE.search(q):
        return q
    last_user = next(
        (
            str(m.get("content") or "").strip()
            for m in reversed(history)
            if str(m.get("role") or "") == "user" and str(m.get("content") or "").strip()
        ),
        "",
    )
    if not last_user or last_user.lower() == q.lower():
        return q
    return f"{last_user[:120]} — {q}"


def multi_query_variants(query: str, max_variants: int = 3) -> List[str]:
    """Deterministic zero-API-call query paraphrases for RRF multi-query fusion."""
    q = (query or "").strip()
    if not q:
        return []
    variants = [q]
    stripped = re.sub(r"^(?:what|how|why|which|describe|explain)\s+(?:is|are|does|do|did)?\s*", "", q, flags=re.IGNORECASE).strip(" ?.")
    if stripped and stripped.lower() != q.lower() and len(stripped) >= 6:
        variants.append(stripped)
    kw_only = " ".join(w for w in _TOKEN_RE.findall(q) if len(w) >= 4)[:120]
    if kw_only and kw_only.lower() not in {v.lower() for v in variants}:
        variants.append(kw_only)
    return variants[:max_variants]
