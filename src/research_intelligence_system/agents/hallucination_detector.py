"""
hallucination_detector.py — NLI-based faithfulness scoring
Uses BGE cross-encoder to score text against source chunks.

Supports:
  - Summary faithfulness (sentence-level)
  - Triple faithfulness (triple-level)
  - Gap evidence faithfulness (gap-level)

Score: 0.0 = fully grounded
       1.0 = fully hallucinated
"""

from __future__ import annotations

import asyncio
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from src.research_intelligence_system.constants import BATCH_SIZE, MODEL_NAME
from src.research_intelligence_system.ml.model_manager import (
    Priority,
    model_manager,
    restore_order,
    run_with_oom_retry,
    sort_by_length_batches,
)
from src.research_intelligence_system.ml.verifier import (
    _sigmoid,
    run_deterministic_checks,
    verbalize_triple,
)
from src.research_intelligence_system.utils.hf_loader import load_with_local_fallback
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hallucination")

# ── Thresholds ────────────────────────────────────────────────────────────────
_SUPPORT_THRESHOLD = 0.0  # cross-encoder score above this = supported
_TRIPLE_THRESHOLD = -2.0  # lower threshold — triples are short, harder to match
_MIN_SENTENCE_LEN = 20
_MAX_SENTENCES = 15
_MAX_CHUNKS = 10

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# ── Singleton cross-encoder ───────────────────────────────────────────────────
_model = None
_model_lock = threading.Lock()


def _load_cross_encoder_fp16(device: str):
    import torch
    from sentence_transformers import CrossEncoder

    kwargs: Dict[str, Any] = {"device": device}
    if device == "cuda":
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    try:
        return load_with_local_fallback(CrossEncoder, MODEL_NAME, **kwargs)
    except TypeError:
        return load_with_local_fallback(CrossEncoder, MODEL_NAME, device=device)


def _get_model():
    """
    Return the shared BGE cross-encoder via ModelManager (lazy — no import-time load).
    """
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    model_manager.register(
                        "reranker",
                        loader=_load_cross_encoder_fp16,
                        approx_gb=0.60,
                        dtype="float16",
                    )
                    _model = model_manager.get("reranker")
                    logger.info("[HALLUCINATION] cross-encoder acquired from ModelManager")
                except Exception as e:
                    logger.warning(f"[HALLUCINATION] cross-encoder load failed: {e}")
                    _model = None
    return _model


# Public alias for critic_agent, reranker, and other callers
get_cross_encoder = _get_model


# ── Helpers ───────────────────────────────────────────────────────────────────
def _split_sentences(text: str) -> List[str]:
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    return [s.strip() for s in sentences if len(s.strip()) >= _MIN_SENTENCE_LEN][:_MAX_SENTENCES]


def _predict_batched(model: Any, pairs: List[Tuple[str, str]]) -> List[float]:
    """Run cross-encoder predictions with sort-by-length batching and OOM retry."""
    if not pairs:
        return []
    order, _ = sort_by_length_batches(pairs, BATCH_SIZE, key=lambda p: len(p[0]) + len(p[1]))
    sorted_pairs = [pairs[i] for i in order]

    def _run(batch: List[Tuple[str, str]], active_device: str) -> List[float]:
        try:
            import torch

            if active_device == "cpu" and hasattr(model, "model"):
                model.model.to("cpu").float()
            with torch.inference_mode():
                return [float(s) for s in model.predict(batch)]
        except ImportError:
            return [float(s) for s in model.predict(batch)]

    with model_manager.semaphore.slot(priority=Priority.ANALYSIS):
        sorted_scores = run_with_oom_retry(_run, sorted_pairs, batch_size=BATCH_SIZE)
    return restore_order(order, sorted_scores)


def _chunk_text_and_meta(chunk: Union[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    if isinstance(chunk, dict):
        return str(chunk.get("text", "")), chunk
    return str(chunk or ""), {}


def _score_texts_against_chunks_detailed(
    texts: List[str],
    chunks: Sequence[Union[str, Dict[str, Any]]],
    model: Any,
    max_chunks: int = _MAX_CHUNKS,
) -> List[Tuple[float, str, Dict[str, Any]]]:
    """Batch-score multiple queries against source chunks, returning (score, snippet, chunk_meta)."""
    normalized = [_chunk_text_and_meta(c) for c in list(chunks)[:max_chunks]]
    capped_chunks = [txt[:512] for txt, _ in normalized]
    if not capped_chunks or not texts:
        return [(0.0, "", {}) for _ in texts]

    all_pairs: List[Tuple[str, str]] = []
    item_indices: List[Optional[Tuple[int, int]]] = []
    for text in texts:
        cleaned = text.strip()
        if not cleaned:
            item_indices.append(None)
            continue
        start = len(all_pairs)
        snippet = cleaned[:512]
        for chunk in capped_chunks:
            all_pairs.append((snippet, chunk))
        item_indices.append((start, len(all_pairs)))

    if not all_pairs:
        return [(0.0, "", {}) for _ in texts]

    all_scores = _predict_batched(model, all_pairs)
    results: List[Tuple[float, str, Dict[str, Any]]] = []
    for span in item_indices:
        if span is None:
            results.append((0.0, "", {}))
            continue
        start, end = span
        sub_scores = all_scores[start:end]
        best_idx = max(range(len(sub_scores)), key=lambda idx: sub_scores[idx])
        best_text, best_meta = normalized[best_idx]
        results.append((sub_scores[best_idx], best_text[:200], best_meta))
    return results


def _score_texts_against_chunks(
    texts: List[str],
    chunks: Sequence[Union[str, Dict[str, Any]]],
    model: Any,
    max_chunks: int = _MAX_CHUNKS,
) -> List[Tuple[float, str]]:
    """Batch-score multiple queries against source chunks, returning (best_score, best_chunk) per text."""
    return [
        (score, snippet)
        for score, snippet, _ in _score_texts_against_chunks_detailed(
            texts, chunks, model, max_chunks=max_chunks
        )
    ]


def _empty_result() -> Dict[str, Any]:
    return {
        "hallucination_score": 0.0,
        "faithfulness_score": 1.0,
        "total_sentences": 0,
        "supported_count": 0,
        "hallucinated_count": 0,
        "hallucinated_sentences": [],
        "sentence_details": [],
    }


def _passthru_triples(triples: List[Dict]) -> Dict[str, Any]:
    passthru = [
        {
            **t,
            "faithfulness_score": t.get("faithfulness_score"),
            "is_supported": True,
            "rejected_reason": None,
        }
        for t in triples
    ]
    return {
        "filtered_triples": passthru,
        "rejected_triples": [],
        "all_triples": passthru,
        "removed_count": 0,
        "kept_count": len(passthru),
        "faithfulness_rate": 1.0,
    }


# ── Summary faithfulness ──────────────────────────────────────────────────────
def _compute_hallucination_sync(
    summary: str,
    chunks: Sequence[Union[str, Dict[str, Any]]],
    max_chunks: int = _MAX_CHUNKS,
    model: Any = None,
) -> Dict[str, Any]:
    """Sentence-level faithfulness scoring for summaries with optional chunk provenance."""
    active_model = model if model is not None else _get_model()
    if active_model is None:
        return _empty_result()

    sentences = _split_sentences(summary)
    if not sentences:
        return _empty_result()

    scored = _score_texts_against_chunks_detailed(
        sentences, chunks, active_model, max_chunks=max_chunks
    )
    sentence_results = []
    hallucinated = []
    supported = []

    for sentence, (score, best_chunk, meta) in zip(sentences, scored):
        checks_failed = run_deterministic_checks(sentence, best_chunk)
        entailment = round(_sigmoid(float(score)), 4)
        contradiction = round(max(0.0, 1.0 - entailment) if checks_failed else 0.0, 4)
        is_supported = (score > _SUPPORT_THRESHOLD) and not checks_failed
        detail: Dict[str, Any] = {
            "sentence": sentence,
            "support_score": round(float(score), 4),
            "entailment": entailment,
            "contradiction": contradiction,
            "checks_failed": checks_failed,
            "is_supported": is_supported,
            "best_evidence": best_chunk,
        }
        if meta.get("page") is not None:
            detail["best_page"] = int(meta["page"])
        if meta.get("chunk_id"):
            detail["best_chunk_id"] = str(meta["chunk_id"])
        sentence_results.append(detail)
        if is_supported:
            supported.append(sentence)
        else:
            hallucinated.append(sentence)

    total = len(sentences)
    hallucination_rate = len(hallucinated) / total if total > 0 else 0.0
    faithfulness_score = 1.0 - hallucination_rate

    logger.info(
        f"[HALLUCINATION] sentences={total} "
        f"supported={len(supported)} "
        f"hallucinated={len(hallucinated)} "
        f"rate={hallucination_rate:.2f}"
    )

    return {
        "hallucination_score": round(hallucination_rate, 4),
        "faithfulness_score": round(faithfulness_score, 4),
        "total_sentences": total,
        "supported_count": len(supported),
        "hallucinated_count": len(hallucinated),
        "hallucinated_sentences": hallucinated[:5],
        "sentence_details": sentence_results,
    }


# ── Triple faithfulness ───────────────────────────────────────────────────────
def _filter_triples_sync(
    triples: List[Dict],
    chunks: List[str],
) -> Dict[str, Any]:
    """Filter knowledge graph triples by faithfulness score."""
    model = _get_model()
    if model is None or not triples or not chunks:
        return _passthru_triples(triples)

    claims = [
        verbalize_triple(t.get("subject", ""), t.get("relation", ""), t.get("object", ""))
        for t in triples
    ]
    scored = _score_texts_against_chunks(claims, chunks, model)

    kept = []
    removed = []
    all_triples = []

    for triple, claim, (score, best_ev) in zip(triples, claims, scored):
        rounded = round(float(score), 4)
        checks_failed = run_deterministic_checks(claim, best_ev) if best_ev else []
        if score > _TRIPLE_THRESHOLD and not checks_failed:
            item = {
                **triple,
                "faithfulness_score": rounded,
                "entailment": round(_sigmoid(float(score)), 4),
                "checks_failed": [],
                "is_supported": True,
                "rejected_reason": None,
            }
            kept.append(item)
        else:
            reason = (
                f"deterministic check failed: {', '.join(checks_failed)}"
                if checks_failed
                else f"faithfulness_score {rounded} <= threshold {_TRIPLE_THRESHOLD}"
            )
            item = {
                **triple,
                "faithfulness_score": rounded,
                "entailment": round(_sigmoid(float(score)), 4),
                "checks_failed": checks_failed,
                "is_supported": False,
                "rejected_reason": reason,
            }
            removed.append(item)
            logger.debug(f"[TRIPLE FILTER] removed '{claim}' score={score:.3f}")
        all_triples.append(item)

    total = len(triples)
    faithfulness_rate = len(kept) / total if total > 0 else 1.0

    logger.info(
        f"[TRIPLE FILTER] kept={len(kept)} "
        f"removed={len(removed)} "
        f"faithfulness={faithfulness_rate:.2f}"
    )

    return {
        "filtered_triples": kept,
        "rejected_triples": removed,
        "all_triples": all_triples,
        "removed_count": len(removed),
        "kept_count": len(kept),
        "faithfulness_rate": round(faithfulness_rate, 4),
    }


# ── Gap evidence faithfulness ─────────────────────────────────────────────────
def _score_gaps_sync(
    gaps: List[Dict],
    chunks: List[str],
) -> Dict[str, Any]:
    """Score gap supporting_evidence against source chunks."""
    model = _get_model()
    if model is None or not gaps or not chunks:
        return {"scored_gaps": gaps, "low_confidence_count": 0}

    evidences: List[str] = []
    evidence_gap_indices: List[int] = []
    for idx, gap in enumerate(gaps):
        evidence = gap.get("supporting_evidence", "")
        if not evidence or len(evidence) < 20:
            gap["evidence_score"] = 0.5
            gap["evidence_grounded"] = True
        else:
            evidences.append(evidence)
            evidence_gap_indices.append(idx)

    low_confidence = 0
    if evidences:
        scored = _score_texts_against_chunks(evidences, chunks, model)
        for gap_idx, (score, _) in zip(evidence_gap_indices, scored):
            is_grounded = score > _SUPPORT_THRESHOLD
            if not is_grounded:
                low_confidence += 1
            gaps[gap_idx]["evidence_score"] = round(float(score), 4)
            gaps[gap_idx]["evidence_grounded"] = is_grounded

    logger.info(f"[GAP FILTER] scored={len(gaps)} low_confidence={low_confidence}")

    return {
        "scored_gaps": gaps,
        "low_confidence_count": low_confidence,
    }


# ── Public async API ──────────────────────────────────────────────────────────
async def compute_hallucination_score(
    summary: str,
    chunks: Sequence[Union[str, Dict[str, Any]]],
) -> Dict[str, Any]:
    """Async — sentence-level hallucination score for a summary."""
    if not summary or not chunks:
        return _empty_result()
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_POOL, _compute_hallucination_sync, summary, chunks)


async def filter_triples_by_faithfulness(
    triples: List[Dict],
    chunks: List[str],
) -> Dict[str, Any]:
    """Async — filter knowledge graph triples by source faithfulness."""
    if not triples or not chunks:
        return _passthru_triples(triples)
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_POOL, _filter_triples_sync, triples, chunks)


async def score_gap_evidence(
    gaps: List[Dict],
    chunks: List[str],
) -> Dict[str, Any]:
    """Async — score gap supporting_evidence against source chunks."""
    if not gaps or not chunks:
        return {"scored_gaps": gaps, "low_confidence_count": 0}
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_POOL, _score_gaps_sync, gaps, chunks)
