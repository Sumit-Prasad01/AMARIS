from __future__ import annotations

import hashlib
import threading
import time
from typing import Dict, List, Tuple

from sentence_transformers import CrossEncoder

from src.research_intelligence_system.constants import BATCH_SIZE, MODEL_NAME
from src.research_intelligence_system.ml.model_manager import (
    Priority,
    model_manager,
    restore_order,
    run_with_oom_retry,
    sort_by_length_batches,
)
from src.research_intelligence_system.utils.hf_loader import load_with_local_fallback
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_CACHE_TTL = 120  # 2 min rerank cache
_MAX_CACHE_SIZE = 256

# rerank cache: key → ([(orig_idx, text, score)], timestamp)
_cache: Dict[str, Tuple[List[Tuple[int, str, float]], float]] = {}
_cache_lock = threading.Lock()


def _cache_key(query: str, docs: List[str], top_k: int) -> str:
    raw = f"{query}:{','.join(docs[:5])}:{top_k}"
    return hashlib.md5(raw.encode()).hexdigest()


def _load_reranker_model(device: str) -> CrossEncoder:
    import torch

    kwargs = {"device": device}
    if device == "cuda":
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    try:
        return load_with_local_fallback(CrossEncoder, MODEL_NAME, **kwargs)
    except TypeError:
        return load_with_local_fallback(CrossEncoder, MODEL_NAME, device=device)


class _RerankerModel:
    _instance: CrossEncoder | None = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> CrossEncoder:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    model_manager.register(
                        "reranker",
                        loader=_load_reranker_model,
                        approx_gb=0.60,
                        dtype="float16",
                    )
                    cls._instance = model_manager.get("reranker")
        return cls._instance


def rerank_documents_with_scores(
    query: str, docs: List[str], top_k: int = 5
) -> List[Tuple[int, str, float]]:
    """Rerank docs and return top_k `(original_index, doc_text, score)` tuples."""
    if not docs or top_k <= 0:
        return []
    if len(docs) <= top_k:
        return [(idx, d, 1.0) for idx, d in enumerate(docs)]

    now = time.time()
    key = _cache_key(query, docs, top_k)
    with _cache_lock:
        entry = _cache.get(key)
        if entry and now - entry[1] < _CACHE_TTL:
            logger.debug("[RERANK CACHE HIT]")
            return entry[0]

    model = _RerankerModel.get()
    pairs = [(query, d) for d in docs]
    order, _ = sort_by_length_batches(pairs, BATCH_SIZE, key=lambda p: len(p[0]) + len(p[1]))
    sorted_pairs = [pairs[i] for i in order]

    def _predict(batch: List[Tuple[str, str]], active_device: str) -> List[float]:
        import torch

        if active_device == "cpu" and hasattr(model, "model"):
            try:
                model.model.to("cpu").float()
            except Exception:
                pass
        with torch.inference_mode():
            return [float(s) for s in model.predict(batch)]

    with model_manager.semaphore.slot(priority=Priority.QA):
        sorted_scores = run_with_oom_retry(_predict, sorted_pairs, batch_size=BATCH_SIZE)
    scores = restore_order(order, sorted_scores)

    ranked = sorted(
        [(idx, d, s) for idx, (d, s) in enumerate(zip(docs, scores))],
        key=lambda x: x[2],
        reverse=True,
    )
    result = ranked[:top_k]

    with _cache_lock:
        if len(_cache) >= _MAX_CACHE_SIZE:
            expired = [k for k, (_, ts) in _cache.items() if now - ts >= _CACHE_TTL]
            for k in expired:
                del _cache[k]
            if len(_cache) >= _MAX_CACHE_SIZE:
                oldest = min(_cache, key=lambda k: _cache[k][1])
                del _cache[oldest]
        _cache[key] = (result, now)
    return result


def rerank_documents(query: str, docs: List[str], top_k: int = 5) -> List[str]:
    return [doc for _, doc, _ in rerank_documents_with_scores(query, docs, top_k=top_k)]
