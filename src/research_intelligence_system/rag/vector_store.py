from __future__ import annotations

import asyncio
import hashlib
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import torch
from langchain.embeddings.base import Embeddings
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import (
    COLLECTION_NAME,
    EMBED_BATCH_SIZE,
    HF_MODEL_NAME,
    VECTOR_DIM,
)
from src.research_intelligence_system.ml.model_manager import (
    Priority,
    model_manager,
    restore_order,
    run_with_oom_retry,
    sort_by_length_batches,
)
from src.research_intelligence_system.utils.custom_exception import CustomException
from src.research_intelligence_system.utils.hf_loader import load_with_local_fallback
from src.research_intelligence_system.utils.logger import get_logger


logger = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="qdrant")
_CACHE_TTL = 60
_MAX_CACHE_SIZE = 256
_MAX_RETRIES = 3
_RETRY_DELAY = 1.0

_search_cache: Dict[str, Tuple[list, float]] = {}
_cache_lock = threading.Lock()


# ── Search cache ──────────────────────────────────────────────────────────────
def _cache_key(
    query: str,
    k: int,
    chat_id: Optional[str],
    paper_ids: Optional[List[str]] = None,
) -> str:
    pids = ",".join(sorted(paper_ids)) if paper_ids else ""
    digest = hashlib.md5(f"{query}:{k}:{pids}".encode()).hexdigest()
    return f"{chat_id or 'global'}:{digest}"


def _get_cached(key: str) -> Optional[list]:
    with _cache_lock:
        entry = _search_cache.get(key)
        if entry and time.time() - entry[1] < _CACHE_TTL:
            return entry[0]
        _search_cache.pop(key, None)
        return None


def _set_cache(key: str, value: list) -> None:
    now = time.time()
    with _cache_lock:
        if len(_search_cache) >= _MAX_CACHE_SIZE:
            expired = [k for k, (_, ts) in _search_cache.items() if now - ts >= _CACHE_TTL]
            for k in expired:
                del _search_cache[k]
            if len(_search_cache) >= _MAX_CACHE_SIZE:
                oldest = min(_search_cache, key=lambda k: _search_cache[k][1])
                del _search_cache[oldest]
        _search_cache[key] = (value, now)


def invalidate_search_cache(chat_id: Optional[str] = None) -> None:
    with _cache_lock:
        if chat_id:
            prefix = f"{chat_id}:"
            for k in [k for k in _search_cache if k.startswith(prefix)]:
                del _search_cache[k]
        else:
            _search_cache.clear()


def active_embedding_model() -> str:
    return (getattr(settings, "EMBEDDING_MODEL_NAME", "") or HF_MODEL_NAME).strip()


def active_embedding_dim() -> int:
    return int(getattr(settings, "EMBEDDING_DIM", VECTOR_DIM) or VECTOR_DIM)


def collection_name_for_model(base_name: str = COLLECTION_NAME, model_name: Optional[str] = None) -> str:
    """Build a Qdrant collection name scoped to an embedding model so swaps never corrupt data."""
    if not model_name:
        return base_name
    import re

    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")[:48]
    return f"{base_name}__{slug}" if slug else base_name


def active_collection_name() -> str:
    if getattr(settings, "QDRANT_COLLECTION_PER_MODEL", False):
        return collection_name_for_model(COLLECTION_NAME, active_embedding_model())
    return COLLECTION_NAME


def resolve_query_prefix(model_name: str, configured_prefix: str = "") -> str:
    if configured_prefix:
        return configured_prefix
    lowered = (model_name or "").lower()
    if "bge-" in lowered and "bge-m3" not in lowered:
        return "Represent this sentence for searching relevant passages: "
    if "e5-" in lowered:
        return "query: "
    return ""


def maybe_truncate_and_normalize(vecs: List[List[float]], target_dim: int) -> List[List[float]]:
    """Slice & L2-normalize vectors for Matryoshka models (no-op when width <= target_dim)."""
    import math

    if not vecs or not vecs[0] or len(vecs[0]) <= target_dim:
        return vecs
    out: List[List[float]] = []
    for row in vecs:
        sliced = row[:target_dim]
        norm = math.sqrt(sum(float(x) * float(x) for x in sliced)) or 1e-12
        out.append([float(x) / norm for x in sliced])
    return out


# ── GPU Embeddings ────────────────────────────────────────────────────────────
def _load_embedder(device: str) -> SentenceTransformer:
    model_name = active_embedding_model()
    kwargs = {"device": device}
    if model_name.startswith("nomic-ai/"):
        kwargs["trust_remote_code"] = True
    model = load_with_local_fallback(SentenceTransformer, model_name, **kwargs)
    if device == "cuda":
        try:
            model.half()
        except Exception as exc:
            logger.debug(f"[GPU] embedder fp16 skipped: {exc}")
    return model


class FastGPUEmbeddings(Embeddings):
    """Direct sentence-transformers routed through ModelManager with fp16, prefix & MRL support."""

    def __init__(self):
        self.model_name = active_embedding_model()
        self.target_dim = active_embedding_dim()
        self.query_prefix = resolve_query_prefix(
            self.model_name, getattr(settings, "EMBEDDING_QUERY_PREFIX", "")
        )
        approx_gb = 0.28 if "base" in self.model_name or "nomic" in self.model_name else 0.12
        model_manager.register(
            "embedder",
            loader=_load_embedder,
            approx_gb=approx_gb,
            dtype="float16",
        )
        self.model = model_manager.get("embedder")
        self.device = model_manager.status()["models"]["embedder"]["device"]
        logger.info(
            f"Embedding model ready ({self.model_name}, dim={self.target_dim}) "
            f"on {self.device.upper()}."
        )

    def _encode_batch(self, batch: List[str], active_device: str) -> List[List[float]]:
        if active_device == "cpu" and self.device != "cpu":
            try:
                self.model = self.model.to("cpu").float()
                self.device = "cpu"
            except Exception:
                pass
        with torch.inference_mode():
            vecs = self.model.encode(
                batch,
                batch_size=len(batch),
                normalize_embeddings=True,
                show_progress_bar=False,
                device=active_device,
            )
        return maybe_truncate_and_normalize(vecs.tolist(), self.target_dim)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        order, _ = sort_by_length_batches(texts, EMBED_BATCH_SIZE)
        sorted_texts = [texts[i] for i in order]
        with model_manager.semaphore.slot(priority=Priority.INGEST):
            sorted_vecs = run_with_oom_retry(
                self._encode_batch,
                sorted_texts,
                batch_size=EMBED_BATCH_SIZE,
                device=self.device,
            )
        return restore_order(order, sorted_vecs)

    def embed_query(self, text: str) -> List[float]:
        prefixed = f"{self.query_prefix}{text}" if self.query_prefix else text
        with model_manager.semaphore.slot(priority=Priority.QA):
            with torch.inference_mode():
                raw = self.model.encode(
                    prefixed,
                    normalize_embeddings=True,
                    device=self.device,
                ).tolist()
        return maybe_truncate_and_normalize([raw], self.target_dim)[0]


# ── Qdrant filter ─────────────────────────────────────────────────────────────
def _chat_filter(
    chat_id: Optional[str] = None,
    paper_ids: Optional[List[str]] = None,
) -> Optional[Filter]:
    conditions = []
    if chat_id:
        conditions.append(FieldCondition(key="metadata.chat_id", match=MatchValue(value=chat_id)))
    if paper_ids:
        conditions.append(
            FieldCondition(key="metadata.paper_id", match=MatchAny(any=[str(p) for p in paper_ids]))
        )
    return Filter(must=conditions) if conditions else None


def _paper_filter(paper_id: str) -> Filter:
    return Filter(
        must=[FieldCondition(key="metadata.paper_id", match=MatchValue(value=str(paper_id)))]
    )


# ── Singleton manager ─────────────────────────────────────────────────────────
class VectorStoreManager:
    _instance: Optional["VectorStoreManager"] = None
    _init_lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._setup()
        return cls._instance

    def _setup(self):
        logger.info(f"[VS] init PID={os.getpid()} thread={threading.current_thread().name}")
        self._embeddings: Optional[FastGPUEmbeddings] = None
        self._client: Optional[QdrantClient] = None
        self._db: Optional[QdrantVectorStore] = None
        self._lock = threading.Lock()

    @property
    def embeddings(self) -> FastGPUEmbeddings:
        if not self._embeddings:
            with self._lock:
                if not self._embeddings:
                    self._embeddings = FastGPUEmbeddings()
        return self._embeddings

    @property
    def client(self) -> QdrantClient:
        if not self._client:
            with self._lock:
                if not self._client:
                    self._client = self._connect_with_retry()
                    self._ensure_collection()
        return self._client

    @property
    def db(self) -> QdrantVectorStore:
        if not self._db:
            with self._lock:
                if not self._db:
                    self._db = QdrantVectorStore(
                        client=self.client,
                        collection_name=COLLECTION_NAME,
                        embedding=self.embeddings,
                    )
                    logger.info("Qdrant vector store ready.")
        return self._db

    def _connect_with_retry(self) -> QdrantClient:
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                logger.info(f"Connecting to Qdrant [{attempt}/{_MAX_RETRIES}] …")
                client = QdrantClient(url=settings.QDRANT_URL, timeout=10)
                client.get_collections()
                logger.info("Qdrant connected.")
                return client
            except Exception as e:
                if attempt == _MAX_RETRIES:
                    raise CustomException("Qdrant connection failed", e)
                time.sleep(_RETRY_DELAY * attempt)

    def _ensure_collection(self):
        existing = [c.name for c in self._client.get_collections().collections]
        if COLLECTION_NAME not in existing:
            logger.info(f"Creating collection '{COLLECTION_NAME}' …")
            self._client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )
        for field_name in ("metadata.chat_id", "metadata.paper_id"):
            try:
                self._client.create_payload_index(
                    collection_name=COLLECTION_NAME,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception as e:
                logger.debug(f"[VS] payload index {field_name}: {e}")

    def add(self, chunks: List[Document], chat_id: str, paper_id: Optional[str] = None):
        if not chunks:
            raise CustomException("No chunks provided.")

        for c in chunks:
            extra = {"chat_id": chat_id}
            if paper_id is not None:
                extra["paper_id"] = str(paper_id)
            c.metadata = {**(c.metadata or {}), **extra}

        texts = [c.page_content for c in chunks]
        metadatas = [c.metadata for c in chunks]

        # Prepend contextual header ONLY to embedded text so displayed snippets stay clean
        if getattr(settings, "CONTEXTUAL_CHUNK_HEADERS", True):
            from src.research_intelligence_system.rag.chunking import prepend_contextual_header

            embed_texts = [prepend_contextual_header(t, m) for t, m in zip(texts, metadatas)]
        else:
            embed_texts = texts

        # single GPU batch embed
        embeddings = self.embeddings.embed_documents(embed_texts)

        # build points
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=emb,
                payload={
                    "page_content": text,
                    "metadata": {**meta, "embedding_model": active_embedding_model()},
                },
            )
            for text, emb, meta in zip(texts, embeddings, metadatas)
        ]

        # batch upsert — 500 points per call (Qdrant safe limit)
        upsert_batch = 500
        for i in range(0, len(points), upsert_batch):
            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points[i : i + upsert_batch],
            )

        invalidate_search_cache(chat_id)
        logger.info(f"Indexed {len(chunks)} chunks [chat_id={chat_id}]")

    def delete(self, chat_id: str):
        self.client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=_chat_filter(chat_id),
        )
        invalidate_search_cache(chat_id)
        logger.info(f"Deleted vectors [chat_id={chat_id}]")

    def delete_by_paper(self, paper_id: str):
        self.client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=_paper_filter(paper_id),
        )
        invalidate_search_cache()
        logger.info(f"Deleted vectors [paper_id={paper_id}]")

    def search_with_score(
        self,
        query: str,
        k: int = 5,
        chat_id: Optional[str] = None,
        paper_ids: Optional[List[str]] = None,
    ) -> List[Tuple[Document, float]]:
        key = _cache_key(query, k, chat_id, paper_ids) + ":score"
        cached = _get_cached(key)
        if cached is not None:
            return cached
        q_filter = _chat_filter(chat_id, paper_ids)
        kw = {"filter": q_filter} if q_filter else {}
        result = self.db.similarity_search_with_score(query, k=k, **kw)
        _set_cache(key, result)
        return result


# ── Singleton ─────────────────────────────────────────────────────────────────
_store = VectorStoreManager()


async def _offload(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(_POOL, fn, *args)


# ── Public async API ──────────────────────────────────────────────────────────
async def async_add_documents(
    chunks: List[Document], chat_id: str, paper_id: Optional[str] = None
) -> None:
    await _offload(_store.add, chunks, chat_id, paper_id)


async def async_delete_by_chat(chat_id: str) -> None:
    await _offload(_store.delete, chat_id)


async def async_delete_by_paper(paper_id: str) -> None:
    await _offload(_store.delete_by_paper, paper_id)


async def async_search_with_score(
    query: str,
    k: int = 5,
    chat_id: Optional[str] = None,
    paper_ids: Optional[List[str]] = None,
) -> List[Tuple[Document, float]]:
    return await _offload(_store.search_with_score, query, k, chat_id, paper_ids)


def _ping_qdrant(timeout_s: float) -> bool:
    client = QdrantClient(url=settings.QDRANT_URL, timeout=timeout_s)
    try:
        client.get_collections()
        return True
    finally:
        client.close()


async def check_qdrant_health(timeout_s: float = 2.0) -> bool:
    """Health check — returns True if Qdrant is reachable."""
    try:
        return await asyncio.wait_for(_offload(_ping_qdrant, timeout_s), timeout=timeout_s)
    except Exception as e:
        logger.warning(f"Qdrant health check failed: {e}")
        return False
