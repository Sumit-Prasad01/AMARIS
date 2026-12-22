"""
model_manager.py — Centralized GPU resource management for 4 GB VRAM (RTX 3050).

Features:
- Named model registry with residency policy (`resident` | `stage`) and approx VRAM budget.
- Global thread-safe priority GPU semaphore (`QA < INGEST < ANALYSIS`) so interactive
  QA takes priority over background analysis jobs.
- fp16 inference defaults on CUDA with automatic CPU fallback when `FORCE_CPU=true`
  or CUDA is unavailable.
- `run_with_oom_retry()` halves batch size on CUDA OOM down to 1, then falls back to CPU.
- `sort_by_length_batches()` minimizes padding waste and restores original item order.
- VRAM telemetry helper (`get_gpu_memory_info()`).
"""

from __future__ import annotations

import gc
import heapq
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, TypeVar

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)
T = TypeVar("T")
R = TypeVar("R")


class Priority(IntEnum):
    """Lower numeric value = higher priority on the GPU semaphore."""

    QA = 0
    INGEST = 1
    ANALYSIS = 2


class PriorityGPUSemaphore:
    """Thread-safe priority semaphore (default concurrency 1) for single-GPU scheduling."""

    def __init__(self, max_concurrent: int = 1):
        self._max = max(1, int(max_concurrent))
        self._active = 0
        self._seq = 0
        self._waiters: List[Tuple[int, int, threading.Event]] = []
        self._lock = threading.Lock()

    def acquire(self, priority: Priority = Priority.ANALYSIS, timeout: Optional[float] = None) -> bool:
        with self._lock:
            if self._active < self._max and not self._waiters:
                self._active += 1
                return True
            ev = threading.Event()
            self._seq += 1
            heapq.heappush(self._waiters, (int(priority), self._seq, ev))

        if not ev.wait(timeout=timeout):
            with self._lock:
                # If event wasn't handed the slot while timing out, remove waiter
                if not ev.is_set():
                    self._waiters = [w for w in self._waiters if w[2] is not ev]
                    heapq.heapify(self._waiters)
                    return False
        return True

    def release(self) -> None:
        with self._lock:
            if self._waiters:
                _, _, next_ev = heapq.heappop(self._waiters)
                # Transfer the active slot directly to the highest-priority waiter
                next_ev.set()
            else:
                self._active = max(0, self._active - 1)

    @contextmanager
    def slot(self, priority: Priority = Priority.ANALYSIS) -> Iterator[None]:
        self.acquire(priority=priority)
        try:
            yield
        finally:
            self.release()


def _torch_module():
    try:
        import torch

        return torch
    except Exception:
        return None


def cuda_available() -> bool:
    if settings.FORCE_CPU:
        return False
    torch = _torch_module()
    return bool(torch is not None and torch.cuda.is_available())


def resolve_device(prefer_gpu: bool = True) -> str:
    if not prefer_gpu or settings.FORCE_CPU:
        return "cpu"
    return "cuda" if cuda_available() else "cpu"


def get_gpu_memory_info() -> Dict[str, Any]:
    """Return informational VRAM telemetry safe to call on CPU-only machines."""
    torch = _torch_module()
    force_cpu = bool(settings.FORCE_CPU)
    budget_gb = float(settings.GPU_BUDGET_GB)
    if torch is None or not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "force_cpu": force_cpu,
            "device": "cpu",
            "budget_gb": budget_gb,
            "allocated_mb": 0.0,
            "max_allocated_mb": 0.0,
            "free_mb": 0.0,
            "total_mb": 0.0,
        }
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        return {
            "cuda_available": True,
            "force_cpu": force_cpu,
            "device": torch.cuda.get_device_name(0),
            "budget_gb": budget_gb,
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
            "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "free_mb": round(free_b / (1024**2), 2),
            "total_mb": round(total_b / (1024**2), 2),
        }
    except Exception as exc:
        logger.warning(f"[GPU] mem_get_info failed: {exc}")
        return {
            "cuda_available": True,
            "force_cpu": force_cpu,
            "device": "cuda",
            "budget_gb": budget_gb,
            "allocated_mb": 0.0,
            "max_allocated_mb": 0.0,
            "free_mb": 0.0,
            "total_mb": 0.0,
        }


def clear_cuda_cache() -> None:
    gc.collect()
    torch = _torch_module()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception as exc:
            logger.debug(f"[GPU] empty_cache skipped: {exc}")


# ── Sort-by-length batching & OOM retry ───────────────────────────────────────
def sort_by_length_batches(
    items: Sequence[T],
    batch_size: int,
    key: Optional[Callable[[T], int]] = None,
) -> Tuple[List[int], List[List[T]]]:
    """
    Sort items by length into batches to cut padding waste.
    Returns `(sorted_original_indices, batches)` so callers can scatter outputs
    back into the original order.
    """
    if not items:
        return [], []
    bs = max(1, int(batch_size))
    len_fn = key or (lambda x: len(x))
    order = sorted(range(len(items)), key=lambda i: len_fn(items[i]))
    batches = [
        [items[i] for i in order[start : start + bs]]
        for start in range(0, len(order), bs)
    ]
    return order, batches


def restore_order(sorted_indices: Sequence[int], outputs: Sequence[R]) -> List[R]:
    restored: List[Any] = [None] * len(sorted_indices)
    for orig_idx, val in zip(sorted_indices, outputs):
        restored[orig_idx] = val
    return restored


def _is_oom_error(exc: BaseException) -> bool:
    torch = _torch_module()
    if torch is not None:
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda oom" in msg


def run_with_oom_retry(
    fn: Callable[[List[T], str], List[R]],
    items: Sequence[T],
    batch_size: int,
    device: Optional[str] = None,
    min_batch_size: int = 1,
    on_cpu_fallback: Optional[Callable[[], None]] = None,
) -> List[R]:
    """
    Execute `fn(batch, active_device)` over `items` in batches.
    On CUDA OOM, clears cache, halves `batch_size` down to `min_batch_size`,
    and finally retries on `"cpu"` while logging every fallback.
    """
    if not items:
        return []
    active_device = device or resolve_device()
    current_bs = max(1, int(batch_size))
    item_list = list(items)

    while True:
        try:
            outputs: List[R] = []
            for start in range(0, len(item_list), current_bs):
                outputs.extend(fn(item_list[start : start + current_bs], active_device))
            return outputs
        except Exception as exc:
            if not _is_oom_error(exc):
                raise
            clear_cuda_cache()
            if active_device == "cuda" and current_bs > min_batch_size:
                next_bs = max(min_batch_size, current_bs // 2)
                logger.warning(
                    f"[GPU OOM] halving batch size {current_bs} -> {next_bs} and retrying on CUDA"
                )
                current_bs = next_bs
                continue
            if active_device != "cpu":
                logger.warning(
                    "[GPU OOM] falling back to CPU after reaching minimum batch size"
                )
                if callable(on_cpu_fallback):
                    on_cpu_fallback()
                active_device = "cpu"
                current_bs = max(1, min(current_bs, 8))
                continue
            raise


# ── Model registry & manager ──────────────────────────────────────────────────
@dataclass
class ModelSpec:
    name: str
    loader: Callable[[str], Any]
    approx_gb: float = 0.5
    policy: str = "stage"  # "resident" | "stage"
    unloader: Optional[Callable[[Any], None]] = None
    dtype: str = "float16"
    instance: Any = None
    device: str = "cpu"
    in_use: int = 0
    last_used: float = field(default_factory=time.monotonic)


class ModelManager:
    """Thread-safe model registry enforcing a 4 GB VRAM budget and residency policies."""

    def __init__(self, budget_gb: Optional[float] = None, max_concurrent_gpu: int = 1):
        self._budget_gb = float(budget_gb if budget_gb is not None else settings.GPU_BUDGET_GB)
        self._specs: Dict[str, ModelSpec] = {}
        self._lock = threading.RLock()
        self.semaphore = PriorityGPUSemaphore(max_concurrent=max_concurrent_gpu)

    @property
    def budget_gb(self) -> float:
        return self._budget_gb

    def _resident_names(self) -> set[str]:
        return {
            s.strip()
            for s in (settings.RESIDENT_MODELS or "").split(",")
            if s.strip()
        }

    def register(
        self,
        name: str,
        loader: Callable[[str], Any],
        approx_gb: float = 0.5,
        policy: Optional[str] = None,
        unloader: Optional[Callable[[Any], None]] = None,
        dtype: str = "float16",
    ) -> None:
        effective_policy = policy or ("resident" if name in self._resident_names() else "stage")
        with self._lock:
            existing = self._specs.get(name)
            if existing is not None and existing.instance is not None:
                # Preserve loaded instance if already registered with same name
                existing.approx_gb = approx_gb
                existing.policy = effective_policy
                existing.dtype = dtype
                existing.unloader = unloader
                return
            self._specs[name] = ModelSpec(
                name=name,
                loader=loader,
                approx_gb=float(approx_gb),
                policy=effective_policy,
                unloader=unloader,
                dtype=dtype,
            )

    def is_loaded(self, name: str) -> bool:
        with self._lock:
            spec = self._specs.get(name)
            return bool(spec is not None and spec.instance is not None)

    def _gpu_usage_estimate_gb(self) -> float:
        return sum(
            s.approx_gb for s in self._specs.values() if s.instance is not None and s.device == "cuda"
        )

    def _evict_idle_stage_models(self, needed_gb: float, exclude: str) -> None:
        candidates = sorted(
            [
                s
                for s in self._specs.values()
                if s.name != exclude
                and s.policy == "stage"
                and s.instance is not None
                and s.in_use == 0
                and s.device == "cuda"
            ],
            key=lambda s: s.last_used,
        )
        for cand in candidates:
            if self._gpu_usage_estimate_gb() + needed_gb <= self._budget_gb:
                break
            logger.info(
                f"[MODEL MGR] evicting idle stage model '{cand.name}' (~{cand.approx_gb:.2f} GB) "
                f"to satisfy {self._budget_gb:.2f} GB budget"
            )
            self._unload_spec(cand)

    def _unload_spec(self, spec: ModelSpec) -> None:
        obj = spec.instance
        if obj is None:
            return
        try:
            if spec.unloader is not None:
                spec.unloader(obj)
            elif hasattr(obj, "to"):
                obj.to("cpu")
        except Exception as exc:
            logger.debug(f"[MODEL MGR] unloader warning for '{spec.name}': {exc}")
        spec.instance = None
        spec.device = "cpu"
        clear_cuda_cache()

    def get(self, name: str, prefer_gpu: bool = True) -> Any:
        """Load (if needed) and return a registered model respecting the VRAM budget."""
        with self._lock:
            spec = self._specs.get(name)
            if spec is None:
                raise KeyError(f"Model '{name}' is not registered with ModelManager.")
            if spec.instance is not None:
                spec.last_used = time.monotonic()
                return spec.instance

            target_device = resolve_device(prefer_gpu=prefer_gpu)
            if target_device == "cuda":
                self._evict_idle_stage_models(spec.approx_gb, exclude=name)
                if self._gpu_usage_estimate_gb() + spec.approx_gb > self._budget_gb:
                    logger.warning(
                        f"[MODEL MGR] '{name}' (~{spec.approx_gb:.2f} GB) would exceed "
                        f"budget {self._budget_gb:.2f} GB — falling back to CPU"
                    )
                    target_device = "cpu"

            logger.info(
                f"[MODEL MGR] loading '{name}' policy={spec.policy} "
                f"device={target_device} dtype={spec.dtype} (~{spec.approx_gb:.2f} GB)"
            )
            spec.instance = spec.loader(target_device)
            spec.device = target_device
            spec.last_used = time.monotonic()
            return spec.instance

    def release(self, name: str, force: bool = False) -> None:
        """Unload a `stage` model (or any model if `force=True`) and clear CUDA cache."""
        with self._lock:
            spec = self._specs.get(name)
            if spec is None or spec.instance is None:
                return
            if spec.policy == "resident" and not force:
                return
            if spec.in_use > 0 and not force:
                return
            self._unload_spec(spec)
            logger.info(f"[MODEL MGR] released '{name}' and cleared cache")

    @contextmanager
    def acquire(
        self,
        name: str,
        priority: Priority = Priority.ANALYSIS,
        prefer_gpu: bool = True,
        release_on_exit: Optional[bool] = None,
    ) -> Iterator[Any]:
        """Acquire GPU slot (priority-ordered) and model, releasing stage models on exit."""
        with self.semaphore.slot(priority=priority):
            with self._lock:
                spec = self._specs.get(name)
                if spec is None:
                    raise KeyError(f"Model '{name}' is not registered with ModelManager.")
                model = self.get(name, prefer_gpu=prefer_gpu)
                spec.in_use += 1
            try:
                yield model
            finally:
                with self._lock:
                    spec.in_use = max(0, spec.in_use - 1)
                    spec.last_used = time.monotonic()
                    should_release = (
                        spec.policy == "stage"
                        if release_on_exit is None
                        else bool(release_on_exit)
                    )
                    if should_release and spec.in_use == 0:
                        self._unload_spec(spec)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            models = {
                name: {
                    "loaded": s.instance is not None,
                    "device": s.device,
                    "policy": s.policy,
                    "approx_gb": s.approx_gb,
                    "in_use": s.in_use,
                }
                for name, s in self._specs.items()
            }
            return {
                "budget_gb": self._budget_gb,
                "estimated_gpu_gb": round(self._gpu_usage_estimate_gb(), 3),
                "models": models,
                "gpu": get_gpu_memory_info(),
            }


def check_fp16_sanity(fp32_vecs: Sequence[Sequence[float]], fp16_vecs: Sequence[Sequence[float]]) -> float:
    """Return minimum pairwise cosine similarity between fp32 and fp16 outputs."""
    import math

    if not fp32_vecs or len(fp32_vecs) != len(fp16_vecs):
        return 0.0
    sims: List[float] = []
    for a, b in zip(fp32_vecs, fp16_vecs):
        dot = sum(float(x) * float(y) for x, y in zip(a, b))
        na = math.sqrt(sum(float(x) * float(x) for x in a)) or 1e-12
        nb = math.sqrt(sum(float(y) * float(y) for y in b)) or 1e-12
        sims.append(dot / (na * nb))
    return min(sims)


# Process-wide singleton used by embeddings, reranker, verifier, and summarizer
model_manager = ModelManager()
