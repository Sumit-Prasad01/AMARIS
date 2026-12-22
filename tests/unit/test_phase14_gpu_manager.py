"""Unit and GPU tests for Phase 14: ModelManager, priority GPU semaphore,
fp16 sanity check, sort-by-length batching, OOM retry with CPU fallback,
and health endpoint GPU telemetry."""

from __future__ import annotations

import threading
import time
from typing import List

import pytest
from httpx import ASGITransport, AsyncClient

from src.research_intelligence_system.ml.model_manager import (
    ModelManager,
    Priority,
    PriorityGPUSemaphore,
    check_fp16_sanity,
    restore_order,
    run_with_oom_retry,
    sort_by_length_batches,
)


def test_model_manager_residency_budget_eviction_and_force_cpu(monkeypatch):
    from src.research_intelligence_system.ml import model_manager as mm_mod

    monkeypatch.setattr(mm_mod.settings, "FORCE_CPU", False)
    monkeypatch.setattr(mm_mod, "cuda_available", lambda: True)

    mgr = ModelManager(budget_gb=1.5)
    unloaded: List[str] = []

    mgr.register(
        "embedder",
        loader=lambda dev: {"name": "embedder", "device": dev},
        approx_gb=0.2,
        policy="resident",
        unloader=lambda obj: unloaded.append(obj["name"]),
    )
    mgr.register(
        "stage_a",
        loader=lambda dev: {"name": "stage_a", "device": dev},
        approx_gb=0.9,
        policy="stage",
        unloader=lambda obj: unloaded.append(obj["name"]),
    )
    mgr.register(
        "stage_b",
        loader=lambda dev: {"name": "stage_b", "device": dev},
        approx_gb=0.9,
        policy="stage",
        unloader=lambda obj: unloaded.append(obj["name"]),
    )

    emb = mgr.get("embedder")
    assert emb["device"] == "cuda"
    mgr.release("embedder")
    assert mgr.is_loaded("embedder")  # resident stays loaded

    # Keep stage_a loaded manually, then request stage_b -> stage_a evicted to stay under 1.5 GB
    with mgr.acquire("stage_a", priority=Priority.ANALYSIS, release_on_exit=False) as sa:
        assert sa["device"] == "cuda"
    assert mgr.is_loaded("stage_a")

    with mgr.acquire("stage_b", priority=Priority.ANALYSIS, release_on_exit=True) as sb:
        assert sb["device"] == "cuda"
        assert not mgr.is_loaded("stage_a")
        assert "stage_a" in unloaded
    assert not mgr.is_loaded("stage_b")
    assert "stage_b" in unloaded

    # FORCE_CPU forces CPU even when CUDA is available
    monkeypatch.setattr(mm_mod.settings, "FORCE_CPU", True)
    with mgr.acquire("stage_a", priority=Priority.QA, release_on_exit=True) as sa_cpu:
        assert sa_cpu["device"] == "cpu"


def test_priority_gpu_semaphore_prevents_concurrency_and_prioritizes_qa():
    sem = PriorityGPUSemaphore(max_concurrent=1)
    order: List[str] = []
    overlap = {"count": 0, "max_seen": 0}
    lock = threading.Lock()

    def _worker(name: str, prio: Priority, hold_s: float):
        with sem.slot(priority=prio):
            with lock:
                overlap["count"] += 1
                overlap["max_seen"] = max(overlap["max_seen"], overlap["count"])
                order.append(name)
            time.sleep(hold_s)
            with lock:
                overlap["count"] -= 1

    t_hold = threading.Thread(target=_worker, args=("holder", Priority.ANALYSIS, 0.15))
    t_hold.start()
    time.sleep(0.03)

    t_low = threading.Thread(target=_worker, args=("analysis", Priority.ANALYSIS, 0.02))
    t_mid = threading.Thread(target=_worker, args=("ingest", Priority.INGEST, 0.02))
    t_high = threading.Thread(target=_worker, args=("qa", Priority.QA, 0.02))
    t_low.start()
    time.sleep(0.01)
    t_mid.start()
    time.sleep(0.01)
    t_high.start()

    for t in (t_hold, t_low, t_mid, t_high):
        t.join()

    assert overlap["max_seen"] == 1
    assert order == ["holder", "qa", "ingest", "analysis"]


def test_run_with_oom_retry_halves_batch_and_falls_back_to_cpu():
    attempts: List[tuple] = []
    cpu_cb = {"called": 0}

    def _flaky_fn(batch: List[str], device: str) -> List[int]:
        attempts.append((device, len(batch)))
        if device == "cuda":
            raise RuntimeError("CUDA out of memory")
        return [len(x) for x in batch]

    items = ["a", "bb", "ccc", "dddd"]
    out = run_with_oom_retry(
        _flaky_fn,
        items,
        batch_size=4,
        device="cuda",
        min_batch_size=1,
        on_cpu_fallback=lambda: cpu_cb.__setitem__("called", cpu_cb["called"] + 1),
    )
    assert out == [1, 2, 3, 4]
    assert attempts[0] == ("cuda", 4)
    assert attempts[1] == ("cuda", 2)
    assert attempts[2] == ("cuda", 1)
    assert cpu_cb["called"] == 1
    assert any(dev == "cpu" for dev, _ in attempts)


def test_sort_by_length_batches_and_fp16_sanity():
    texts = ["long text here", "a", "medium one", "bb"]
    order, batches = sort_by_length_batches(texts, batch_size=2)
    assert len(batches) == 2
    assert len(batches[0][0]) <= len(batches[1][-1])
    restored = restore_order(order, [texts[i].upper() for i in order])
    assert restored == [t.upper() for t in texts]

    sim = check_fp16_sanity([[1.0, 0.0, 0.5]], [[0.9999, 0.0, 0.4999]])
    assert sim > 0.999


@pytest.mark.asyncio
async def test_health_ready_includes_gpu_telemetry(monkeypatch):
    from api import health_router
    from api.main import app

    async def _ok():
        return True

    monkeypatch.setattr(health_router, "check_db_health", _ok)
    monkeypatch.setattr(health_router, "check_redis_health", _ok)
    monkeypatch.setattr(health_router, "check_qdrant_health", _ok)
    monkeypatch.setattr(health_router, "check_neo4j_health", _ok)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/health/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert "gpu" in body
    assert "budget_gb" in body["gpu"]
    assert "cuda_available" in body["gpu"]


@pytest.mark.gpu
def test_cuda_stage_model_release_no_leak():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU not available")

    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()

    mgr = ModelManager(budget_gb=3.0)
    mgr.register(
        "tiny",
        loader=lambda dev: torch.nn.Linear(512, 512, dtype=torch.float16).to(dev),
        approx_gb=0.01,
        policy="stage",
    )
    with mgr.acquire("tiny", priority=Priority.ANALYSIS) as layer:
        x = torch.randn(4, 512, dtype=torch.float16, device="cuda")
        _ = layer(x)
        del x
    after = torch.cuda.memory_allocated()
    assert after - before < 2 * 1024 * 1024
