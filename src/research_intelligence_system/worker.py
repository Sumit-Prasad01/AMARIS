"""
worker.py — Durable Redis + PostgreSQL async background worker

Processes PDF ingestion (`ingest_paper`) and multi-agent analysis (`run_analysis`)
outside API request lifetimes so jobs survive API restarts and share one GPU/Redis quota.
Runs locally inside `.venv` on Windows/Linux (`python -m src.research_intelligence_system.worker`)
with conservative concurrency tuned for 4 GB RTX 3050 VRAM.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import socket
from typing import Any, Dict, Optional

from src.research_intelligence_system.constants import (
    JOB_HEARTBEAT_SEC,
    JOB_STALE_SECONDS,
    WORKER_CONCURRENCY,
)
from src.research_intelligence_system.database.database import AsyncSessionLocal, init_db
from src.research_intelligence_system.database.job_repository import (
    claim_job_running,
    finish_job,
    get_job,
    heartbeat_job,
    recover_stale_jobs,
)
from src.research_intelligence_system.pipeline.paper_processing_pipeline import ingest_pdf
from src.research_intelligence_system.services import redis_service
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import chat_id_var, paper_id_var

logger = get_logger(__name__)

JOB_QUEUE_KEY = "amaris:jobs"
JOB_PROCESSING_KEY = "amaris:jobs:processing"


def _worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


def _release_stage_vram() -> None:
    """Release stage-loaded models and clear CUDA cache between jobs."""
    try:
        from src.research_intelligence_system.ml.model_manager import model_manager

        model_manager.release("bart_summarizer")
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


async def enqueue_job(job_id: str, job_type: str) -> None:
    """Push a durable job ID onto the Redis work queue."""
    r = await redis_service.get_redis()
    msg = json.dumps({"job_id": job_id, "job_type": job_type})
    await r.rpush(JOB_QUEUE_KEY, msg)


async def signal_job_cancel(job_id: str) -> None:
    """Set a fast Redis cancellation flag checked between orchestrator stages."""
    r = await redis_service.get_redis()
    await r.setex(f"job:cancel:{job_id}", 3600, "1")


async def _heartbeat_loop(job_id: str) -> None:
    while True:
        await asyncio.sleep(JOB_HEARTBEAT_SEC)
        try:
            async with AsyncSessionLocal() as hb_db:
                await heartbeat_job(hb_db, job_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(f"[WORKER] heartbeat update failed job_id={job_id}: {exc}")


async def ingest_paper(job_id: str, worker_id: Optional[str] = None) -> Dict[str, Any]:
    """Execute a durable PDF ingestion job."""
    wid = worker_id or _worker_id()
    async with AsyncSessionLocal() as db:
        job = await claim_job_running(db, job_id, wid)
        if not job:
            existing = await get_job(db, job_id)
            return {"status": existing.status if existing else "missing", "job_id": job_id}

        payload = job.payload or {}
        chat_id = str(job.chat_id)
        file_path = payload.get("file_path", "")
        source_filename = payload.get("source_filename")

    chat_tok = chat_id_var.set(chat_id)
    hb_task = asyncio.create_task(_heartbeat_loop(job_id))
    try:
        async with AsyncSessionLocal() as db:
            paper_id = await ingest_pdf(
                chat_id,
                file_path,
                db=db,
                source_filename=source_filename,
            )
            if paper_id:
                paper_id_var.set(paper_id)
            await finish_job(db, job_id, "succeeded", paper_id=paper_id)
        logger.info(f"[WORKER] ingest succeeded job_id={job_id} paper_id={paper_id}")
        return {"status": "succeeded", "job_id": job_id, "paper_id": paper_id}
    except Exception as exc:
        logger.error(f"[WORKER] ingest failed job_id={job_id}: {exc}", exc_info=True)
        async with AsyncSessionLocal() as err_db:
            await finish_job(err_db, job_id, "failed", error=str(exc))
        return {"status": "failed", "job_id": job_id, "error": str(exc)}
    finally:
        hb_task.cancel()
        try:
            await hb_task
        except asyncio.CancelledError:
            pass
        paper_id_var.set(None)
        chat_id_var.reset(chat_tok)


async def run_analysis(job_id: str, worker_id: Optional[str] = None) -> Dict[str, Any]:
    """Execute a durable multi-agent analysis job with stage resume and cancel checks."""
    from src.research_intelligence_system.agents.orchestrator_agent import OrchestratorAgent

    wid = worker_id or _worker_id()
    async with AsyncSessionLocal() as db:
        job = await claim_job_running(db, job_id, wid)
        if not job:
            existing = await get_job(db, job_id)
            return {"status": existing.status if existing else "missing", "job_id": job_id}

        payload = job.payload or {}
        chat_id = str(job.chat_id)
        paper_ids = list(payload.get("paper_ids", []))
        llm_id = str(payload.get("llm_id") or "openrouter/free")
        resume = bool(payload.get("resume", True))
        force = bool(payload.get("force", False))

    chat_tok = chat_id_var.set(chat_id)
    hb_task = asyncio.create_task(_heartbeat_loop(job_id))
    try:
        async with AsyncSessionLocal() as db:
            orchestrator = OrchestratorAgent(llm_id=llm_id)
            res = await orchestrator.run_full_analysis(
                chat_id=chat_id,
                paper_ids=paper_ids,
                db=db,
                resume=resume,
                force=force,
                job_id=job_id,
            )
            if res.get("cancelled"):
                await finish_job(db, job_id, "cancelled", error="Cancelled by user.")
                status = "cancelled"
            elif res.get("errors") and not res.get("results"):
                await finish_job(db, job_id, "failed", error="; ".join(res["errors"]))
                status = "failed"
            else:
                await finish_job(db, job_id, "succeeded", error="; ".join(res.get("errors", [])))
                status = "succeeded"
        logger.info(f"[WORKER] analysis finished job_id={job_id} status={status}")
        return {"status": status, "job_id": job_id}
    except Exception as exc:
        logger.error(f"[WORKER] analysis failed job_id={job_id}: {exc}", exc_info=True)
        async with AsyncSessionLocal() as err_db:
            await finish_job(err_db, job_id, "failed", error=str(exc))
        return {"status": "failed", "job_id": job_id, "error": str(exc)}
    finally:
        hb_task.cancel()
        try:
            await hb_task
        except asyncio.CancelledError:
            pass
        _release_stage_vram()
        chat_id_var.reset(chat_tok)


async def dispatch_job_message(raw_msg: str, worker_id: Optional[str] = None) -> Dict[str, Any]:
    data = json.loads(raw_msg)
    job_id = data["job_id"]
    job_type = data["job_type"]
    if job_type == "ingest":
        return await ingest_paper(job_id, worker_id=worker_id)
    if job_type == "analyze":
        return await run_analysis(job_id, worker_id=worker_id)
    raise ValueError(f"Unknown job_type: {job_type}")


async def startup_worker(warm_embeddings: bool = True) -> int:
    """Initialize DB, recover stale running jobs from crashed workers, warm resident embedder."""
    await init_db()
    await redis_service.get_redis()
    async with AsyncSessionLocal() as db:
        recovered = await recover_stale_jobs(db, stale_after_seconds=JOB_STALE_SECONDS)
    if recovered:
        logger.warning(f"[WORKER] recovered {recovered} stale running job(s) as failed")

    # Warm ONLY the small resident embedder (~0.1 GB); heavy stage models stay lazy for 4 GB VRAM.
    if warm_embeddings and os.getenv("AMARIS_DISABLE_PREWARM") != "1":
        from src.research_intelligence_system.rag.vector_store import _store

        await asyncio.get_running_loop().run_in_executor(None, lambda: _store.embeddings)
    return recovered


async def run_worker_forever(
    concurrency: int = WORKER_CONCURRENCY,
    poll_timeout: int = 2,
    stop_event: Optional[asyncio.Event] = None,
) -> None:
    """Main worker loop consuming durable jobs from Redis with bounded concurrency."""
    await startup_worker()
    r = await redis_service.get_redis()
    sem = asyncio.Semaphore(max(1, concurrency))
    wid = _worker_id()
    logger.info(f"[WORKER] started id={wid} concurrency={concurrency}")

    async def _run_and_ack(raw_item: str) -> None:
        try:
            await dispatch_job_message(raw_item, worker_id=wid)
        finally:
            try:
                await r.lrem(JOB_PROCESSING_KEY, 1, raw_item)
            except Exception as exc:
                logger.warning(f"[WORKER] failed removing processing item: {exc}")
            sem.release()

    tasks: set[asyncio.Task[None]] = set()
    while stop_event is None or not stop_event.is_set():
        await sem.acquire()
        try:
            raw_item = await r.blmove(
                JOB_QUEUE_KEY,
                JOB_PROCESSING_KEY,
                poll_timeout,
                "LEFT",
                "RIGHT",
            )
        except Exception as exc:
            sem.release()
            logger.warning(f"[WORKER] queue poll error: {exc}")
            await asyncio.sleep(1.0)
            continue

        if not raw_item:
            sem.release()
            continue

        task = asyncio.create_task(_run_and_ack(raw_item))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(run_worker_forever())
