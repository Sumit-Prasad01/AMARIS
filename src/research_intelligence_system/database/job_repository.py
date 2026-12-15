"""Repository operations for durable jobs and idempotent stage checkpoints."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

from sqlalchemy import and_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.research_intelligence_system.database.models import Job, JobStage


class ConcurrentAnalysisError(ValueError):
    """Raised when an analyze job is already queued or running for a chat."""


async def create_job(
    db: AsyncSession,
    chat_id: str,
    job_type: str,
    payload: Optional[Dict[str, Any]] = None,
    paper_id: Optional[str] = None,
) -> Job:
    job = Job(
        id=uuid.uuid4(),
        chat_id=uuid.UUID(chat_id),
        paper_id=uuid.UUID(paper_id) if paper_id else None,
        job_type=job_type,
        status="queued",
        payload=payload or {},
        attempts=0,
        cancel_requested=False,
    )
    db.add(job)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        if job_type == "analyze":
            raise ConcurrentAnalysisError(
                "An analysis job is already queued or running for this chat."
            ) from exc
        raise
    await db.refresh(job)
    return job


async def get_job(db: AsyncSession, job_id: str) -> Optional[Job]:
    return await db.scalar(
        select(Job).where(Job.id == uuid.UUID(job_id)).options(selectinload(Job.stages))
    )


async def get_active_job(db: AsyncSession, chat_id: str, job_type: str) -> Optional[Job]:
    return await db.scalar(
        select(Job)
        .where(
            Job.chat_id == uuid.UUID(chat_id),
            Job.job_type == job_type,
            Job.status.in_(["queued", "running"]),
        )
        .order_by(Job.created_at.desc())
    )


async def get_jobs_for_chat(
    db: AsyncSession, chat_id: str, job_type: Optional[str] = None, limit: int = 50
) -> List[Job]:
    stmt = select(Job).where(Job.chat_id == uuid.UUID(chat_id))
    if job_type:
        stmt = stmt.where(Job.job_type == job_type)
    stmt = stmt.order_by(Job.created_at.desc()).limit(limit)
    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_latest_job(db: AsyncSession, chat_id: str, job_type: str) -> Optional[Job]:
    return await db.scalar(
        select(Job)
        .where(
            Job.chat_id == uuid.UUID(chat_id),
            Job.job_type == job_type,
        )
        .options(selectinload(Job.stages))
        .order_by(Job.created_at.desc())
    )


async def claim_job_running(db: AsyncSession, job_id: str, worker_id: str) -> Optional[Job]:
    """Atomically move a queued job to running; return None if already claimed or cancelled."""
    now = datetime.now(timezone.utc)
    result = await db.execute(
        update(Job)
        .where(
            Job.id == uuid.UUID(job_id),
            Job.status == "queued",
            Job.cancel_requested.is_(False),
        )
        .values(
            status="running",
            worker_id=worker_id,
            started_at=now,
            heartbeat_at=now,
            attempts=Job.attempts + 1,
        )
    )
    await db.commit()
    if result.rowcount == 0:
        return None
    return await get_job(db, job_id)


async def heartbeat_job(db: AsyncSession, job_id: str) -> None:
    await db.execute(
        update(Job)
        .where(Job.id == uuid.UUID(job_id), Job.status == "running")
        .values(heartbeat_at=datetime.now(timezone.utc))
    )
    await db.commit()


async def finish_job(
    db: AsyncSession,
    job_id: str,
    status: str,
    error: str = "",
    paper_id: Optional[str] = None,
) -> None:
    values: Dict[str, Any] = {
        "status": status,
        "error": error,
        "finished_at": datetime.now(timezone.utc),
    }
    if paper_id:
        values["paper_id"] = uuid.UUID(paper_id)
    await db.execute(update(Job).where(Job.id == uuid.UUID(job_id)).values(**values))
    await db.commit()


async def request_job_cancel(db: AsyncSession, chat_id: str) -> Optional[Job]:
    """Request cancellation on the active analyze job for chat_id."""
    active = await get_active_job(db, chat_id, "analyze")
    if not active:
        return None
    now = datetime.now(timezone.utc)
    values: Dict[str, Any] = {"cancel_requested": True}
    if active.status == "queued":
        values["status"] = "cancelled"
        values["error"] = "Cancelled by user before execution."
        values["finished_at"] = now
    await db.execute(update(Job).where(Job.id == active.id).values(**values))
    await db.commit()
    return await get_job(db, str(active.id))


async def is_job_cancelled(db: AsyncSession, job_id: str) -> bool:
    row = await db.scalar(select(Job.cancel_requested).where(Job.id == uuid.UUID(job_id)))
    return bool(row)


async def create_job_stage(
    db: AsyncSession,
    job_id: str,
    chat_id: str,
    stage: str,
    paper_id: Optional[str] = None,
    status: str = "running",
    attempts: int = 1,
    output_pointer: Optional[str] = None,
) -> JobStage:
    now = datetime.now(timezone.utc)
    row = JobStage(
        id=uuid.uuid4(),
        job_id=uuid.UUID(job_id),
        chat_id=uuid.UUID(chat_id),
        paper_id=uuid.UUID(paper_id) if paper_id else None,
        stage=stage,
        status=status,
        attempts=attempts,
        output_pointer=output_pointer,
        started_at=now,
        finished_at=now if status in ("succeeded", "skipped", "failed") else None,
        duration_ms=0.0 if status == "skipped" else None,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return row


async def finish_job_stage(
    db: AsyncSession,
    stage_id: str,
    status: str,
    duration_ms: float,
    attempts: int = 1,
    output_pointer: Optional[str] = None,
    error: Optional[str] = None,
) -> None:
    values: Dict[str, Any] = {
        "status": status,
        "duration_ms": round(duration_ms, 2),
        "attempts": attempts,
        "error": error,
        "finished_at": datetime.now(timezone.utc),
    }
    if output_pointer is not None:
        values["output_pointer"] = output_pointer
    await db.execute(update(JobStage).where(JobStage.id == uuid.UUID(stage_id)).values(**values))
    await db.commit()


async def get_completed_stage_keys(
    db: AsyncSession, chat_id: str
) -> Set[Tuple[Optional[str], str]]:
    """Return {(paper_id_or_None, stage)} pairs that previously succeeded for this chat."""
    result = await db.execute(
        select(JobStage.paper_id, JobStage.stage).where(
            JobStage.chat_id == uuid.UUID(chat_id),
            JobStage.status == "succeeded",
        )
    )
    return {(str(row[0]) if row[0] else None, str(row[1])) for row in result.all()}


async def recover_stale_jobs(db: AsyncSession, stale_after_seconds: int = 300) -> int:
    """Mark abandoned 'running' jobs with expired heartbeats (or missing worker heartbeat) failed."""
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(seconds=stale_after_seconds)
    stmt = (
        update(Job)
        .where(
            and_(
                Job.status == "running",
                (Job.heartbeat_at.is_(None)) | (Job.heartbeat_at < cutoff),
            )
        )
        .values(
            status="failed",
            error="Worker restarted or timed out while job was running; resume available.",
            finished_at=now,
        )
    )
    result = await db.execute(stmt)
    await db.commit()
    return int(result.rowcount or 0)
