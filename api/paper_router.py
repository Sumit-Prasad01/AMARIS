"""
paper_router.py — PDF upload + analysis pipeline endpoints
POST /chats/{chat_id}/upload
GET  /chats/{chat_id}/status
POST /chats/{chat_id}/analyze
GET  /chats/{chat_id}/analysis-status
GET  /chats/{chat_id}/analysis
"""

from __future__ import annotations

import hashlib
import os
import re
import uuid
from typing import Dict, Optional

import aiofiles
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import enforce_rate_limit, get_current_user
from src.research_intelligence_system.constants import (
    BASE_DIR,
    MAX_FILES_PER_CHAT,
    MAX_MB,
    MAX_USER_STORAGE_MB,
)
from src.research_intelligence_system.database.chat_repository import get_chat, get_user_chats
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.database.job_repository import (
    ConcurrentAnalysisError,
    create_job,
    get_active_job,
    get_jobs_for_chat,
    get_latest_job,
    request_job_cancel,
)
from src.research_intelligence_system.database.paper_repository import (
    get_comparison,
    get_latest_analysis_run_with_stages,
    get_literature_review,
    get_paper_analyses,
    get_paper_by_hash,
)
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import chat_id_var
from src.research_intelligence_system.worker import enqueue_job, signal_job_cancel

logger = get_logger(__name__)
router = APIRouter(prefix="/chats", tags=["papers"])

_ANALYSIS_STATUS_MAP = {
    "queued": "running",
    "running": "running",
    "succeeded": "complete",
    "failed": "failed",
    "cancelled": "failed",
}


def _sanitize_filename(raw_name: str) -> str:
    base = os.path.basename((raw_name or "").replace("\\", "/"))
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).lstrip(".")
    return cleaned[:180] or "document.pdf"


async def _user_storage_bytes(db: AsyncSession, user_id: str) -> int:
    total = 0
    chats = await get_user_chats(db, user_id)
    for c in chats:
        chat_dir = os.path.join(BASE_DIR, str(c.id))
        if not os.path.isdir(chat_dir):
            continue
        for entry in os.scandir(chat_dir):
            if entry.is_file():
                total += entry.stat().st_size
    return total


# ── Endpoints ─────────────────────────────────────────────────────────────────
@router.post("/{chat_id}/upload")
async def upload_pdf(
    chat_id: str,
    request: Request,
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    chat_id_var.set(chat_id)
    await enforce_rate_limit(
        request, "chat_upload", limit=10, window_seconds=60, subject=str(user.get("sub") or "")
    )
    chat = await get_chat(db, chat_id, user["sub"])
    if not chat:
        raise HTTPException(404, "Chat not found.")

    orig_name = _sanitize_filename(file.filename or "document.pdf")
    if not orig_name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files accepted.")

    remaining_user_quota: Optional[int] = None
    if db is not None:
        existing_analyses = await get_paper_analyses(db, chat_id)
        if len(existing_analyses) >= MAX_FILES_PER_CHAT:
            raise HTTPException(
                400, f"Maximum PDFs per chat ({MAX_FILES_PER_CHAT}) reached."
            )
        used_bytes = await _user_storage_bytes(db, str(user["sub"]))
        quota_bytes = MAX_USER_STORAGE_MB * 1024 * 1024
        if used_bytes >= quota_bytes:
            raise HTTPException(
                413, f"User storage quota ({MAX_USER_STORAGE_MB} MB) exceeded."
            )
        remaining_user_quota = quota_bytes - used_bytes

    max_bytes = MAX_MB * 1024 * 1024
    chat_dir = os.path.join(BASE_DIR, chat_id)
    os.makedirs(chat_dir, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}_{orig_name}"
    file_path = os.path.join(chat_dir, safe_name)

    hasher = hashlib.md5()
    total_bytes = 0
    header_checked = False
    try:
        async with aiofiles.open(file_path, "wb") as out_f:
            while True:
                chunk = await file.read(65536)
                if not chunk:
                    break
                if not header_checked:
                    if not chunk.startswith(b"%PDF-"):
                        raise HTTPException(400, "Invalid PDF file (missing %PDF- magic bytes).")
                    header_checked = True
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(413, f"File exceeds {MAX_MB} MB.")
                if remaining_user_quota is not None and total_bytes > remaining_user_quota:
                    raise HTTPException(
                        413, f"User storage quota ({MAX_USER_STORAGE_MB} MB) exceeded."
                    )
                hasher.update(chunk)
                await out_f.write(chunk)

        if not header_checked:
            raise HTTPException(400, "Invalid PDF file (empty upload).")

        file_hash = hasher.hexdigest()
        existing_paper = await get_paper_by_hash(db, chat_id, file_hash)
        if existing_paper:
            try:
                os.remove(file_path)
            except OSError:
                pass
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "This PDF has already been uploaded to this chat.",
                    "duplicate": True,
                    "paper_id": str(existing_paper.id),
                    "filename": existing_paper.filename,
                },
            )
    except HTTPException:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        raise
    except Exception:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError:
                pass
        raise

    logger.info(f"[INGEST] queuing durable job chat_id={chat_id} path={file_path}")
    job = await create_job(
        db,
        chat_id=chat_id,
        job_type="ingest",
        payload={"file_path": file_path, "source_filename": orig_name},
    )
    await enqueue_job(str(job.id), "ingest")
    return {"status": "processing", "filename": safe_name, "job_id": str(job.id)}


@router.get("/{chat_id}/status")
async def ingest_status(
    chat_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    chat_id_var.set(chat_id)
    chat = await get_chat(db, chat_id, user["sub"])
    if not chat:
        raise HTTPException(404, "Chat not found.")

    jobs = await get_jobs_for_chat(db, chat_id, job_type="ingest") if db is not None else []
    analyses = await get_paper_analyses(db, chat_id) if db is not None else []
    paper_ids = [str(a.id) for a in analyses]
    for j in jobs:
        if j.paper_id and str(j.paper_id) not in paper_ids:
            paper_ids.append(str(j.paper_id))

    if any(j.status in ("queued", "running") for j in jobs):
        mapped = "processing"
    elif paper_ids or (jobs and jobs[0].status == "succeeded"):
        mapped = "ready"
    elif jobs and jobs[0].status in ("failed", "cancelled"):
        mapped = "failed"
    else:
        mapped = "unknown"

    latest = jobs[0] if jobs else None
    return {
        "status": mapped,
        "paper_ids": paper_ids,
        "error": (latest.error or None) if latest else None,
        "job_id": str(latest.id) if latest else None,
    }


@router.post("/{chat_id}/analyze")
async def trigger_analysis(
    chat_id: str,
    resume: bool = Query(default=True),
    force: bool = Query(default=False),
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Queue durable multi-agent analysis pipeline on uploaded papers."""
    chat_id_var.set(chat_id)
    chat = await get_chat(db, chat_id, user["sub"])
    if not chat:
        raise HTTPException(404, "Chat not found.")

    active_ingest = await get_active_job(db, chat_id, "ingest")
    if active_ingest is not None:
        raise HTTPException(400, "PDF still processing — please wait.")

    analyses = await get_paper_analyses(db, chat_id)
    paper_ids = [str(a.id) for a in analyses]
    if not paper_ids:
        raise HTTPException(400, "No papers found. Upload a PDF first.")

    existing_analyze = await get_active_job(db, chat_id, "analyze")
    if existing_analyze is not None:
        raise HTTPException(409, "An analysis job is already running for this chat.")

    effective_resume = False if force else resume
    try:
        job = await create_job(
            db,
            chat_id=chat_id,
            job_type="analyze",
            payload={
                "paper_ids": paper_ids,
                "llm_id": chat.llm_id,
                "resume": effective_resume,
                "force": force,
            },
        )
    except ConcurrentAnalysisError as exc:
        raise HTTPException(409, str(exc))

    await enqueue_job(str(job.id), "analyze")
    return {
        "status": "running",
        "paper_count": len(paper_ids),
        "job_id": str(job.id),
        "resume": effective_resume,
        "force": force,
    }


@router.post("/{chat_id}/analysis/cancel")
async def cancel_analysis(
    chat_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Request cooperative cancellation of an active analyze job."""
    chat_id_var.set(chat_id)
    chat = await get_chat(db, chat_id, user["sub"])
    if not chat:
        raise HTTPException(404, "Chat not found.")

    job = await request_job_cancel(db, chat_id)
    if not job:
        raise HTTPException(404, "No active analysis job to cancel.")

    await signal_job_cancel(str(job.id))
    return {
        "status": "cancelling" if job.status == "running" else job.status,
        "job_id": str(job.id),
    }


@router.get("/{chat_id}/analysis-status")
async def analysis_status(
    chat_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    chat_id_var.set(chat_id)
    chat = await get_chat(db, chat_id, user["sub"])
    if not chat:
        raise HTTPException(404, "Chat not found.")

    latest_job = await get_latest_job(db, chat_id, "analyze") if db is not None else None
    run_data = await get_latest_analysis_run_with_stages(db, chat_id) if db is not None else None

    if latest_job is not None:
        mapped_status = _ANALYSIS_STATUS_MAP.get(latest_job.status, latest_job.status)
        if run_data and run_data.get("stages"):
            stages = run_data["stages"]
        else:
            stages = [
                {
                    "stage": s.stage,
                    "paper_id": str(s.paper_id) if s.paper_id else None,
                    "status": s.status,
                    "duration_ms": s.duration_ms,
                    "error": s.error,
                    "output_pointer": s.output_pointer,
                    "attempts": s.attempts,
                    "started_at": s.started_at.isoformat() if s.started_at else None,
                    "finished_at": s.finished_at.isoformat() if s.finished_at else None,
                }
                for s in (latest_job.stages or [])
            ]
        resp: Dict[str, object] = {
            "status": mapped_status,
            "job_status": latest_job.status,
            "job_id": str(latest_job.id),
            "error": latest_job.error or (run_data["error"] if run_data else None) or None,
            "stages": stages,
        }
        if run_data:
            resp["run_id"] = run_data["run_id"]
            resp["duration_ms"] = run_data["duration_ms"]
        return resp

    if run_data:
        return {
            "status": run_data["status"],
            "error": run_data["error"],
            "run_id": run_data["run_id"],
            "duration_ms": run_data["duration_ms"],
            "stages": run_data["stages"],
        }

    return {"status": "not_started", "error": None, "stages": []}


@router.get("/{chat_id}/analysis")
async def get_analysis(
    chat_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return all agent outputs for this chat."""
    chat_id_var.set(chat_id)
    chat = await get_chat(db, chat_id, user["sub"])
    if not chat:
        raise HTTPException(404, "Chat not found.")

    analyses = await get_paper_analyses(db, chat_id)
    if not analyses:
        raise HTTPException(404, "No analysis found. Run analysis first.")

    comparison = await get_comparison(db, chat_id)
    lit_review = await get_literature_review(db, chat_id)

    paper_list = [
        {
            "paper_id": str(a.id),
            "filename": a.filename,
            "status": a.analysis_status,
            "entities": a.entities,
            "summaries": a.summaries,
            "refined_summary": a.refined_summary,
            "quality_score": a.quality_score,
            "research_gaps": a.research_gaps,
            "future_directions": a.future_directions,
            "triples": a.triples,
            "similar_papers": a.similar_papers,
            "hallucination_score": a.hallucination_score,
            "faithfulness_score": a.faithfulness_score,
            "hallucinated_sentences": a.hallucinated_sentences,
        }
        for a in analyses
    ]

    return {
        "papers": paper_list,
        "comparison": {
            "comparison_table": comparison.comparison_table if comparison else {},
            "ranking": comparison.ranking if comparison else [],
            "evolution_trends": comparison.evolution_trends if comparison else "",
            "positioning": comparison.positioning if comparison else "",
            "web_papers_used": comparison.web_papers_used if comparison else [],
            "comparison_type": comparison.comparison_type if comparison else "",
        }
        if comparison
        else {},
        "literature_review": {
            "themes": lit_review.themes if lit_review else [],
            "review_text": lit_review.review_text if lit_review else "",
            "research_gaps_summary": lit_review.research_gaps_summary if lit_review else "",
            "future_directions": lit_review.future_directions if lit_review else "",
            "overall_quality": lit_review.overall_quality if lit_review else 0.0,
        }
        if lit_review
        else {},
        "cross_paper_gaps": {
            "gaps": lit_review.cross_paper_gaps if lit_review else [],
            "field_insight": lit_review.field_level_insight if lit_review else "",
            "novelty_score": lit_review.cross_paper_novelty if lit_review else 0.0,
        }
        if lit_review
        else {},
    }
