"""
paper_router.py — PDF upload + analysis pipeline endpoints
POST /chats/{chat_id}/upload
GET  /chats/{chat_id}/status
POST /chats/{chat_id}/analyze
GET  /chats/{chat_id}/analysis-status
GET  /chats/{chat_id}/analysis
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import uuid
from typing import Dict, List, Optional

import aiofiles
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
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
from src.research_intelligence_system.database.paper_repository import (
    get_comparison,
    get_latest_analysis_run_with_stages,
    get_literature_review,
    get_paper_analyses,
    get_paper_by_hash,
)
from src.research_intelligence_system.pipeline.paper_processing_pipeline import ingest_pdf
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import chat_id_var, paper_id_var

logger = get_logger(__name__)
router = APIRouter(prefix="/chats", tags=["papers"])

# ── In-memory status stores ───────────────────────────────────────────────────
# Replaced by durable jobs in Phase 5; kept process-local until then.
_ingest_status: Dict[str, Dict] = {}
_analysis_status: Dict[str, Dict] = {}


# ── Helpers ───────────────────────────────────────────────────────────────────
def _set_ingest(
    chat_id: str,
    status: str,
    paper_ids: Optional[List[str]] = None,
    error: Optional[str] = None,
    in_flight: int = 0,
) -> None:
    _ingest_status[chat_id] = {
        "status": status,
        "paper_ids": list(paper_ids) if paper_ids is not None else [],
        "error": error,
        "in_flight": in_flight,
    }


def _set_analysis(chat_id: str, status: str, error: Optional[str] = None) -> None:
    _analysis_status[chat_id] = {"status": status, "error": error}


# ── Background tasks ──────────────────────────────────────────────────────────
async def _run_ingest(
    chat_id: str,
    file_path: str,
    source_filename: Optional[str] = None,
) -> None:
    """Ingest a single PDF -> PaperAnalysis (pending) -> Qdrant."""
    from src.research_intelligence_system.database.database import AsyncSessionLocal

    chat_id_var.set(chat_id)
    logger.info(f"[INGEST] starting chat_id={chat_id} file={file_path}")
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

        state = _ingest_status.get(chat_id, {})
        existing_ids = list(state.get("paper_ids", []))
        if paper_id and paper_id not in existing_ids:
            existing_ids.append(paper_id)
        remaining = max(0, int(state.get("in_flight", 1)) - 1)
        next_status = "processing" if remaining > 0 else ("ready" if existing_ids else "failed")
        _set_ingest(
            chat_id,
            next_status,
            paper_ids=existing_ids,
            error=state.get("error"),
            in_flight=remaining,
        )
        logger.info(f"[INGEST] ready chat_id={chat_id} paper_id={paper_id}")

    except Exception as e:
        logger.error(f"[INGEST] failed: {e}", exc_info=True)
        state = _ingest_status.get(chat_id, {})
        existing_ids = list(state.get("paper_ids", []))
        remaining = max(0, int(state.get("in_flight", 1)) - 1)
        next_status = "processing" if remaining > 0 else "failed"
        _set_ingest(
            chat_id,
            next_status,
            paper_ids=existing_ids,
            error=str(e),
            in_flight=remaining,
        )


async def _run_analysis(chat_id: str, paper_ids: List[str], llm_id: str) -> None:
    """Run full multi-agent analysis pipeline on uploaded papers."""
    from src.research_intelligence_system.agents.orchestrator_agent import OrchestratorAgent
    from src.research_intelligence_system.database.database import AsyncSessionLocal

    chat_id_var.set(chat_id)
    _set_analysis(chat_id, "running")
    logger.info(f"[ANALYSIS] starting chat_id={chat_id} papers={paper_ids}")

    try:
        async with AsyncSessionLocal() as db:
            orchestrator = OrchestratorAgent(llm_id=llm_id)
            await orchestrator.run_full_analysis(
                chat_id=chat_id,
                paper_ids=paper_ids,
                db=db,
            )
        _set_analysis(chat_id, "complete")
        logger.info(f"[ANALYSIS] complete chat_id={chat_id}")

    except Exception as e:
        logger.error(f"[ANALYSIS] failed: {e}", exc_info=True)
        _set_analysis(chat_id, "failed", error=str(e))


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

    logger.info(f"[INGEST] chat_id={chat_id} path={file_path}")

    prev = _ingest_status.get(chat_id, {})
    _set_ingest(
        chat_id,
        "processing",
        paper_ids=prev.get("paper_ids", []),
        error=None,
        in_flight=int(prev.get("in_flight", 0)) + 1,
    )

    asyncio.get_running_loop().create_task(
        _run_ingest(chat_id, file_path, source_filename=orig_name)
    )
    return {"status": "processing", "filename": safe_name}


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
    state = _ingest_status.get(chat_id)
    if not state:
        return {"status": "unknown", "paper_ids": [], "error": None}
    return {
        "status": state.get("status", "unknown"),
        "paper_ids": state.get("paper_ids", []),
        "error": state.get("error"),
    }


@router.post("/{chat_id}/analyze")
async def trigger_analysis(
    chat_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Trigger full multi-agent analysis. Called when user clicks 'Run Analysis'."""
    chat_id_var.set(chat_id)
    chat = await get_chat(db, chat_id, user["sub"])
    if not chat:
        raise HTTPException(404, "Chat not found.")

    status = _ingest_status.get(chat_id, {})
    if status.get("in_flight", 0) > 0 or status.get("status") == "processing":
        raise HTTPException(400, "PDF still processing — please wait.")

    analyses = await get_paper_analyses(db, chat_id)
    paper_ids = [str(a.id) for a in analyses] or status.get("paper_ids", [])

    if not paper_ids:
        raise HTTPException(400, "No papers found. Upload a PDF first.")

    asyncio.get_running_loop().create_task(_run_analysis(chat_id, paper_ids, chat.llm_id))
    return {"status": "running", "paper_count": len(paper_ids)}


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

    mem_state = _analysis_status.get(chat_id)
    run_data = await get_latest_analysis_run_with_stages(db, chat_id) if db is not None else None

    if mem_state:
        resp = {
            "status": mem_state.get("status", "not_started"),
            "error": mem_state.get("error"),
            "stages": run_data["stages"] if run_data else [],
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
