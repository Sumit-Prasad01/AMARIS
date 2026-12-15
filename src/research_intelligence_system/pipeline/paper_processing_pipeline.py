"""
paper_processing_pipeline.py
Stage 1+2: Create PaperAnalysis (pending) -> parse PDF -> chunks (with paper_id/page) -> Qdrant.
Full agent analysis triggered separately via orchestrator.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import uuid as uuid_lib
from typing import Dict, List, Optional

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.database.chat_repository import update_chat_title
from src.research_intelligence_system.database.models import PaperAnalysis
from src.research_intelligence_system.rag.pdf_parser import parse_pdf
from src.research_intelligence_system.rag.retriever import invalidate_retriever_cache
from src.research_intelligence_system.rag.vector_store import (
    async_add_documents,
    async_delete_by_paper,
    invalidate_search_cache,
)
from src.research_intelligence_system.utils.custom_exception import CustomException
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

BATCH_SIZE = 64


def _batch(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def compute_file_hash(pdf_path: str) -> str:
    h = hashlib.md5()
    with open(pdf_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_display_filename(filename: str) -> str:
    """Strip the 32-char UUID hex prefix added on upload."""
    return re.sub(r"^[a-f0-9]{32}_", "", filename or "paper")


async def _create_paper_analysis(
    db: AsyncSession,
    chat_id: str,
    pdf_path: str,
) -> str:
    """Create a pending PaperAnalysis row BEFORE Qdrant upsert and return its UUID."""
    file_hash = await asyncio.get_running_loop().run_in_executor(None, compute_file_hash, pdf_path)
    filename = os.path.basename(pdf_path)

    paper = PaperAnalysis(
        id=uuid_lib.uuid4(),
        chat_id=uuid_lib.UUID(chat_id),
        filename=filename,
        file_hash=file_hash,
        analysis_status="pending",
    )
    db.add(paper)
    await db.commit()
    await db.refresh(paper)
    logger.info(f"[INGEST] PaperAnalysis created id={paper.id} status=pending")

    clean = re.sub(r"\.pdf$", "", clean_display_filename(filename), flags=re.IGNORECASE)
    clean = clean.replace("_", " ").replace("-", " ").strip()
    if clean:
        await update_chat_title(db, chat_id, clean[:100])
        logger.info(f"[INGEST] chat title set to '{clean[:100]}'")

    return str(paper.id)


async def _cleanup_failed_paper(db: AsyncSession, paper_id: str) -> None:
    """Remove pending PaperAnalysis row and partial vectors if ingestion fails."""
    try:
        await async_delete_by_paper(paper_id)
    except Exception as cleanup_err:
        logger.warning(f"[INGEST] failed to clean vectors for {paper_id}: {cleanup_err}")
    try:
        await db.execute(delete(PaperAnalysis).where(PaperAnalysis.id == uuid_lib.UUID(paper_id)))
        await db.commit()
    except Exception as db_err:
        logger.warning(f"[INGEST] failed to remove DB row for {paper_id}: {db_err}")
        await db.rollback()


async def ingest_pdf(
    chat_id: str,
    pdf_path: str,
    db: Optional[AsyncSession] = None,
    paper_id: Optional[str] = None,
    source_filename: Optional[str] = None,
) -> str:
    """
    Stage 1+2: Create/use PaperAnalysis row -> parse PDF -> embed -> store in Qdrant.
    Returns paper_id (UUID string).
    """
    created_in_db = False
    try:
        logger.info(f"[INGEST] chat_id={chat_id} path={pdf_path}")

        if paper_id is None:
            if db is not None:
                paper_id = await _create_paper_analysis(
                    db=db,
                    chat_id=chat_id,
                    pdf_path=pdf_path,
                )
                created_in_db = True
            else:
                paper_id = str(uuid_lib.uuid4())

        display_name = source_filename or clean_display_filename(os.path.basename(pdf_path))

        # ── parse + chunk with paper_id and page metadata ───────────────────
        chunks = await parse_pdf(
            pdf_path,
            chat_id=chat_id,
            paper_id=paper_id,
            source_filename=display_name,
        )
        if not chunks:
            raise CustomException("No chunks produced from PDF.")

        logger.info(f"[INGEST] {len(chunks)} chunks (paper_id={paper_id}) → storing …")

        # ── store in Qdrant ─────────────────────────────────────────────────
        await asyncio.gather(
            *[
                async_add_documents(batch, chat_id, paper_id=paper_id)
                for batch in _batch(chunks, BATCH_SIZE)
            ]
        )

        invalidate_retriever_cache(chat_id)
        invalidate_search_cache(chat_id)

        logger.info(f"[INGEST] done chat_id={chat_id} paper_id={paper_id}")
        return paper_id

    except Exception as e:
        if created_in_db and db is not None and paper_id:
            await _cleanup_failed_paper(db, paper_id)
        logger.exception("[INGEST] failed")
        raise CustomException("PDF ingestion failed.", e)


async def ingest_multiple(
    chat_id: str,
    pdf_paths: List[str],
    db: Optional[AsyncSession] = None,
    source_filenames: Optional[Dict[str, str]] = None,
) -> List[str]:
    """
    Ingest multiple PDFs sequentially when sharing one AsyncSession (safe for SQLAlchemy)
    or concurrently when db is None. Returns list of paper_ids.
    """
    source_filenames = source_filenames or {}
    if db is not None:
        paper_ids: List[str] = []
        for p in pdf_paths:
            try:
                pid = await ingest_pdf(
                    chat_id,
                    p,
                    db=db,
                    source_filename=source_filenames.get(p),
                )
                paper_ids.append(pid)
            except Exception as exc:
                logger.error(f"[INGEST] failed for {p}: {exc}")
                paper_ids.append("")
        return paper_ids

    results = await asyncio.gather(
        *[
            ingest_pdf(chat_id, p, db=None, source_filename=source_filenames.get(p))
            for p in pdf_paths
        ],
        return_exceptions=True,
    )
    paper_ids = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            logger.error(f"[INGEST] failed for {pdf_paths[i]}: {r}")
            paper_ids.append("")
        else:
            paper_ids.append(r)
    return paper_ids
