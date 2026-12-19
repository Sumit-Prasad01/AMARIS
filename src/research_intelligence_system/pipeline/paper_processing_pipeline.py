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
from typing import Optional

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.constants import BASE_DIR
from src.research_intelligence_system.database.chat_repository import update_chat_title
from src.research_intelligence_system.database.models import PaperAnalysis
from src.research_intelligence_system.database.paper_repository import (
    save_paper_figures,
    save_paper_tables,
    save_references_raw,
)
from src.research_intelligence_system.rag.pdf_parser import parse_pdf_document
from src.research_intelligence_system.tools.openrouter_vlm import describe_figures_batch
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

        # ── parse + chunk with layout, tables, figures, and references_raw ──
        figures_dir = os.path.join(BASE_DIR, str(chat_id), "figures", str(paper_id))
        chunks, parsed_doc = await parse_pdf_document(
            pdf_path,
            chat_id=chat_id,
            paper_id=paper_id,
            source_filename=display_name,
            figures_dir=figures_dir,
        )
        tables = parsed_doc.tables
        figures = parsed_doc.figures
        references_raw = parsed_doc.references_raw
        if not chunks:
            raise CustomException("No chunks produced from PDF.")

        if figures:
            described_count = await describe_figures_batch(figures)
            if described_count > 0:
                desc_by_caption = {
                    (f.page, f.caption): f.ocr_text for f in figures if getattr(f, "ocr_text", "")
                }
                for ch in chunks:
                    if ch.metadata.get("type") == "figure":
                        key = (
                            int(ch.metadata.get("page", 0)),
                            str(ch.metadata.get("caption") or ""),
                        )
                        desc = desc_by_caption.get(key)
                        if desc and desc not in ch.page_content:
                            ch.page_content = f"{ch.page_content}\n{desc}".strip()

        if db is not None:
            if references_raw:
                await save_references_raw(db, paper_id, references_raw)
            if tables:
                await save_paper_tables(db, paper_id, chat_id, tables)
            if figures:
                await save_paper_figures(db, paper_id, chat_id, figures)

        logger.info(
            f"[INGEST] {len(chunks)} chunks, {len(tables)} tables, {len(figures)} figures "
            f"(parser={parsed_doc.parser_name}, paper_id={paper_id}) → storing …"
        )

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
