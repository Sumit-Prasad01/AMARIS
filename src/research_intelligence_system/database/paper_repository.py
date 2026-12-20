from __future__ import annotations

from datetime import datetime, timezone
import uuid
from typing import List, Optional, Any, Dict

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.research_intelligence_system.database.models import (
    AnalysisRun,
    AnalysisStageRun,
    GraphSnapshot,
    KnowledgeTriple,
    LiteratureReview,
    PaperAnalysis,
    PaperComparison,
    PaperFigure,
    PaperReference,
    PaperTable,
)
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)


# ── PaperAnalysis ─────────────────────────────────────────────────────────────
async def get_paper_analyses(db: AsyncSession, chat_id: str) -> List[PaperAnalysis]:
    result = await db.execute(
        select(PaperAnalysis)
        .where(PaperAnalysis.chat_id == uuid.UUID(chat_id))
        .order_by(PaperAnalysis.created_at)
    )
    return list(result.scalars().all())


async def get_paper_by_hash(
    db: AsyncSession, chat_id: str, file_hash: str
) -> Optional[PaperAnalysis]:
    """Find an existing PaperAnalysis in the same chat with the same MD5 hash."""
    return await db.scalar(
        select(PaperAnalysis).where(
            PaperAnalysis.chat_id == uuid.UUID(chat_id),
            PaperAnalysis.file_hash == file_hash,
        )
    )


async def get_paper_analysis(db: AsyncSession, paper_id: str) -> Optional[PaperAnalysis]:
    return await db.scalar(select(PaperAnalysis).where(PaperAnalysis.id == uuid.UUID(paper_id)))


async def delete_paper_analysis(db: AsyncSession, chat_id: str, paper_id: str) -> bool:
    """Hard-delete one paper analysis (cascading triples, tables, figures, references)."""
    result = await db.execute(
        delete(PaperAnalysis).where(
            PaperAnalysis.id == uuid.UUID(paper_id),
            PaperAnalysis.chat_id == uuid.UUID(chat_id),
        )
    )
    await db.commit()
    return (result.rowcount or 0) > 0


async def update_paper_analysis(
    db: AsyncSession,
    paper_id: str,
    **kwargs,
) -> None:
    """Update any fields on PaperAnalysis by keyword args."""
    await db.execute(
        update(PaperAnalysis).where(PaperAnalysis.id == uuid.UUID(paper_id)).values(**kwargs)
    )
    await db.commit()


async def set_analysis_status(
    db: AsyncSession,
    paper_id: str,
    status: str,
    error: str = "",
) -> None:
    await update_paper_analysis(
        db,
        paper_id,
        analysis_status=status,
        analysis_error=error,
    )


async def save_entities(db: AsyncSession, paper_id: str, entities: dict) -> None:
    await update_paper_analysis(db, paper_id, entities=entities)


async def save_summaries(db: AsyncSession, paper_id: str, summaries: dict) -> None:
    await update_paper_analysis(db, paper_id, summaries=summaries)


async def save_critic_output(
    db: AsyncSession,
    paper_id: str,
    refined_summary: str,
    quality_score: float,
    missing_entities: list,
    critic_validated: bool,
) -> None:
    await update_paper_analysis(
        db,
        paper_id,
        refined_summary=refined_summary,
        quality_score=quality_score,
        missing_entities=missing_entities,
        critic_validated=critic_validated,
    )


async def save_triples(db: AsyncSession, paper_id: str, chat_id: str, triples: list) -> None:
    """Idempotently save filtered+rejected triples to KnowledgeTriple and supported triples to PaperAnalysis.triples."""
    pid = uuid.UUID(paper_id)
    cid = uuid.UUID(chat_id)

    supported_triples = [t for t in triples if t.get("is_supported", True)]

    await db.execute(delete(KnowledgeTriple).where(KnowledgeTriple.paper_id == pid))
    await db.execute(
        update(PaperAnalysis).where(PaperAnalysis.id == pid).values(triples=supported_triples)
    )

    for t in triples:
        triple = KnowledgeTriple(
            paper_id=pid,
            chat_id=cid,
            subject=t.get("subject", ""),
            relation=t.get("relation", ""),
            object=t.get("object", ""),
            confidence=t.get("confidence", 1.0),
            faithfulness_score=t.get("faithfulness_score"),
            is_supported=t.get("is_supported", True),
            rejected_reason=t.get("rejected_reason"),
        )
        db.add(triple)
    await db.commit()


async def save_similar_papers(db: AsyncSession, paper_id: str, similar_papers: list) -> None:
    await update_paper_analysis(db, paper_id, similar_papers=similar_papers)


async def save_gaps(
    db: AsyncSession,
    paper_id: str,
    research_gaps: list,
    missing_edges: list,
    future_directions: list,
    novelty_score: float,
) -> None:
    await update_paper_analysis(
        db,
        paper_id,
        research_gaps=research_gaps,
        missing_edges=missing_edges,
        future_directions=future_directions,
        novelty_score=novelty_score,
    )


async def save_references_raw(db: AsyncSession, paper_id: str, references_raw: str) -> None:
    await update_paper_analysis(db, paper_id, references_raw=references_raw or "")


async def save_paper_tables(
    db: AsyncSession,
    paper_id: str,
    chat_id: str,
    tables: list,
) -> None:
    """Idempotently store extracted PDF tables for a paper."""
    pid = uuid.UUID(paper_id)
    cid = uuid.UUID(chat_id)
    await db.execute(delete(PaperTable).where(PaperTable.paper_id == pid))
    for tbl in tables:
        if isinstance(tbl, dict):
            page = int(tbl.get("page", 0))
            caption = str(tbl.get("caption") or "")
            rows = list(tbl.get("rows") or [])
            markdown = str(tbl.get("markdown") or "")
        else:
            page = int(getattr(tbl, "page", 0))
            caption = str(getattr(tbl, "caption", "") or "")
            rows = list(getattr(tbl, "rows", []) or [])
            markdown = str(getattr(tbl, "markdown", "") or "")
        db.add(
            PaperTable(
                paper_id=pid,
                chat_id=cid,
                page=page + 1 if page >= 0 else 1,
                caption=caption[:500],
                rows=rows,
                markdown=markdown,
            )
        )
    await db.commit()


async def get_paper_tables(db: AsyncSession, paper_id: str) -> List[PaperTable]:
    result = await db.execute(
        select(PaperTable)
        .where(PaperTable.paper_id == uuid.UUID(paper_id))
        .order_by(PaperTable.page.asc())
    )
    return list(result.scalars().all())


async def save_paper_figures(
    db: AsyncSession,
    paper_id: str,
    chat_id: str,
    figures: list,
) -> None:
    """Idempotently store extracted PDF figures/images for a paper."""
    pid = uuid.UUID(paper_id)
    cid = uuid.UUID(chat_id)
    await db.execute(delete(PaperFigure).where(PaperFigure.paper_id == pid))
    for fig in figures:
        if isinstance(fig, dict):
            page = int(fig.get("page", 0))
            caption = str(fig.get("caption") or "")
            width = int(fig.get("width") or 0)
            height = int(fig.get("height") or 0)
            image_path = str(fig.get("image_path") or "")
            ocr_text = str(fig.get("ocr_text") or "")
        else:
            page = int(getattr(fig, "page", 0))
            caption = str(getattr(fig, "caption", "") or "")
            width = int(getattr(fig, "width", 0) or 0)
            height = int(getattr(fig, "height", 0) or 0)
            image_path = str(getattr(fig, "image_path", "") or "")
            ocr_text = str(getattr(fig, "ocr_text", "") or "")
        db.add(
            PaperFigure(
                paper_id=pid,
                chat_id=cid,
                page=page + 1 if page >= 0 else 1,
                caption=caption[:500],
                width=width,
                height=height,
                image_path=image_path[:1000],
                ocr_text=ocr_text,
            )
        )
    await db.commit()


async def get_paper_figures(db: AsyncSession, paper_id: str) -> List[PaperFigure]:
    result = await db.execute(
        select(PaperFigure)
        .where(PaperFigure.paper_id == uuid.UUID(paper_id))
        .order_by(PaperFigure.page.asc())
    )
    return list(result.scalars().all())


async def save_paper_references(
    db: AsyncSession,
    paper_id: str,
    chat_id: str,
    references: list,
) -> None:
    """Idempotently store parsed/resolved bibliographic references for a paper."""
    pid = uuid.UUID(paper_id)
    cid = uuid.UUID(chat_id)
    await db.execute(delete(PaperReference).where(PaperReference.paper_id == pid))
    for i, ref in enumerate(references, 1):
        raw_linked = ref.get("linked_paper_id")
        linked_uuid = None
        if raw_linked:
            try:
                linked_uuid = uuid.UUID(str(raw_linked))
            except ValueError:
                linked_uuid = None
        year_val = ref.get("year")
        try:
            year_int = int(year_val) if year_val not in (None, "") else None
        except (TypeError, ValueError):
            year_int = None
        cites_val = ref.get("citation_count")
        try:
            cites_int = int(cites_val) if cites_val not in (None, "") else None
        except (TypeError, ValueError):
            cites_int = None
        db.add(
            PaperReference(
                paper_id=pid,
                chat_id=cid,
                ref_index=int(ref.get("ref_index") or i),
                raw_text=str(ref.get("raw_text") or "")[:2000],
                title=str(ref.get("title") or "")[:500],
                authors=list(ref.get("authors") or [])[:12],
                year=year_int,
                doi=str(ref.get("doi") or "")[:200],
                arxiv_id=str(ref.get("arxiv_id") or "")[:80],
                venue=str(ref.get("venue") or "")[:300],
                url=str(ref.get("url") or "")[:1000],
                external_id=str(ref.get("external_id") or "")[:200],
                resolved=bool(ref.get("resolved", False)),
                resolved_source=str(ref.get("resolved_source") or "")[:50],
                citation_count=cites_int,
                linked_paper_id=linked_uuid,
            )
        )
    await db.commit()


async def get_paper_references(db: AsyncSession, paper_id: str) -> List[PaperReference]:
    result = await db.execute(
        select(PaperReference)
        .where(PaperReference.paper_id == uuid.UUID(paper_id))
        .order_by(PaperReference.ref_index.asc())
    )
    return list(result.scalars().all())


async def get_chat_references(db: AsyncSession, chat_id: str) -> List[PaperReference]:
    result = await db.execute(
        select(PaperReference)
        .where(PaperReference.chat_id == uuid.UUID(chat_id))
        .order_by(PaperReference.paper_id.asc(), PaperReference.ref_index.asc())
    )
    return list(result.scalars().all())


# ── KnowledgeTriple ───────────────────────────────────────────────────────────
async def get_triples_for_chat(
    db: AsyncSession, chat_id: str, supported_only: bool = True
) -> List[KnowledgeTriple]:
    stmt = select(KnowledgeTriple).where(KnowledgeTriple.chat_id == uuid.UUID(chat_id))
    if supported_only:
        stmt = stmt.where(KnowledgeTriple.is_supported.is_(True))
    result = await db.execute(stmt)
    return list(result.scalars().all())


# ── PaperComparison ───────────────────────────────────────────────────────────
async def save_comparison(
    db: AsyncSession,
    chat_id: str,
    paper_ids: list,
    comparison_type: str,
    comparison_table: dict,
    ranking: list,
    evolution_trends: str,
    positioning: str,
    web_papers_used: list,
) -> PaperComparison:
    comp = PaperComparison(
        chat_id=uuid.UUID(chat_id),
        paper_ids=paper_ids,
        comparison_type=comparison_type,
        comparison_table=comparison_table,
        ranking=ranking,
        evolution_trends=evolution_trends,
        positioning=positioning,
        web_papers_used=web_papers_used,
    )
    db.add(comp)
    await db.commit()
    await db.refresh(comp)
    return comp


async def get_comparison(db: AsyncSession, chat_id: str) -> Optional[PaperComparison]:
    return await db.scalar(
        select(PaperComparison)
        .where(PaperComparison.chat_id == uuid.UUID(chat_id))
        .order_by(PaperComparison.created_at.desc())
    )


# ── LiteratureReview ──────────────────────────────────────────────────────────
async def save_literature_review(
    db: AsyncSession,
    chat_id: str,
    paper_ids: list,
    themes: list,
    review_text: str,
    research_gaps_summary: str,
    future_directions: str,
    overall_quality: float,
    cross_paper_gaps: Optional[list] = None,
    field_level_insight: str = "",
    cross_paper_novelty: float = 0.0,
    bibliography: Optional[list] = None,
) -> LiteratureReview:
    review = LiteratureReview(
        chat_id=uuid.UUID(chat_id),
        paper_ids=paper_ids,
        themes=themes,
        review_text=review_text,
        research_gaps_summary=research_gaps_summary,
        future_directions=future_directions,
        overall_quality=overall_quality,
        cross_paper_gaps=cross_paper_gaps or [],
        field_level_insight=field_level_insight,
        cross_paper_novelty=cross_paper_novelty,
        bibliography=bibliography or [],
    )
    db.add(review)
    await db.commit()
    await db.refresh(review)
    return review


async def get_literature_review(db: AsyncSession, chat_id: str) -> Optional[LiteratureReview]:
    return await db.scalar(
        select(LiteratureReview)
        .where(LiteratureReview.chat_id == uuid.UUID(chat_id))
        .order_by(LiteratureReview.created_at.desc())
    )


# ── SaveHallucination ──────────────────────────────────────────────────────────
async def save_hallucination(
    db: AsyncSession,
    paper_id: str,
    hallucination_score: float,
    faithfulness_score: float,
    hallucinated_sentences: list,
    summary_sentence_support: Optional[list] = None,
) -> None:
    fields: Dict[str, Any] = {
        "hallucination_score": hallucination_score,
        "faithfulness_score": faithfulness_score,
        "hallucinated_sentences": hallucinated_sentences,
    }
    if summary_sentence_support is not None:
        fields["summary_sentence_support"] = summary_sentence_support
    await update_paper_analysis(db, paper_id, **fields)


# ── GraphSnapshot ──────────────────────────────────────────────────────────────


async def save_snapshot(
    db: AsyncSession,
    chat_id: str,
    paper_id: str,
    paper_year: int,
    snapshot_order: int,
    node_count: int,
    edge_count: int,
    gap_count: int,
    gaps_closed: int,
    gaps_opened: int,
    closure_rate: float,
    velocity: float,
    node_delta: int,
    edge_delta: int,
    snapshot_data: dict,
) -> "GraphSnapshot":
    """
    Save a graph evolution snapshot to the database.
    Called by GraphEvolutionTracker.snapshot() after each paper is processed.
    """
    snap = GraphSnapshot(
        chat_id=uuid.UUID(chat_id),
        paper_id=uuid.UUID(paper_id),
        paper_year=paper_year,
        snapshot_order=snapshot_order,
        node_count=node_count,
        edge_count=edge_count,
        node_delta=node_delta,
        edge_delta=edge_delta,
        gap_count=gap_count,
        gaps_closed=gaps_closed,
        gaps_opened=gaps_opened,
        closure_rate=closure_rate,
        velocity=velocity,
        snapshot_data=snapshot_data,
    )
    db.add(snap)
    await db.commit()
    await db.refresh(snap)
    return snap


async def get_snapshots(
    db: AsyncSession,
    chat_id: str,
) -> List["GraphSnapshot"]:
    """
    Return all snapshots for a chat, ordered by snapshot_order ascending.
    Used by GraphEvolutionTracker to compute deltas and by the API endpoint.
    """
    result = await db.execute(
        select(GraphSnapshot)
        .where(GraphSnapshot.chat_id == uuid.UUID(chat_id))
        .order_by(GraphSnapshot.snapshot_order.asc())
    )
    return list(result.scalars().all())


async def get_latest_snapshot(
    db: AsyncSession,
    chat_id: str,
) -> Optional["GraphSnapshot"]:
    """
    Return the most recent snapshot for a chat.
    """
    return await db.scalar(
        select(GraphSnapshot)
        .where(GraphSnapshot.chat_id == uuid.UUID(chat_id))
        .order_by(GraphSnapshot.snapshot_order.desc())
    )


# ── AnalysisRun / AnalysisStageRun ───────────────────────────────────────────
async def create_analysis_run(
    db: AsyncSession,
    chat_id: str,
    llm_id: str,
) -> AnalysisRun:
    run = AnalysisRun(
        id=uuid.uuid4(),
        chat_id=uuid.UUID(chat_id),
        llm_id=llm_id,
        status="running",
        started_at=datetime.now(timezone.utc),
    )
    db.add(run)
    await db.commit()
    await db.refresh(run)
    return run


async def finish_analysis_run(
    db: AsyncSession,
    run_id: str,
    status: str,
    duration_ms: float,
    error: str = "",
) -> None:
    await db.execute(
        update(AnalysisRun)
        .where(AnalysisRun.id == uuid.UUID(run_id))
        .values(
            status=status,
            duration_ms=round(duration_ms, 2),
            error=error,
            finished_at=datetime.now(timezone.utc),
        )
    )
    await db.commit()


async def create_stage_run(
    db: AsyncSession,
    run_id: str,
    chat_id: str,
    stage: str,
    paper_id: Optional[str] = None,
) -> AnalysisStageRun:
    stage_run = AnalysisStageRun(
        id=uuid.uuid4(),
        run_id=uuid.UUID(run_id),
        chat_id=uuid.UUID(chat_id),
        paper_id=uuid.UUID(paper_id) if paper_id else None,
        stage=stage,
        status="running",
        started_at=datetime.now(timezone.utc),
    )
    db.add(stage_run)
    await db.commit()
    await db.refresh(stage_run)
    return stage_run


async def finish_stage_run(
    db: AsyncSession,
    stage_id: str,
    status: str,
    duration_ms: float,
    model_name: Optional[str] = None,
    input_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
    total_tokens: Optional[int] = None,
    error: Optional[str] = None,
) -> None:
    await db.execute(
        update(AnalysisStageRun)
        .where(AnalysisStageRun.id == uuid.UUID(stage_id))
        .values(
            status=status,
            duration_ms=round(duration_ms, 2),
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            error=error,
            finished_at=datetime.now(timezone.utc),
        )
    )
    await db.commit()


async def get_latest_analysis_run_with_stages(
    db: AsyncSession,
    chat_id: str,
) -> Optional[Dict[str, Any]]:
    run = await db.scalar(
        select(AnalysisRun)
        .where(AnalysisRun.chat_id == uuid.UUID(chat_id))
        .options(selectinload(AnalysisRun.stages))
        .order_by(AnalysisRun.started_at.desc())
    )
    if not run:
        return None
    stages_sorted = sorted(
        run.stages,
        key=lambda s: s.started_at or datetime.min.replace(tzinfo=timezone.utc),
    )
    return {
        "run_id": str(run.id),
        "status": run.status,
        "error": run.error or None,
        "llm_id": run.llm_id,
        "duration_ms": run.duration_ms,
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "stages": [
            {
                "stage": s.stage,
                "paper_id": str(s.paper_id) if s.paper_id else None,
                "status": s.status,
                "duration_ms": s.duration_ms,
                "model_name": s.model_name,
                "input_tokens": s.input_tokens,
                "output_tokens": s.output_tokens,
                "total_tokens": s.total_tokens,
                "error": s.error,
                "started_at": s.started_at.isoformat() if s.started_at else None,
                "finished_at": s.finished_at.isoformat() if s.finished_at else None,
            }
            for s in stages_sorted
        ],
    }
