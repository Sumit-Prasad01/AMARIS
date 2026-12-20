"""
graph_router.py — Knowledge graph & evolution API endpoints
GET /chats/{chat_id}/graph
GET /chats/{chat_id}/graph/evolution
GET /chats/{chat_id}/graph/persistent-gaps
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from neo4j.exceptions import ServiceUnavailable
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import get_current_user
from api.schemas import GraphEvolutionResponse, GraphResponse, PersistentGapsResponse
from src.research_intelligence_system.database.chat_repository import get_chat
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.database.paper_repository import (
    get_paper_analyses,
    get_snapshots,
)
from src.research_intelligence_system.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
)
from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService
from src.research_intelligence_system.pipeline.paper_processing_pipeline import (
    clean_display_filename,
)
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import chat_id_var

logger = get_logger(__name__)
router = APIRouter(prefix="/chats", tags=["graph"])


async def _get_owned_chat(db: AsyncSession, chat_id: str, user: dict):
    chat_id_var.set(chat_id)
    chat = await get_chat(db, chat_id, user["sub"])
    if not chat:
        raise HTTPException(404, "Chat not found.")
    return chat


async def _paper_name_map(db: AsyncSession, chat_id: str) -> Dict[str, str]:
    if db is None:
        return {}
    analyses = await get_paper_analyses(db, chat_id)
    return {str(a.id): clean_display_filename(a.filename) for a in analyses if a.filename}


def _fetch_graph_sync(
    chat_id: str,
    paper_id: Optional[str],
    min_confidence: Optional[float],
    limit: int,
    include_citations: bool = True,
) -> Dict:
    return Neo4jService().get_chat_graph(
        chat_id=chat_id,
        paper_id=paper_id,
        min_confidence=min_confidence,
        limit=limit,
        include_citations=include_citations,
    )


@router.get("/{chat_id}/graph", response_model=GraphResponse)
async def get_graph(
    chat_id: str,
    paper_id: Optional[str] = Query(default=None),
    min_confidence: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    limit: int = Query(default=300, ge=1, le=1000),
    include_citations: bool = Query(default=True),
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return chat-scoped Neo4j nodes and edges with optional provenance/confidence filters."""
    await _get_owned_chat(db, chat_id, user)
    if paper_id:
        try:
            uuid.UUID(paper_id)
        except ValueError:
            raise HTTPException(400, "Invalid paper_id.")

    try:
        data = await asyncio.to_thread(
            _fetch_graph_sync, chat_id, paper_id, min_confidence, limit, include_citations
        )
    except ServiceUnavailable as exc:
        logger.warning(f"[GRAPH API] Neo4j unavailable: {exc}")
        raise HTTPException(503, "Graph database is temporarily unavailable.")
    except Exception as exc:
        logger.error(f"[GRAPH API] failed for chat_id={chat_id}: {exc}")
        raise HTTPException(500, "Failed to query knowledge graph.")

    return GraphResponse(**data)


@router.get("/{chat_id}/graph/evolution", response_model=GraphEvolutionResponse)
async def get_graph_evolution(
    chat_id: str,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return the graph evolution curve and aggregate velocity stats from GraphSnapshot."""
    await _get_owned_chat(db, chat_id, user)
    snapshots = await get_snapshots(db, chat_id)
    paper_names = await _paper_name_map(db, chat_id)
    curve = GraphEvolutionTracker.get_evolution_curve(snapshots, paper_names=paper_names)
    velocity_stats = GraphEvolutionTracker.get_velocity_stats(snapshots)
    return GraphEvolutionResponse(
        curve=curve,
        velocity_stats=velocity_stats,
        snapshot_count=len(snapshots),
    )


@router.get("/{chat_id}/graph/persistent-gaps", response_model=PersistentGapsResponse)
async def get_persistent_gaps(
    chat_id: str,
    min_appearances: int = Query(default=2, ge=1, le=100),
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return research gaps that remain open across multiple snapshots."""
    await _get_owned_chat(db, chat_id, user)
    snapshots = await get_snapshots(db, chat_id)
    paper_names = await _paper_name_map(db, chat_id)
    gaps = GraphEvolutionTracker.get_persistent_gaps(
        snapshots,
        min_appearances=min_appearances,
        paper_names=paper_names,
    )
    return PersistentGapsResponse(
        gaps=gaps,
        snapshot_count=len(snapshots),
        min_appearances=min_appearances,
    )
