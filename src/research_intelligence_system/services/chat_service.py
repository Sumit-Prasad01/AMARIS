from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Dict, List

from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.constants import MAX_HISTORY, MAX_Q_CHARS
from src.research_intelligence_system.core.qa_system import (
    _fix_formatting,
    invalidate_qa_cache,
    run_qa_system,
    sanitize_citations,
    stream_qa_with_sources,
)
from src.research_intelligence_system.database.chat_repository import (
    get_chat_messages,
    save_message,
)
from src.research_intelligence_system.services.redis_service import (
    clear_memory,
    get_memory,
    push_message,
)
from src.research_intelligence_system.rag.vector_store import async_delete_by_chat

from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)


def _build_history(messages: List[dict]) -> str:
    """Keep last 3 QA pairs — trim long answers to avoid token bloat."""
    recent = messages[-MAX_HISTORY:]
    parts = []
    for m in recent:
        content = m["content"].strip()
        if not content:
            continue
        role = m["role"].upper()
        # trim long assistant answers — full answer is in Postgres, not needed here
        if role == "ASSISTANT" and len(content) > 300:
            content = content[:300] + "…"
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def _build_query(history: str, query: str) -> str:
    """Build query with conversation history for reference resolution."""
    query = query.strip()[:MAX_Q_CHARS]
    if not history:
        return query
    return (
        f"Previous conversation:\n{history}\n\n"
        f"Current question: {query}\n\n"
        "Answer the current question using the paper context below. "
        "If the question refers to something from the conversation "
        "(e.g. 'it', 'that method', 'the model mentioned'), "
        "resolve the reference from the conversation history above."
    )


async def process_chat(
    chat_id: str,
    user_message: str,
    llm_id: str,
    allow_search: bool,
    db: AsyncSession,
) -> Dict:
    memory = await get_memory(chat_id)
    history = _build_history(memory)
    query = _build_query(history, user_message)

    logger.info(f"[CHAT] chat_id={chat_id} query={user_message!r}")

    await asyncio.gather(
        push_message(chat_id, "user", user_message),
        save_message(db, chat_id, "user", user_message),
    )

    try:
        result = await run_qa_system(
            query=query,
            chat_id=chat_id,
            llm_id=llm_id,
            allow_search=allow_search,
        )
    except Exception:
        logger.exception("[CHAT] QA failed")
        result = {
            "answer": "Something went wrong.",
            "source": "error",
            "confidence": 0.0,
            "sources": [],
        }

    answer = result.get("answer", "")
    sources = result.get("sources") or []

    # save assistant reply to Redis + Postgres concurrently
    await asyncio.gather(
        push_message(chat_id, "assistant", answer),
        save_message(
            db,
            chat_id,
            "assistant",
            answer,
            source=result.get("source", ""),
            confidence=str(result.get("confidence", "")),
            sources=sources,
        ),
    )
    return result


async def stream_chat_events(
    chat_id: str,
    user_message: str,
    llm_id: str,
    allow_search: bool,
    db: AsyncSession,
) -> AsyncIterator[str | Dict[str, Any]]:
    """Stream text tokens, then yield a structured `sources` payload before finishing."""
    memory = await get_memory(chat_id)
    history = _build_history(memory)
    query = _build_query(history, user_message)

    await asyncio.gather(
        push_message(chat_id, "user", user_message),
        save_message(db, chat_id, "user", user_message),
    )

    full = ""
    sources: List[Dict[str, Any]] = []
    try:
        async for item in stream_qa_with_sources(
            query=query,
            chat_id=chat_id,
            llm_id=llm_id,
            allow_search=allow_search,
        ):
            if isinstance(item, dict) and item.get("type") == "sources":
                sources = list(item.get("sources") or [])
            elif isinstance(item, str) and item:
                full += item
                yield item
    except Exception:
        logger.exception("[CHAT STREAM] failed")
        yield "Something went wrong."

    if full:
        full = sanitize_citations(_fix_formatting(full), len(sources))
        await asyncio.gather(
            push_message(chat_id, "assistant", full),
            save_message(db, chat_id, "assistant", full, source="stream", sources=sources),
        )
    yield {"type": "sources", "sources": sources, "answer": full}


async def stream_chat(
    chat_id: str,
    user_message: str,
    llm_id: str,
    allow_search: bool,
    db: AsyncSession,
) -> AsyncIterator[str]:
    async for item in stream_chat_events(
        chat_id=chat_id,
        user_message=user_message,
        llm_id=llm_id,
        allow_search=allow_search,
        db=db,
    ):
        if isinstance(item, str):
            yield item


async def load_chat_history(chat_id: str, db: AsyncSession) -> List[dict]:
    msgs = await get_chat_messages(db, chat_id)
    return [
        {
            "role": m.role,
            "content": m.content,
            "source": m.source,
            "confidence": m.confidence,
            "sources": getattr(m, "sources", None) or [],
        }
        for m in msgs
    ]


async def delete_chat_session(chat_id: str) -> None:
    import os
    import shutil
    from src.research_intelligence_system.knowledge_graph.graph_builder import GraphBuilder

    async def _safe_delete_graph() -> None:
        try:
            await GraphBuilder().delete_chat_graph(chat_id)
        except Exception as e:
            logger.warning(f"[CHAT DELETE] Neo4j cleanup skipped/failed for chat_id={chat_id}: {e}")

    await asyncio.gather(
        clear_memory(chat_id),
        asyncio.to_thread(invalidate_qa_cache, chat_id),
        async_delete_by_chat(chat_id),  # delete from Qdrant
        _safe_delete_graph(),  # delete from Neo4j (non-fatal)
    )
    # delete PDF files from disk without blocking the event loop
    chat_dir = os.path.join("artifacts/data", chat_id)
    if os.path.exists(chat_dir):
        await asyncio.to_thread(shutil.rmtree, chat_dir)
