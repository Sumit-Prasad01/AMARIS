"""Backfill metadata.paper_id on legacy Qdrant points.

Scans the Qdrant collection for points lacking `metadata.paper_id`.
For each affected chat:
  - If PDF files exist on disk under artifacts/data/<chat_id>/ matching PaperAnalysis rows,
    deletes the legacy chat points and re-ingests with stable paper_id + page metadata.
  - Otherwise logs that the chat is legacy (re-upload recommended) and skips.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from collections import defaultdict
from typing import Dict, List

from qdrant_client.models import PointIdsList

from src.research_intelligence_system.constants import BASE_DIR, COLLECTION_NAME
from src.research_intelligence_system.database.database import AsyncSessionLocal
from src.research_intelligence_system.database.paper_repository import get_paper_analyses
from src.research_intelligence_system.pipeline.paper_processing_pipeline import (
    clean_display_filename,
    ingest_pdf,
)
from src.research_intelligence_system.rag.vector_store import _store
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)


def _scan_legacy_points() -> Dict[str, List[str]]:
    """Return {chat_id: [point_id, ...]} for points missing metadata.paper_id."""
    by_chat: Dict[str, List[str]] = defaultdict(list)
    offset = None
    while True:
        points, offset = _store.client.scroll(
            collection_name=COLLECTION_NAME,
            limit=500,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            break
        for pt in points:
            meta = (pt.payload or {}).get("metadata") or {}
            if not meta.get("paper_id"):
                cid = str(meta.get("chat_id") or "")
                by_chat[cid].append(str(pt.id))
        if offset is None:
            break
    return dict(by_chat)


async def backfill(dry_run: bool = False) -> None:
    legacy = _scan_legacy_points()
    if not legacy:
        print("No legacy Qdrant points missing metadata.paper_id.")
        return

    print(
        f"Found {sum(len(v) for v in legacy.values())} legacy points across {len(legacy)} chat(s)."
    )
    for chat_id, point_ids in legacy.items():
        if not chat_id:
            logger.warning(f"[BACKFILL] skipping {len(point_ids)} points without chat_id")
            continue

        async with AsyncSessionLocal() as db:
            analyses = await get_paper_analyses(db, chat_id)

        chat_dir = os.path.join(BASE_DIR, chat_id)
        resolvable = [a for a in analyses if os.path.isfile(os.path.join(chat_dir, a.filename))]
        if not resolvable:
            msg = f"Legacy chat {chat_id} ({len(point_ids)} points): PDFs missing on disk; re-upload recommended."
            logger.warning(f"[BACKFILL] {msg}")
            print(f"[SKIP] {msg}")
            continue

        if dry_run:
            print(
                f"[DRY-RUN] Would re-ingest {len(resolvable)} PDF(s) for chat {chat_id} and remove {len(point_ids)} legacy points."
            )
            continue

        _store.client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=PointIdsList(points=point_ids),
        )
        for paper in resolvable:
            pdf_path = os.path.join(chat_dir, paper.filename)
            await ingest_pdf(
                chat_id=chat_id,
                pdf_path=pdf_path,
                db=None,
                paper_id=str(paper.id),
                source_filename=clean_display_filename(paper.filename),
            )
            print(f"[BACKFILLED] chat={chat_id} paper={paper.id} file={paper.filename}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill metadata.paper_id in Qdrant")
    parser.add_argument("--dry-run", action="store_true", help="Report without modifying Qdrant")
    args = parser.parse_args()
    asyncio.run(backfill(dry_run=args.dry_run))


if __name__ == "__main__":
    main()
