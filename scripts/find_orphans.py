"""List (and optionally delete) Neo4j chat namespaces whose PostgreSQL chat is missing or soft-deleted."""

from __future__ import annotations

import argparse
import asyncio
from typing import List

from sqlalchemy import select

from src.research_intelligence_system.database.database import AsyncSessionLocal
from src.research_intelligence_system.database.models import Chat
from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService


async def find_orphan_chats(delete_orphans: bool = False) -> List[str]:
    neo4j = Neo4jService()
    graph_chats = set(neo4j.list_chat_ids())
    if not graph_chats:
        print("No chat namespaces found in Neo4j.")
        return []

    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Chat.id).where(Chat.is_deleted.is_(False)))
        active_chats = {str(row[0]) for row in result.all()}

    orphans = sorted(graph_chats - active_chats)
    if not orphans:
        print("No orphaned Neo4j chat namespaces found.")
        return []

    print(f"Found {len(orphans)} orphaned Neo4j chat namespace(s):")
    for cid in orphans:
        print(f"  - {cid}")
        if delete_orphans:
            neo4j.delete_chat_graph(cid)
            print(f"    deleted {cid}")
    return orphans


def main() -> None:
    parser = argparse.ArgumentParser(description="Find orphaned Neo4j chat graphs")
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete orphaned chat graphs from Neo4j",
    )
    args = parser.parse_args()
    asyncio.run(find_orphan_chats(delete_orphans=args.delete))


if __name__ == "__main__":
    main()
