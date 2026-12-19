"""Integration test verifying Neo4j graph queries and Pydantic response schemas."""

from __future__ import annotations

import uuid

import pytest

from api.schemas import GraphResponse
from src.research_intelligence_system.knowledge_graph.graph_builder import GraphBuilder
from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService


@pytest.mark.integration
@pytest.mark.asyncio
async def test_neo4j_seeded_graph_filters_and_empty_handling() -> None:
    chat_id = f"it-p8-{uuid.uuid4()}"
    empty_chat_id = f"it-p8-empty-{uuid.uuid4()}"
    paper_1 = str(uuid.uuid4())
    paper_2 = str(uuid.uuid4())
    neo4j = Neo4jService()
    builder = GraphBuilder()

    try:
        # Empty graph check
        empty_res = GraphResponse(**neo4j.get_chat_graph(empty_chat_id))
        assert empty_res.nodes == []
        assert empty_res.edges == []
        assert empty_res.total_nodes == 0
        assert empty_res.truncated is False

        # Seed two papers with confidence + faithfulness scores
        await builder.build(
            chat_id=chat_id,
            paper_id=paper_1,
            filename="paper_one.pdf",
            entities={
                "models": ["SparseSciBERT"],
                "datasets": ["SciFact"],
                "metrics": ["F1"],
                "methods": [],
                "tasks": [],
            },
            triples=[
                {
                    "subject": "SparseSciBERT",
                    "relation": "EVALUATED_ON",
                    "object": "SciFact",
                    "confidence": 0.95,
                    "faithfulness_score": 0.9,
                }
            ],
        )
        await builder.build(
            chat_id=chat_id,
            paper_id=paper_2,
            filename="paper_two.pdf",
            entities={
                "models": ["GraphFormer"],
                "datasets": ["OGBN-Arxiv"],
                "metrics": ["Accuracy"],
                "methods": [],
                "tasks": [],
            },
            triples=[
                {
                    "subject": "GraphFormer",
                    "relation": "EVALUATED_ON",
                    "object": "OGBN-Arxiv",
                    "confidence": 0.45,
                    "faithfulness_score": 0.6,
                }
            ],
        )

        full = GraphResponse(**neo4j.get_chat_graph(chat_id, limit=50))
        assert full.total_nodes >= 4
        assert any(n.type == "Paper" and n.paper_id == paper_1 for n in full.nodes)
        assert any(
            e.relation == "EVALUATED_ON" and e.faithfulness_score == pytest.approx(0.9)
            for e in full.edges
        )

        # Confidence filter drops low-confidence triple edge
        high_conf = GraphResponse(**neo4j.get_chat_graph(chat_id, min_confidence=0.8, limit=50))
        assert all((e.confidence or 0.0) >= 0.8 for e in high_conf.edges)

        # Paper filter isolates paper_1
        p1_only = GraphResponse(**neo4j.get_chat_graph(chat_id, paper_id=paper_1, limit=50))
        assert p1_only.nodes
        assert all(n.paper_id == paper_1 for n in p1_only.nodes)
    finally:
        await builder.delete_chat_graph(chat_id)
        await builder.delete_chat_graph(empty_chat_id)
