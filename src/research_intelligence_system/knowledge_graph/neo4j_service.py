"""
neo4j_service.py — Neo4j driver wrapper
Handles: connect, create nodes/edges, query subgraph, detect missing edges
Thread-safe singleton connection
"""

from __future__ import annotations

import asyncio
import re
import threading
from typing import Any, Dict, List, Optional

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import ServiceUnavailable

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_ALLOWED_NODE_LABELS = frozenset(
    {"Model", "Dataset", "Task", "Metric", "Method", "Paper", "ExternalPaper"}
)
_CYPHER_IDENT_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def sanitize_cypher_relation(relation: str) -> str:
    """Validate/sanitize a relationship type to a strict uppercase Cypher identifier."""
    cleaned = (relation or "").strip().upper().replace(" ", "_").replace("-", "_")
    cleaned = "".join(c for c in cleaned if c.isalnum() or c == "_")
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or not _CYPHER_IDENT_RE.match(cleaned):
        return "RELATED_TO"
    return cleaned


def validate_node_label(label: str) -> str:
    """Ensure node label belongs to the fixed graph schema allowlist."""
    if label not in _ALLOWED_NODE_LABELS:
        raise ValueError(f"Unsupported graph node label: {label!r}")
    return label


# ── Singleton driver ──────────────────────────────────────────────────────────
class _Neo4jDriver:
    _instance: Optional[Driver] = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> Driver:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    logger.info("Connecting to Neo4j …")
                    cls._instance = GraphDatabase.driver(
                        settings.NEO4J_URI,
                        auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
                        max_connection_pool_size=10,
                    )
                    cls._instance.verify_connectivity()
                    logger.info("Neo4j connected.")
        return cls._instance

    @classmethod
    def close(cls):
        with cls._lock:
            if cls._instance:
                cls._instance.close()
                cls._instance = None


# ── Neo4j Service ─────────────────────────────────────────────────────────────
class Neo4jService:
    """
    All graph operations for the research system.
    Uses chat_id as graph namespace — each chat has its own subgraph.
    """

    def __init__(self):
        self.driver = _Neo4jDriver.get()

    def close(self):
        pass  # driver is singleton — don't close

    def _run(self, query: str, **params) -> List[Dict]:
        """Execute a Cypher query and return results as list of dicts."""
        try:
            with self.driver.session() as session:
                result = session.run(query, **params)
                return [dict(record) for record in result]
        except ServiceUnavailable as e:
            logger.error(f"[NEO4J] service unavailable: {e}")
            raise
        except Exception as e:
            logger.error(f"[NEO4J] query failed: {e}")
            raise

    # ── Node creation ─────────────────────────────────────────────────────────
    def create_paper_node(self, chat_id: str, paper_id: str, filename: str) -> None:
        self._run(
            """
            MERGE (p:Paper {paper_id: $paper_id})
            SET p.chat_id  = $chat_id,
                p.filename = $filename
            """,
            paper_id=paper_id,
            chat_id=chat_id,
            filename=filename,
        )

    def create_entity_nodes(self, chat_id: str, paper_id: str, entities: Dict[str, Any]) -> None:
        """Create nodes for all entity types in one transaction."""
        type_map = {
            "models": "Model",
            "datasets": "Dataset",
            "tasks": "Task",
            "metrics": "Metric",
            "methods": "Method",
        }
        with self.driver.session() as session:
            with session.begin_transaction() as tx:
                for entity_type, label in type_map.items():
                    for name in entities.get(entity_type, [])[:20]:
                        if not name or len(str(name)) < 2:
                            continue
                        tx.run(
                            f"""
                            MERGE (n:{label} {{name: $name, chat_id: $chat_id}})
                            SET n.paper_id = $paper_id
                            """,
                            name=str(name),
                            chat_id=chat_id,
                            paper_id=paper_id,
                        )
                tx.commit()
        logger.debug(f"[NEO4J] entity nodes created for paper_id={paper_id}")

    # ── Edge creation ─────────────────────────────────────────────────────────
    def create_triples_batch(
        self,
        chat_id: str,
        paper_id: str,
        triples: List[Dict],
    ) -> None:
        """Batch create triples in one transaction."""
        with self.driver.session() as session:
            with session.begin_transaction() as tx:
                for t in triples:
                    subject = str(t.get("subject", "")).strip()
                    relation = sanitize_cypher_relation(str(t.get("relation", "RELATED_TO")))
                    obj = str(t.get("object", "")).strip()
                    confidence = float(t.get("confidence", 1.0))
                    raw_faith = t.get("faithfulness_score")
                    faithfulness_score = float(raw_faith) if raw_faith is not None else None

                    if not subject or not obj:
                        continue

                    try:
                        tx.run(
                            f"""
                            MERGE (s {{name: $subject, chat_id: $chat_id}})
                            MERGE (o {{name: $obj,     chat_id: $chat_id}})
                            MERGE (s)-[r:{relation}]->(o)
                            SET r.confidence = $confidence,
                                r.paper_id   = $paper_id,
                                r.faithfulness_score = $faithfulness_score
                            """,
                            subject=subject,
                            obj=obj,
                            chat_id=chat_id,
                            confidence=confidence,
                            paper_id=paper_id,
                            faithfulness_score=faithfulness_score,
                        )
                    except Exception as e:
                        logger.warning(f"[NEO4J] batch triple failed: {e}")
                        continue
                tx.commit()
        logger.info(f"[NEO4J] {len(triples)} triples stored paper_id={paper_id}")

    def create_citation_edges(
        self,
        chat_id: str,
        paper_id: str,
        references: List[Dict[str, Any]],
    ) -> int:
        """Idempotently store (:Paper)-[:CITES]->(:Paper|:ExternalPaper) edges."""
        if not references:
            return 0
        created = 0
        with self.driver.session() as session:
            with session.begin_transaction() as tx:
                tx.run(
                    "MATCH (p:Paper {paper_id: $paper_id})-[r:CITES]->() DELETE r",
                    paper_id=str(paper_id),
                )
                for ref in references:
                    linked_pid = str(ref.get("linked_paper_id") or "").strip()
                    doi = str(ref.get("doi") or "").strip()
                    arxiv_id = str(ref.get("arxiv_id") or "").strip()
                    title = str(ref.get("title") or "").strip()[:300]
                    if not linked_pid and not title and not doi and not arxiv_id:
                        continue
                    resolved = bool(ref.get("resolved", False))
                    if linked_pid and linked_pid != str(paper_id):
                        tx.run(
                            """
                            MATCH (src:Paper {paper_id: $paper_id})
                            MERGE (dst:Paper {paper_id: $linked_pid})
                            SET dst.chat_id = $chat_id
                            MERGE (src)-[r:CITES]->(dst)
                            SET r.paper_id = $paper_id,
                                r.confidence = 1.0,
                                r.doi = $doi,
                                r.arxiv_id = $arxiv_id,
                                r.resolved = $resolved
                            """,
                            paper_id=str(paper_id),
                            linked_pid=linked_pid,
                            chat_id=str(chat_id),
                            doi=doi,
                            arxiv_id=arxiv_id,
                            resolved=resolved,
                        )
                        created += 1
                    else:
                        ext_id = (
                            str(ref.get("external_id") or "").strip()
                            or doi
                            or arxiv_id
                            or title.lower()[:80]
                        )
                        year_val = ref.get("year")
                        try:
                            year_int = int(year_val) if year_val not in (None, "") else None
                        except (TypeError, ValueError):
                            year_int = None
                        tx.run(
                            """
                            MATCH (src:Paper {paper_id: $paper_id})
                            MERGE (ext:ExternalPaper {external_id: $ext_id, chat_id: $chat_id})
                            SET ext.name = $title,
                                ext.title = $title,
                                ext.year = $year,
                                ext.doi = $doi,
                                ext.arxiv_id = $arxiv_id,
                                ext.url = $url,
                                ext.resolved = $resolved,
                                ext.resolved_source = $resolved_source,
                                ext.paper_id = $paper_id
                            MERGE (src)-[r:CITES]->(ext)
                            SET r.paper_id = $paper_id,
                                r.confidence = $confidence,
                                r.resolved = $resolved
                            """,
                            paper_id=str(paper_id),
                            chat_id=str(chat_id),
                            ext_id=ext_id,
                            title=title or ext_id,
                            year=year_int,
                            doi=doi,
                            arxiv_id=arxiv_id,
                            url=str(ref.get("url") or "")[:500],
                            resolved=resolved,
                            resolved_source=str(ref.get("resolved_source") or ""),
                            confidence=1.0 if resolved else 0.6,
                        )
                        created += 1
                tx.commit()
        logger.info(f"[NEO4J] {created} citation edges stored paper_id={paper_id}")
        return created

    # ── Query: subgraph for RAG ───────────────────────────────────────────────
    def get_subgraph(self, chat_id: str, entities: List[str], depth: int = 2) -> List[Dict]:
        """
        Get subgraph around given entity names.
        Used in GraphRAG to add structural context to retrieval.
        """
        if not entities:
            return []

        result = self._run(
            """
            MATCH (n {chat_id: $chat_id})
            WHERE n.name IN $entities
            MATCH path = (n)-[r*1..2]-(m {chat_id: $chat_id})
            RETURN
                n.name     AS source,
                type(r[-1]) AS relation,
                m.name     AS target,
                r[-1].confidence AS confidence
            LIMIT 50
            """,
            chat_id=chat_id,
            entities=entities,
        )
        return result

    def get_subgraph_text(self, chat_id: str, entities: List[str]) -> str:
        """Convert subgraph to natural language for LLM context."""
        triples = self.get_subgraph(chat_id, entities)
        if not triples:
            return ""

        lines = [
            f"{t['source']} {t['relation'].replace('_', ' ').lower()} {t['target']}"
            for t in triples
            if t.get("source") and t.get("target")
        ]
        return "\n".join(lines[:30])

    def get_chat_graph(
        self,
        chat_id: str,
        paper_id: Optional[str] = None,
        min_confidence: Optional[float] = None,
        limit: int = 300,
        include_citations: bool = True,
    ) -> Dict[str, Any]:
        """Return chat-scoped nodes and edges with optional paper/confidence/citation filters."""
        safe_limit = max(1, min(int(limit), 1000))
        node_where = ["n.chat_id = $chat_id"]
        edge_where = ["s.chat_id = $chat_id", "o.chat_id = $chat_id"]
        params: Dict[str, Any] = {"chat_id": str(chat_id), "limit": safe_limit}

        if not include_citations:
            node_where.append("NOT 'ExternalPaper' IN labels(n)")
            edge_where.append("type(r) <> 'CITES'")
        if paper_id:
            params["paper_id"] = str(paper_id)
            node_where.append("n.paper_id = $paper_id")
            edge_where.append("(r.paper_id = $paper_id OR s.paper_id = $paper_id)")
        if min_confidence is not None:
            params["min_confidence"] = float(min_confidence)
            edge_where.append("coalesce(r.confidence, 1.0) >= $min_confidence")

        node_filter_sql = " AND ".join(node_where)
        edge_filter_sql = " AND ".join(edge_where)

        count_rows = self._run(
            f"MATCH (n) WHERE {node_filter_sql} RETURN count(n) AS total",
            **params,
        )
        total_nodes = int(count_rows[0]["total"]) if count_rows else 0
        if total_nodes == 0:
            return {
                "nodes": [],
                "edges": [],
                "total_nodes": 0,
                "total_edges": 0,
                "truncated": False,
                "limit": safe_limit,
            }

        node_rows = self._run(
            f"""
            MATCH (n)
            WHERE {node_filter_sql}
            RETURN
                elementId(n) AS id,
                coalesce(n.name, n.filename, n.paper_id, 'Unknown') AS name,
                labels(n) AS labels,
                n.paper_id AS paper_id,
                n.filename AS filename
            ORDER BY CASE WHEN 'Paper' IN labels(n) THEN 0 ELSE 1 END, name ASC
            LIMIT $limit
            """,
            **params,
        )

        nodes: List[Dict[str, Any]] = []
        allowed_ids: List[str] = []
        for row in node_rows:
            labels = row.get("labels") or []
            node_type = next((lbl for lbl in labels if lbl in _ALLOWED_NODE_LABELS), "Entity")
            nid = str(row["id"])
            allowed_ids.append(nid)
            nodes.append(
                {
                    "id": nid,
                    "name": str(row.get("name") or "Unknown"),
                    "type": node_type,
                    "paper_id": str(row["paper_id"]) if row.get("paper_id") else None,
                    "filename": str(row["filename"]) if row.get("filename") else None,
                }
            )

        edge_cap = min(safe_limit * 4, 2500)
        edge_params = {**params, "node_ids": allowed_ids, "edge_limit": edge_cap}
        edge_count_rows = self._run(
            f"""
            MATCH (s)-[r]->(o)
            WHERE {edge_filter_sql}
              AND elementId(s) IN $node_ids
              AND elementId(o) IN $node_ids
            RETURN count(r) AS total
            """,
            **edge_params,
        )
        total_edges = int(edge_count_rows[0]["total"]) if edge_count_rows else 0

        edge_rows = self._run(
            f"""
            MATCH (s)-[r]->(o)
            WHERE {edge_filter_sql}
              AND elementId(s) IN $node_ids
              AND elementId(o) IN $node_ids
            RETURN
                elementId(s) AS source,
                elementId(o) AS target,
                type(r) AS relation,
                r.paper_id AS paper_id,
                coalesce(r.confidence, 1.0) AS confidence,
                r.faithfulness_score AS faithfulness_score
            ORDER BY confidence DESC
            LIMIT $edge_limit
            """,
            **edge_params,
        )

        edges: List[Dict[str, Any]] = []
        for row in edge_rows:
            raw_conf = row.get("confidence")
            raw_faith = row.get("faithfulness_score")
            edges.append(
                {
                    "source": str(row["source"]),
                    "target": str(row["target"]),
                    "relation": str(row.get("relation") or "RELATED_TO"),
                    "paper_id": str(row["paper_id"]) if row.get("paper_id") else None,
                    "confidence": float(raw_conf) if raw_conf is not None else 1.0,
                    "faithfulness_score": float(raw_faith) if raw_faith is not None else None,
                }
            )

        return {
            "nodes": nodes,
            "edges": edges,
            "total_nodes": total_nodes,
            "total_edges": total_edges,
            "truncated": total_nodes > len(nodes) or total_edges > len(edges),
            "limit": safe_limit,
        }

    # ── Query: gap detection ──────────────────────────────────────────────────
    def get_nodes_by_type(self, chat_id: str, label: str) -> List[str]:
        """Get all node names of a given type for this chat."""
        try:
            safe_label = validate_node_label(label)
            results = self._run(
                f"MATCH (n:{safe_label} {{chat_id: $chat_id}}) RETURN n.name AS name",
                chat_id=chat_id,
            )
            return [r["name"] for r in results if r.get("name")]
        except Exception as e:
            logger.warning(f"[NEO4J] get_nodes_by_type failed ({label}): {e}")
            return []

    def get_edges_by_type(self, chat_id: str, relation: str) -> List[Dict]:
        try:
            safe_rel = sanitize_cypher_relation(relation)
            results = self._run(
                f"""
                MATCH (s {{chat_id: $chat_id}})-[r:{safe_rel}]->(o {{chat_id: $chat_id}})
                RETURN s.name AS model, o.name AS dataset, o.name AS task
                """,
                chat_id=chat_id,
            )
            return results
        except Exception as e:
            logger.warning(f"[NEO4J] get_edges_by_type failed ({relation}): {e}")
            return []

    # ── Delete ────────────────────────────────────────────────────────────────
    def delete_chat_graph(self, chat_id: str) -> None:
        """Delete all nodes and edges for a chat — called on chat delete."""
        try:
            self._run(
                "MATCH (n {chat_id: $chat_id}) DETACH DELETE n",
                chat_id=chat_id,
            )
            logger.info(f"[NEO4J] deleted graph for chat_id={chat_id}")
        except Exception as e:
            logger.warning(f"[NEO4J] delete failed for chat_id={chat_id}: {e}")

    def delete_paper_graph(self, paper_id: str) -> None:
        """Delete a single paper's node, edges, and orphaned entity nodes."""
        try:
            self._run(
                "MATCH ()-[r {paper_id: $paper_id}]->() DELETE r",
                paper_id=str(paper_id),
            )
            self._run(
                "MATCH (p:Paper {paper_id: $paper_id}) DETACH DELETE p",
                paper_id=str(paper_id),
            )
            self._run(
                "MATCH (n:ExternalPaper {paper_id: $paper_id}) WHERE NOT (n)--() DELETE n",
                paper_id=str(paper_id),
            )
            self._run(
                "MATCH (n {paper_id: $paper_id}) WHERE NOT n:Paper AND NOT (n)--() DELETE n",
                paper_id=str(paper_id),
            )
            logger.info(f"[NEO4J] deleted graph for paper_id={paper_id}")
        except Exception as e:
            logger.warning(f"[NEO4J] delete paper failed for paper_id={paper_id}: {e}")

    def list_chat_ids(self) -> List[str]:
        """List all distinct chat_id namespaces currently stored in Neo4j."""
        results = self._run(
            "MATCH (n) WHERE n.chat_id IS NOT NULL RETURN DISTINCT n.chat_id AS chat_id"
        )
        return [str(r["chat_id"]) for r in results if r.get("chat_id")]

    # ── Health check ──────────────────────────────────────────────────────────
    def health_check(self) -> bool:
        try:
            self._run("RETURN 1")
            return True
        except Exception as e:
            logger.warning(f"Neo4j health check failed: {e}")
            return False


async def check_neo4j_health(timeout_s: float = 2.0) -> bool:
    try:
        loop = asyncio.get_running_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(None, lambda: Neo4jService().health_check()),
            timeout=timeout_s,
        )
    except Exception as e:
        logger.warning(f"Neo4j health check failed: {e}")
        return False
