"""Retrieval ablation runner comparing dense, BM25, hybrid RRF, rerank, and graph context."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    build_provenance_metadata,
    format_markdown_table,
    mean,
    mrr,
    ndcg_at_k,
    recall_at_k,
)
from src.research_intelligence_system.constants import (
    DENSE_FETCH_K,
    FINAL_TOP_K,
    HF_MODEL_NAME,
    MODEL_NAME,
)
from src.research_intelligence_system.rag.retriever import _rrf_fuse
from tests.fakes import FakeCrossEncoder, FakeEmbeddings


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _get_embedder(mode: str):
    if mode == "fake":
        return FakeEmbeddings(), "FakeEmbeddings(384d)"
    from src.research_intelligence_system.rag.vector_store import _store

    return _store.embeddings, HF_MODEL_NAME


def _get_reranker(mode: str):
    if mode == "fake":
        return FakeCrossEncoder(), "FakeCrossEncoder(overlap)"
    from src.research_intelligence_system.rag.reranker import _Reranker

    return _Reranker.get(), MODEL_NAME


async def run_retrieval_eval(
    mode: str = "fake",
    limit: Optional[int] = None,
    top_k: int = FINAL_TOP_K,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run retrieval ablations across 5 strategies and compute Recall@k, MRR, nDCG@k."""
    papers = load_jsonl("papers.jsonl")
    questions = load_jsonl("qa_benchmark.jsonl", limit=limit)

    embedder, embedder_name = _get_embedder(mode)
    reranker, reranker_name = _get_reranker(mode)

    docs: List[Document] = []
    graph_triples_by_paper: Dict[str, List[Dict[str, str]]] = {}
    for p in papers:
        pid = p["paper_id"]
        graph_triples_by_paper[pid] = p.get("graph_triples", [])
        for ch in p["chunks"]:
            docs.append(
                Document(
                    page_content=ch["text"],
                    metadata={
                        "chunk_id": ch["chunk_id"],
                        "paper_id": pid,
                        "page": ch["page"],
                        "section": ch["section"],
                        "title": p["title"],
                    },
                )
            )

    doc_texts = [d.page_content for d in docs]
    doc_vecs = embedder.embed_documents(doc_texts)
    tokenized_corpus = [txt.lower().split() for txt in doc_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    strategies = (
        "dense",
        "bm25",
        "hybrid_rrf",
        "hybrid_rerank",
        "hybrid_rerank_graph",
    )
    per_strategy: Dict[str, Dict[str, List[float]]] = {
        s: {"recall": [], "mrr": [], "ndcg": [], "page_recall": [], "latency_ms": []}
        for s in strategies
    }

    for q in questions:
        query = q["question"]
        rel_chunks = set(q["relevant_chunk_ids"])
        rel_pages = {str(pg) for pg in q["relevant_pages"]}
        q_vec = embedder.embed_query(query)
        q_toks = query.lower().split()

        t_dense0 = time.perf_counter()
        dense_scored = sorted(
            [(docs[i], _cosine(q_vec, doc_vecs[i])) for i in range(len(docs))],
            key=lambda x: x[1],
            reverse=True,
        )[:DENSE_FETCH_K]
        dense_ms = (time.perf_counter() - t_dense0) * 1000.0

        t_bm250 = time.perf_counter()
        bm25_scores = bm25.get_scores(q_toks)
        bm25_idx = sorted(range(len(docs)), key=lambda i: bm25_scores[i], reverse=True)[
            :DENSE_FETCH_K
        ]
        bm25_docs = [docs[i] for i in bm25_idx]
        bm25_ms = (time.perf_counter() - t_bm250) * 1000.0

        t_rrf0 = time.perf_counter()
        fused = _rrf_fuse(dense_scored, bm25_docs)
        rrf_ms = dense_ms + bm25_ms + (time.perf_counter() - t_rrf0) * 1000.0

        t_rerank0 = time.perf_counter()
        if fused:
            ce_scores = list(reranker.predict([(query, d.page_content) for d in fused]))
            reranked = [
                d
                for d, _ in sorted(
                    zip(fused, ce_scores),
                    key=lambda x: float(x[1]),
                    reverse=True,
                )
            ]
        else:
            reranked = []
        rerank_ms = rrf_ms + (time.perf_counter() - t_rerank0) * 1000.0

        # Graph context boosts candidates whose paper graph entities overlap query tokens
        t_graph0 = time.perf_counter()
        q_words = set(q_toks)
        graph_boosted = []
        for rank, d in enumerate(reranked):
            pid = d.metadata["paper_id"]
            triples = graph_triples_by_paper.get(pid, [])
            triple_words = {
                w
                for tr in triples
                for field in ("subject", "relation", "object")
                for w in str(tr.get(field, "")).lower().split()
            }
            boost = 0.25 if (q_words & triple_words) else 0.0
            graph_boosted.append((d, (len(reranked) - rank) / max(1, len(reranked)) + boost))
        graph_ranked = [d for d, _ in sorted(graph_boosted, key=lambda x: x[1], reverse=True)]
        graph_ms = rerank_ms + (time.perf_counter() - t_graph0) * 1000.0

        runs: List[Tuple[str, List[Document], float]] = [
            ("dense", [d for d, _ in dense_scored], dense_ms),
            ("bm25", bm25_docs, bm25_ms),
            ("hybrid_rrf", fused, rrf_ms),
            ("hybrid_rerank", reranked, rerank_ms),
            ("hybrid_rerank_graph", graph_ranked, graph_ms),
        ]

        for name, ranked_docs, lat_ms in runs:
            ret_ids = [d.metadata["chunk_id"] for d in ranked_docs]
            ret_pages = [str(d.metadata["page"]) for d in ranked_docs]
            per_strategy[name]["recall"].append(recall_at_k(ret_ids, rel_chunks, top_k))
            per_strategy[name]["mrr"].append(mrr(ret_ids, rel_chunks))
            per_strategy[name]["ndcg"].append(ndcg_at_k(ret_ids, rel_chunks, top_k))
            per_strategy[name]["page_recall"].append(recall_at_k(ret_pages, rel_pages, top_k))
            per_strategy[name]["latency_ms"].append(lat_ms)

    summary_rows = []
    aggregates: Dict[str, Dict[str, float]] = {}
    for name in strategies:
        agg = {
            "recall_at_5": mean(per_strategy[name]["recall"]),
            "mrr": mean(per_strategy[name]["mrr"]),
            "ndcg_at_5": mean(per_strategy[name]["ndcg"]),
            "page_recall_at_5": mean(per_strategy[name]["page_recall"]),
            "latency_ms": mean(per_strategy[name]["latency_ms"]),
        }
        aggregates[name] = agg
        summary_rows.append(
            [
                name,
                f"{agg['recall_at_5']:.3f}",
                f"{agg['mrr']:.3f}",
                f"{agg['ndcg_at_5']:.3f}",
                f"{agg['page_recall_at_5']:.3f}",
                f"{agg['latency_ms']:.2f}",
            ]
        )

    table_md = format_markdown_table(
        [
            "Strategy",
            f"Recall@{top_k}",
            "MRR",
            f"nDCG@{top_k}",
            f"PageRecall@{top_k}",
            "Latency (ms)",
        ],
        summary_rows,
    )
    return {
        "metadata": build_provenance_metadata(
            suite="retrieval",
            mode=mode,
            seed=seed,
            extra={
                "embedder": embedder_name,
                "reranker": reranker_name,
                "top_k": top_k,
                "query_count": len(questions),
                "corpus_chunks": len(docs),
            },
        ),
        "metrics": aggregates,
        "markdown": table_md,
    }
