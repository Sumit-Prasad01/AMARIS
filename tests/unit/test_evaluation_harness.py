"""Unit tests for the Phase 6 evaluation harness, metrics, datasets, and runners."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    mrr,
    ndcg_at_k,
    recall_at_k,
    rouge_l,
    rouge_n,
    semantic_similarity,
    token_f1,
    triple_precision_recall_f1,
)
from evaluation.run import execute_suite
from src.research_intelligence_system.evaluation.metrics import (
    rouge_l as reexported_rouge_l,
    triple_precision_recall_f1 as reexported_triple_prf,
)


def test_retrieval_and_text_metrics() -> None:
    retrieved = ["c2", "c1", "c3", "c4"]
    relevant = {"c1", "c3"}
    assert recall_at_k(retrieved, relevant, k=1) == pytest.approx(0.0)
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)
    assert mrr(retrieved, relevant) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=3) < 1.0

    assert token_f1("scaled dot product attention", "scaled dot-product attention") > 0.5
    assert rouge_n("the cat sat on the mat", "the cat sat on a mat", n=1) > 0.7
    assert rouge_n("the cat sat on the mat", "the cat sat on a mat", n=2) > 0.5
    assert (
        rouge_l("transformer uses self attention", "transformer uses self attention layers") > 0.7
    )
    assert reexported_rouge_l("a b", "a b") == pytest.approx(1.0)
    assert semantic_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert semantic_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_fuzzy_triple_matching_and_reexport() -> None:
    preds = [
        {"subject": "Transformer", "relation": "USES", "object": "multi-head self-attention"},
        {"subject": "Fabricated", "relation": "CLAIMS", "object": "zzzz non existent claim"},
    ]
    gold = [
        {"subject": "Transformer", "relation": "USES", "object": "multi head self attention"},
    ]
    scores = triple_precision_recall_f1(preds, gold, threshold=0.65)
    assert scores["precision"] == pytest.approx(0.5)
    assert scores["recall"] == pytest.approx(1.0)
    assert scores["f1"] == pytest.approx(2 * 0.5 * 1.0 / 1.5, abs=1e-4)
    assert reexported_triple_prf(preds, gold)["f1"] == pytest.approx(scores["f1"])


def test_versioned_datasets_schema_and_counts() -> None:
    papers = load_jsonl("papers.jsonl")
    qa_items = load_jsonl("qa_benchmark.jsonl")
    triple_gold = load_jsonl("triples_gold.jsonl")
    summary_gold = load_jsonl("summaries_gold.jsonl")

    assert len(papers) == 16
    assert len(qa_items) == 20
    assert len(triple_gold) == 5
    assert len(summary_gold) == 16

    paper_ids = {p["paper_id"] for p in papers}
    total_chunks = 0
    for p in papers:
        assert p["arxiv_id"]
        assert p["license_note"]
        assert len(p["chunks"]) >= 1
        total_chunks += len(p["chunks"])
    assert total_chunks == 32

    for qa in qa_items:
        assert qa["paper_id"] in paper_ids
        assert qa["relevant_chunk_ids"]
        assert qa["relevant_pages"]
        assert qa["reference_answer"]


@pytest.mark.asyncio
async def test_execute_suite_all_fake_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "results"
    doc_path = tmp_path / "EVALUATION.md"

    result = await execute_suite(
        suite="all",
        mode="fake",
        limit=2,
        seed=42,
        out_dir=out_dir,
        update_docs=True,
        doc_path=doc_path,
    )

    report = result["report"]
    assert report["metadata"]["mode"] == "fake"
    assert report["metadata"]["seed"] == 42
    assert "git_commit" in report["metadata"]
    assert Path(result["json_path"]).exists()
    assert Path(result["md_path"]).exists()
    assert doc_path.exists()

    parsed = json.loads(Path(result["json_path"]).read_text(encoding="utf-8"))
    suites = parsed["suites"]
    assert set(suites.keys()) == {"retrieval", "answer", "triples", "summary", "cost"}

    assert set(suites["retrieval"]["metrics"].keys()) == {
        "dense",
        "bm25",
        "hybrid_rrf",
        "hybrid_rerank",
        "hybrid_rerank_graph",
    }
    assert set(suites["answer"]["metrics"].keys()) == {"rag_only", "rag_plus_web"}
    assert suites["triples"]["metrics"]["after_filter"]["avg_removed"] >= 1.0
    assert (
        suites["triples"]["metrics"]["after_filter"]["precision"]
        >= suites["triples"]["metrics"]["before_filter"]["precision"]
    )
    assert set(suites["summary"]["metrics"].keys()) == {
        "bart_only",
        "openrouter_only",
        "bart_plus_openrouter",
        "bart_plus_openrouter_critic",
    }
    assert len(suites["cost"]["metrics"]) >= 1
    assert "1. Retrieval Ablation" in doc_path.read_text(encoding="utf-8")
