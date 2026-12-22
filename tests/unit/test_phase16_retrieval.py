"""Unit tests for Phase 16: configurable embedders, per-model Qdrant collection
naming, Matryoshka truncation, contextual chunk headers, sentence-window chunking,
MMR diversification, parent context expansion, query helpers, and training split."""

from __future__ import annotations

import math
from pathlib import Path

from langchain_core.documents import Document

from src.research_intelligence_system.ml.training.train_embedder import (
    load_config,
    split_by_paper,
)
from src.research_intelligence_system.rag.chunking import (
    build_sentence_window_chunks,
    dedupe_and_mmr_diversify,
    expand_parent_context,
    format_contextual_header,
    multi_query_variants,
    prepend_contextual_header,
    rewrite_query_with_history,
)
from src.research_intelligence_system.rag.vector_store import (
    collection_name_for_model,
    maybe_truncate_and_normalize,
    resolve_query_prefix,
)


def test_collection_naming_prefix_and_mrl_truncation():
    name = collection_name_for_model("research_papers", "BAAI/bge-small-en-v1.5")
    assert name == "research_papers__baai_bge_small_en_v1_5"

    assert resolve_query_prefix("BAAI/bge-small-en-v1.5").startswith("Represent this sentence")
    assert resolve_query_prefix("intfloat/e5-base-v2") == "query: "
    assert resolve_query_prefix("BAAI/bge-m3") == ""
    assert resolve_query_prefix("sentence-transformers/all-MiniLM-L6-v2") == ""
    assert resolve_query_prefix("BAAI/bge-small-en-v1.5", "custom: ") == "custom: "

    # 4d -> 2d slice + L2 norm
    out = maybe_truncate_and_normalize([[3.0, 4.0, 10.0, 20.0]], target_dim=2)
    assert len(out[0]) == 2
    norm = math.sqrt(sum(x * x for x in out[0]))
    assert abs(norm - 1.0) < 1e-6

    # No-op when dim <= target_dim
    same = [[0.5, 0.5]]
    assert maybe_truncate_and_normalize(same, target_dim=384) == same


def test_contextual_headers_and_sentence_window_chunking():
    hdr = format_contextual_header("a" * 32 + "_Attention_Paper.pdf", "methodology", 3)
    assert hdr == "Attention Paper | Methodology | p. 3"
    wrapped = prepend_contextual_header(
        "Multi-head attention projects queries.",
        {"source_filename": "paper.pdf", "section": "results", "page_number": 5},
    )
    assert wrapped.startswith("[paper | Results | p. 5]\n")

    text = (
        "Sentence one explains transformers carefully. "
        "Sentence two reports BLEU scores on WMT14. "
        "Sentence three compares latency with RNNs. "
        "Sentence four summarizes the limitations clearly."
    )
    win_docs = build_sentence_window_chunks(text, window_size=2, stride=1, metadata={"page": 2})
    assert len(win_docs) == 3
    assert "Sentence one" in win_docs[0].page_content
    assert "Sentence two" in win_docs[0].page_content
    assert win_docs[0].metadata["chunk_strategy"] == "sent_win_2_s1"


def test_mmr_dedupe_and_parent_context_expansion():
    ranked = [
        (0, "Transformers achieve 28.4 BLEU on WMT14 translation benchmark.", 3.0),
        (1, "Transformers achieve 28.4 BLEU on WMT14 translation benchmark.", 2.9),  # exact dup
        (2, "Training cost drops significantly compared to recurrent architectures.", 2.4),
        (3, "Ablation studies vary head count and model width across layers.", 2.1),
    ]
    diversified = dedupe_and_mmr_diversify(ranked, top_k=3, lambda_mult=0.7)
    idxs = [r[0] for r in diversified]
    assert 0 in idxs
    assert 1 not in idxs  # near-duplicate dropped
    assert 2 in idxs and 3 in idxs

    all_docs = [
        Document(page_content="Chunk A.", metadata={"paper_id": "p1", "chunk_id": "p1:p1:c0"}),
        Document(page_content="Chunk B.", metadata={"paper_id": "p1", "chunk_id": "p1:p1:c1"}),
        Document(page_content="Chunk C.", metadata={"paper_id": "p1", "chunk_id": "p1:p1:c2"}),
        Document(page_content="Other.", metadata={"paper_id": "p2", "chunk_id": "p2:p1:c0"}),
    ]
    expanded = expand_parent_context(all_docs[1], all_docs, neighbor_window=1)
    assert "Chunk A." in expanded and "Chunk B." in expanded and "Chunk C." in expanded
    assert "Other." not in expanded


def test_query_rewrite_and_multi_query_variants():
    hist = [{"role": "user", "content": "Explain SparseSciBERT"}]
    assert "SparseSciBERT" in rewrite_query_with_history("What datasets does it use?", hist)
    assert rewrite_query_with_history("Compare BERT and RoBERTa", hist) == "Compare BERT and RoBERTa"

    variants = multi_query_variants("What is the accuracy of Transformer on WMT14?")
    assert len(variants) >= 2
    assert variants[0].startswith("What is")


def test_training_config_and_whole_paper_split():
    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "research_intelligence_system"
        / "ml"
        / "training"
        / "configs"
        / "embedder_finetune.yaml"
    )
    cfg = load_config(cfg_path)
    assert cfg["fp16"] is True
    assert cfg["num_workers"] == 0
    assert cfg["holdout_by_paper"] is True
    assert cfg["max_seq_length"] <= 256

    rows = [
        {"paper_id": "p1", "query": "q1", "positive": "d1"},
        {"paper_id": "p1", "query": "q2", "positive": "d2"},
        {"paper_id": "p2", "query": "q3", "positive": "d3"},
        {"paper_id": "p3", "query": "q4", "positive": "d4"},
        {"paper_id": "p4", "query": "q5", "positive": "d5"},
    ]
    train, val = split_by_paper(rows, val_ratio=0.25, seed=42)
    train_pids = {r["paper_id"] for r in train}
    val_pids = {r["paper_id"] for r in val}
    assert train_pids and val_pids
    assert train_pids.isdisjoint(val_pids)  # zero paper/chunk leakage
