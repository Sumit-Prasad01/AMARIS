# AMARIS Evaluation Report

This document is generated directly by `python -m evaluation.run --suite all --mode <fake|live> --update-docs`.

## Reproducibility & Run Provenance

- **Mode:** `fake`
- **Git commit:** `a2d6431`
- **Seed:** `42`
- **Python:** `3.12.9`
- **Timestamp (UTC):** `2026-12-18T14:22:15.738015+00:00`

## 1. Retrieval Ablation

Corpus chunks: `32`, queries: `20`, embedder: `FakeEmbeddings(384d)`, reranker: `FakeCrossEncoder(overlap)`.

| Strategy | Recall@5 | MRR | nDCG@5 | PageRecall@5 | Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| dense | 0.050 | 0.052 | 0.021 | 0.650 | 1.36 |
| bm25 | 0.875 | 0.840 | 0.830 | 0.975 | 0.12 |
| hybrid_rrf | 0.300 | 0.202 | 0.180 | 0.675 | 1.50 |
| hybrid_rerank | 0.450 | 0.265 | 0.284 | 0.725 | 1.59 |
| hybrid_rerank_graph | 0.500 | 0.394 | 0.386 | 0.775 | 1.65 |

## 2. Answer Quality (With vs Without Web Search)

Answer model: `FakeLLM(deterministic)`, judge model: `FakeLLM(deterministic)`, judge prompt: `qa-judge-v1`, temperature: `0.0`.

| Config | Faithfulness | Relevance | Ctx Precision | Ctx Recall | Token F1 | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| rag_only | 0.950 | 0.900 | 0.920 | 0.880 | 0.423 | 0.03 |
| rag_plus_web | 0.920 | 0.930 | 0.850 | 0.940 | 0.423 | 0.03 |

## 3. Triple Extraction & Faithfulness Filter

Model: `FakeLLM + FakeCrossEncoder`, papers evaluated: `5`.

| Stage | Precision | Recall | F1 | Avg Removed | Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| before_filter | 0.267 | 0.267 | 0.267 | - | 5.1 |
| after_filter | 0.400 | 0.267 | 0.320 | 1.00 | 5.1 |

## 4. Summarization & Critic Ablation

LLM: `llama-3.1-8b-instant`, embedder: `FakeEmbeddings(384d)`, papers evaluated: `16`.

| Config | ROUGE-1 | ROUGE-2 | ROUGE-L | Semantic Sim | Faithfulness | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| bart_only | 0.534 | 0.284 | 0.450 | 0.019 | 1.000 | 0.0 |
| groq_only | 0.146 | 0.052 | 0.123 | 0.015 | 0.750 | 0.0 |
| bart_plus_groq | 0.354 | 0.176 | 0.291 | 0.009 | 1.000 | 4.1 |
| bart_plus_groq_critic | 0.146 | 0.052 | 0.123 | 0.015 | 0.750 | 9.8 |

## 5. Cost & Stage Latency Breakdown

Papers benchmarked: `2`.

| Stage | Avg Duration (ms) | Avg Groq Tokens |
| --- | --- | --- |
| entity_extraction | 0.00 | 257.5 |
| summarization | 7.50 | 197.0 |
| critic | 8.00 | 147.0 |
| hallucination_detection | 0.00 | 0.0 |
| triple_extraction | 0.00 | 542.5 |
| triple_filter | 0.00 | 0.0 |
| knowledge_graph | 2039.00 | 0.0 |
| similar_papers | 0.00 | 0.0 |
| gap_detection | 8.00 | 352.0 |
| gap_scoring | 0.00 | 0.0 |
| graph_evolution | 0.00 | 0.0 |
| comparison | 0.00 | 0.0 |
| literature_review | 0.00 | 383.0 |

## Methodology & Limitations

- **Dataset scope:** Benchmark consists of 16 open-access arXiv ML/NLP/IR papers (`evaluation/datasets/papers.jsonl`, `v1.0.0`), 20 chunk/page-grounded QA items, 5 gold-triple papers, and 16 reference summaries.
- **Mode distinction:** `--mode fake` exercises deterministic in-memory model doubles (`FakeLLM`, `FakeEmbeddings`, `FakeCrossEncoder`) to verify end-to-end harness logic offline without GPU/API spend; note that `FakeEmbeddings` uses deterministic SHA-256 hashing without semantic similarity (so lexical `bm25` dominates `dense` under `--mode fake`, while `hybrid_rrf`, `hybrid_rerank`, and `hybrid_rerank_graph` recover ranking over `dense`). `--mode live` invokes local `sentence-transformers` / `BAAI/bge-reranker-base` / `bart-large-cnn` and Groq (`temperature=0`) and requires downloaded PDFs (`python -m evaluation.datasets.download_papers`) and API credentials.
- **Known biases:** LLM-as-judge (`qa-judge-v1`) scores carry judge-model correlation bias, fuzzy entity matching can miss distant aliases until Phase 18 canonicalization, and `ROUGE` / embedding similarity proxy reference overlap rather than domain expert peer review.
