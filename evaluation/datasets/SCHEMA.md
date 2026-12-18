# Evaluation Dataset Schema (`v1.0.0`)

All benchmark datasets live under `evaluation/datasets/` as newline-delimited JSON (`.jsonl`) so versions are diffable in Git. Full paper PDFs are never committed; run `python -m evaluation.datasets.download_papers` to fetch open-access PDFs by arXiv identifier into `evaluation/datasets/pdfs/` (gitignored).

## 1. `papers.jsonl`
One JSON object per paper:
```json
{
  "dataset_version": "1.0.0",
  "paper_id": "1706.03762",
  "arxiv_id": "1706.03762",
  "title": "Attention Is All You Need",
  "year": 2017,
  "license_note": "arXiv open-access preprint",
  "chunks": [
    {
      "chunk_id": "1706.03762:p1:c0",
      "page": 1,
      "section": "abstract",
      "text": "..."
    }
  ],
  "graph_triples": [
    {"subject": "Transformer", "relation": "USES", "object": "multi-head self-attention"}
  ]
}
```

## 2. `qa_benchmark.jsonl`
One question per line:
```json
{
  "dataset_version": "1.0.0",
  "question_id": "q-1706.03762-1",
  "paper_id": "1706.03762",
  "question": "What BLEU score did Transformer (big) achieve on WMT 2014 English-to-German?",
  "reference_answer": "28.4 BLEU on WMT 2014 English-to-German.",
  "relevant_chunk_ids": ["1706.03762:p8:c0"],
  "relevant_pages": [8],
  "supporting_passage": "..."
}
```

## 3. `triples_gold.jsonl`
One paper per line across the 5-paper triple extraction subset:
```json
{
  "dataset_version": "1.0.0",
  "paper_id": "1706.03762",
  "gold_triples": [
    {"subject": "Transformer", "relation": "ACHIEVES", "object": "28.4 BLEU on WMT 2014 EN-DE"}
  ]
}
```

## 4. `summaries_gold.jsonl`
One reference summary per line:
```json
{
  "dataset_version": "1.0.0",
  "paper_id": "1706.03762",
  "reference_summary": "..."
}
```
