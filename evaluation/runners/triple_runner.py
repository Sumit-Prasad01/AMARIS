"""Triple extraction runner measuring Precision/Recall/F1 before and after faithfulness filter."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    build_provenance_metadata,
    format_markdown_table,
    mean,
    triple_precision_recall_f1,
)
from src.research_intelligence_system.agents import hallucination_detector
from src.research_intelligence_system.knowledge_graph import triple_extractor
from tests.fakes import FakeCrossEncoder, FakeLLM, _ScoreArray


async def run_triple_eval(
    mode: str = "fake",
    limit: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate TripleExtractor against gold triples before vs after faithfulness filtering."""
    papers = {p["paper_id"]: p for p in load_jsonl("papers.jsonl")}
    gold_rows = load_jsonl("triples_gold.jsonl", limit=limit)

    orig_get_llm = triple_extractor._get_llm
    orig_wait = triple_extractor.wait_for_groq
    orig_ce = hallucination_detector._get_model

    if mode == "fake":

        async def _noop_wait(*_a, **_kw) -> None:
            return None

        def _fake_triple_llm(_llm_id: str) -> FakeLLM:
            def _respond(prompt: str) -> str:
                # Match paper text dynamically so predictions match paper + add 1 unsupported hallucination
                matched_triples: List[Dict[str, Any]] = []
                for pid, p in papers.items():
                    title_word = p["title"].split(":")[0].lower()
                    if title_word in prompt.lower():
                        for tr in p.get("graph_triples", []):
                            matched_triples.append({**tr, "confidence": 0.95})
                        matched_triples.append(
                            {
                                "subject": "Zzzzqxmv",
                                "relation": "ACHIEVES",
                                "object": "xqzvphrm ungrounded fabricated",
                                "confidence": 0.75,
                            }
                        )
                        break
                if not matched_triples:
                    matched_triples.append(
                        {
                            "subject": "Transformer",
                            "relation": "USES",
                            "object": "multi-head self-attention",
                            "confidence": 0.9,
                        }
                    )
                return json.dumps(matched_triples)

            return FakeLLM(handler=_respond)

        class _FakeTripleCrossEncoder(FakeCrossEncoder):
            def predict(self, pairs):
                pair_list = list(pairs)
                base = super().predict(pair_list)
                return _ScoreArray(
                    [-4.0 if "xqzvphrm" in q.lower() else s for (q, _), s in zip(pair_list, base)]
                )

        triple_extractor._get_llm = _fake_triple_llm
        triple_extractor.wait_for_groq = _noop_wait
        hallucination_detector._get_model = lambda: _FakeTripleCrossEncoder()
        model_label = "FakeLLM + FakeCrossEncoder"
    else:
        model_label = "openai/gpt-oss-120b + BAAI/bge-reranker-base"

    before_metrics: List[Dict[str, float]] = []
    after_metrics: List[Dict[str, float]] = []
    latencies: List[float] = []
    kept_counts: List[int] = []
    removed_counts: List[int] = []

    try:
        extractor = triple_extractor.TripleExtractor()
        for row in gold_rows:
            pid = row["paper_id"]
            paper = papers[pid]
            gold = row["gold_triples"]
            sections = {ch["section"]: ch["text"] for ch in paper["chunks"]}
            chunks = [ch["text"] for ch in paper["chunks"]]
            entities = {
                "models": [paper["title"].split(":")[0]],
                "datasets": [],
                "metrics": [],
                "methods": [],
            }

            t0 = time.perf_counter()
            raw_triples = await extractor.extract(pid, sections, entities)
            filtered = await hallucination_detector.filter_triples_by_faithfulness(
                raw_triples, chunks
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)

            kept_counts.append(filtered["kept_count"])
            removed_counts.append(filtered["removed_count"])
            before_metrics.append(triple_precision_recall_f1(raw_triples, gold))
            after_metrics.append(triple_precision_recall_f1(filtered["filtered_triples"], gold))
    finally:
        triple_extractor._get_llm = orig_get_llm
        triple_extractor.wait_for_groq = orig_wait
        hallucination_detector._get_model = orig_ce

    agg = {
        "before_filter": {
            "precision": mean(m["precision"] for m in before_metrics),
            "recall": mean(m["recall"] for m in before_metrics),
            "f1": mean(m["f1"] for m in before_metrics),
        },
        "after_filter": {
            "precision": mean(m["precision"] for m in after_metrics),
            "recall": mean(m["recall"] for m in after_metrics),
            "f1": mean(m["f1"] for m in after_metrics),
            "avg_kept": mean(kept_counts),
            "avg_removed": mean(removed_counts),
        },
        "latency_ms": mean(latencies),
    }

    rows = [
        [
            "before_filter",
            f"{agg['before_filter']['precision']:.3f}",
            f"{agg['before_filter']['recall']:.3f}",
            f"{agg['before_filter']['f1']:.3f}",
            "-",
            f"{agg['latency_ms']:.1f}",
        ],
        [
            "after_filter",
            f"{agg['after_filter']['precision']:.3f}",
            f"{agg['after_filter']['recall']:.3f}",
            f"{agg['after_filter']['f1']:.3f}",
            f"{agg['after_filter']['avg_removed']:.2f}",
            f"{agg['latency_ms']:.1f}",
        ],
    ]
    table_md = format_markdown_table(
        ["Stage", "Precision", "Recall", "F1", "Avg Removed", "Latency (ms)"],
        rows,
    )
    return {
        "metadata": build_provenance_metadata(
            suite="triples",
            mode=mode,
            seed=seed,
            extra={"model": model_label, "paper_count": len(gold_rows)},
        ),
        "metrics": agg,
        "markdown": table_md,
    }
