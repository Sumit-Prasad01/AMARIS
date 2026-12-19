"""Summarization ablation runner comparing BART, OpenRouter, BART+OpenRouter, and critic refinement."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    build_provenance_metadata,
    format_markdown_table,
    mean,
    rouge_l,
    rouge_n,
    semantic_similarity,
)
from src.research_intelligence_system.agents import (
    critic_agent,
    hallucination_detector,
    summarizer_agent,
)
from src.research_intelligence_system.constants import HF_MODEL_NAME
from tests.fakes import FakeCrossEncoder, FakeEmbeddings, FakeLLM


async def run_summary_eval(
    mode: str = "fake",
    limit: Optional[int] = None,
    llm_id: str = "openrouter/free",
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare 4 summarization configurations on ROUGE-1/2/L, embedding similarity, faithfulness."""
    papers = {p["paper_id"]: p for p in load_jsonl("papers.jsonl")}
    refs = load_jsonl("summaries_gold.jsonl", limit=limit)

    orig_bart = summarizer_agent._bart_summarize
    orig_sum_llm = summarizer_agent._get_llm
    orig_sum_wait = summarizer_agent.wait_for_llm
    orig_critic_llm = critic_agent._get_llm
    orig_critic_wait = critic_agent.sync_wait_for_llm
    orig_ce = hallucination_detector._get_model
    orig_get_ce = hallucination_detector.get_cross_encoder

    if mode == "fake":
        fake_emb = FakeEmbeddings()
        fake_ce = FakeCrossEncoder()

        async def _noop_wait(*_a, **_kw) -> None:
            return None

        def _fake_bart(text: str, max_tokens: int, min_tokens: int = 30) -> str:
            return text[:180]

        def _fake_llm_factory(_lid: str) -> FakeLLM:
            def _respond(prompt: str) -> str:
                if "scientific paper review critic" in prompt.lower():
                    return json.dumps(
                        {
                            "quality_score": 6.2,
                            "is_complete": False,
                            "missing_entities": ["benchmark metrics"],
                            "inconsistencies": [],
                            "feedback": "Include key metrics and domain scope explicitly.",
                        }
                    )
                if "refine" in prompt.lower() or "previous summary" in prompt.lower():
                    for p in papers.values():
                        if p["title"].split(":")[0].lower() in prompt.lower():
                            return " ".join(c["text"] for c in p["chunks"])
                for p in papers.values():
                    if p["title"].split(":")[0].lower() in prompt.lower():
                        return " ".join(c["text"] for c in p["chunks"][:2])
                return "Transformer architecture using multi-head attention achieves strong benchmark accuracy."

            return FakeLLM(handler=_respond)

        summarizer_agent._bart_summarize = _fake_bart
        summarizer_agent._get_llm = _fake_llm_factory
        summarizer_agent.wait_for_llm = _noop_wait
        critic_agent._get_llm = _fake_llm_factory
        critic_agent.sync_wait_for_llm = lambda *_a, **_kw: None
        hallucination_detector._get_model = lambda: fake_ce
        hallucination_detector.get_cross_encoder = lambda: fake_ce
        embed_label = "FakeEmbeddings(384d)"
    else:
        from src.research_intelligence_system.rag.vector_store import _store

        fake_emb = _store.embeddings
        embed_label = HF_MODEL_NAME

    configs = (
        "bart_only",
        "openrouter_only",
        "bart_plus_openrouter",
        "bart_plus_openrouter_critic",
    )
    buckets: Dict[str, Dict[str, List[float]]] = {
        c: {"r1": [], "r2": [], "rl": [], "sim": [], "faith": [], "lat": []} for c in configs
    }

    try:
        summarizer = summarizer_agent.SummarizerAgent(llm_id=llm_id)
        critic = critic_agent.CriticAgent(llm_id=llm_id)

        for row in refs:
            pid = row["paper_id"]
            paper = papers[pid]
            ref_sum = row["reference_summary"]
            ref_vec = fake_emb.embed_query(ref_sum)
            sections = {ch["section"]: ch["text"] for ch in paper["chunks"]}
            chunks = [ch["text"] for ch in paper["chunks"]]
            entities = {
                "models": [paper["title"].split(":")[0]],
                "datasets": [],
                "metrics": [],
                "methods": [],
            }

            # 1. bart_only
            t0 = time.perf_counter()
            bart_parts = [summarizer_agent._bart_summarize(txt, 150) for txt in sections.values()]
            bart_text = " ".join(bart_parts)
            t_bart = (time.perf_counter() - t0) * 1000.0

            # 2. openrouter_only
            t0 = time.perf_counter()
            openrouter_only_llm = summarizer_agent._get_llm(llm_id)
            openrouter_text = openrouter_only_llm.invoke(
                " ".join(sections.values())[:2500]
            ).content.strip()
            t_openrouter = (time.perf_counter() - t0) * 1000.0

            # 3. bart_plus_openrouter
            t0 = time.perf_counter()
            sums = await summarizer.summarize(pid, sections, entities)
            bg_text = sums["comprehensive"]
            t_bg = (time.perf_counter() - t0) * 1000.0

            # 4. bart_plus_openrouter_critic
            t0 = time.perf_counter()
            crit_out = await critic.evaluate(pid, sums, entities, chunks=chunks)
            bgc_text = crit_out["refined_summary"]
            t_bgc = t_bg + (time.perf_counter() - t0) * 1000.0

            for cfg, cand, lat in (
                ("bart_only", bart_text, t_bart),
                ("openrouter_only", openrouter_text, t_openrouter),
                ("bart_plus_openrouter", bg_text, t_bg),
                ("bart_plus_openrouter_critic", bgc_text, t_bgc),
            ):
                hall = await hallucination_detector.compute_hallucination_score(cand, chunks)
                cand_vec = fake_emb.embed_query(cand)
                buckets[cfg]["r1"].append(rouge_n(cand, ref_sum, n=1))
                buckets[cfg]["r2"].append(rouge_n(cand, ref_sum, n=2))
                buckets[cfg]["rl"].append(rouge_l(cand, ref_sum))
                buckets[cfg]["sim"].append(semantic_similarity(cand_vec, ref_vec))
                buckets[cfg]["faith"].append(float(hall["faithfulness_score"]))
                buckets[cfg]["lat"].append(lat)
    finally:
        summarizer_agent._bart_summarize = orig_bart
        summarizer_agent._get_llm = orig_sum_llm
        summarizer_agent.wait_for_llm = orig_sum_wait
        critic_agent._get_llm = orig_critic_llm
        critic_agent.sync_wait_for_llm = orig_critic_wait
        hallucination_detector._get_model = orig_ce
        hallucination_detector.get_cross_encoder = orig_get_ce

    aggregates: Dict[str, Dict[str, float]] = {}
    rows = []
    for cfg in configs:
        agg = {
            "rouge_1": mean(buckets[cfg]["r1"]),
            "rouge_2": mean(buckets[cfg]["r2"]),
            "rouge_l": mean(buckets[cfg]["rl"]),
            "semantic_sim": mean(buckets[cfg]["sim"]),
            "faithfulness": mean(buckets[cfg]["faith"]),
            "latency_ms": mean(buckets[cfg]["lat"]),
        }
        aggregates[cfg] = agg
        rows.append(
            [
                cfg,
                f"{agg['rouge_1']:.3f}",
                f"{agg['rouge_2']:.3f}",
                f"{agg['rouge_l']:.3f}",
                f"{agg['semantic_sim']:.3f}",
                f"{agg['faithfulness']:.3f}",
                f"{agg['latency_ms']:.1f}",
            ]
        )

    table_md = format_markdown_table(
        ["Config", "ROUGE-1", "ROUGE-2", "ROUGE-L", "Semantic Sim", "Faithfulness", "Latency (ms)"],
        rows,
    )
    return {
        "metadata": build_provenance_metadata(
            suite="summary",
            mode=mode,
            seed=seed,
            extra={"llm_id": llm_id, "embedder": embed_label, "paper_count": len(refs)},
        ),
        "metrics": aggregates,
        "markdown": table_md,
    }
