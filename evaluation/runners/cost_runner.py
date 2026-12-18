"""Cost and latency evaluation runner measuring per-stage timings and token usage."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from evaluation.datasets import load_jsonl
from evaluation.metrics import build_provenance_metadata, format_markdown_table, mean
from src.research_intelligence_system.agents import (
    comparison_agent,
    critic_agent,
    extraction_agent,
    gap_detection_agent,
    hallucination_detector,
    literature_review_agent,
    orchestrator_agent,
    summarizer_agent,
)
from src.research_intelligence_system.knowledge_graph import triple_extractor
from tests.fakes import FakeCrossEncoder, FakeLLM


async def run_cost_eval(
    mode: str = "fake",
    limit: Optional[int] = 2,
    llm_id: str = "llama-3.1-8b-instant",
    seed: int = 42,
) -> Dict[str, Any]:
    """Run OrchestratorAgent instrumentation to capture per-stage latency and Groq tokens."""
    papers = load_jsonl("papers.jsonl", limit=limit or 2)
    stage_records: List[Dict[str, Any]] = []

    async def _async_val(val: Any) -> Any:
        return val

    # Save originals to restore cleanly
    orig = {
        "create_run": orchestrator_agent.create_analysis_run,
        "finish_run": orchestrator_agent.finish_analysis_run,
        "create_stage": orchestrator_agent.create_stage_run,
        "finish_stage": orchestrator_agent.finish_stage_run,
        "set_status": orchestrator_agent.set_analysis_status,
        "get_paper": orchestrator_agent.get_paper_analysis,
        "get_papers": orchestrator_agent.get_paper_analyses,
        "fetch_sections": orchestrator_agent._fetch_sections,
        "save_entities": orchestrator_agent.save_entities,
        "save_summaries": orchestrator_agent.save_summaries,
        "save_critic": orchestrator_agent.save_critic_output,
        "save_hall": orchestrator_agent.save_hallucination,
        "save_triples": orchestrator_agent.save_triples,
        "save_sim": orchestrator_agent.save_similar_papers,
        "save_gaps": orchestrator_agent.save_gaps,
        "save_comp": orchestrator_agent.save_comparison,
        "save_lit": orchestrator_agent.save_literature_review,
        "kg_build": orchestrator_agent.GraphBuilder.build,
        "arxiv": orchestrator_agent._fetch_similar_papers,
        "snapshot": orchestrator_agent.GraphEvolutionTracker.snapshot,
        "ce": hallucination_detector._get_model,
        "get_ce": hallucination_detector.get_cross_encoder,
        "ext_llm": extraction_agent._get_llm,
        "sum_llm": summarizer_agent._get_llm,
        "crit_llm": critic_agent._get_llm,
        "tr_llm": triple_extractor._get_llm,
        "gap_llm": gap_detection_agent._get_llm,
        "comp_llm": comparison_agent._get_llm,
        "lit_llm": literature_review_agent._get_llm,
        "ext_wait": extraction_agent.wait_for_groq,
        "sum_wait": summarizer_agent.wait_for_groq,
        "tr_wait": triple_extractor.wait_for_groq,
        "gap_wait": gap_detection_agent.wait_for_groq,
        "gap_edges": gap_detection_agent._compute_missing_edges_from_neo4j,
        "crit_wait": critic_agent.sync_wait_for_groq,
        "comp_wait": comparison_agent.sync_wait_for_groq,
        "lit_wait": literature_review_agent.sync_wait_for_groq,
        "bart": summarizer_agent._bart_summarize,
        "notify": orchestrator_agent.notify_groq_complete,
    }

    async def _create_stage(_db, _run_id, _cid, stage, paper_id=None):
        sid = uuid.uuid4()
        stage_records.append({"id": str(sid), "stage": stage, "paper_id": paper_id})
        return SimpleNamespace(id=sid)

    async def _finish_stage(
        _db,
        stage_id,
        status,
        duration_ms,
        model_name=None,
        input_tokens=None,
        output_tokens=None,
        total_tokens=None,
        error=None,
    ):
        rec = next(r for r in stage_records if r["id"] == stage_id)
        rec.update(
            {
                "status": status,
                "duration_ms": float(duration_ms),
                "model_name": model_name or "local",
                "total_tokens": int(total_tokens or 0),
            }
        )

    try:
        current_paper: Dict[str, Any] = {}

        orchestrator_agent.create_analysis_run = lambda *_a: _async_val(
            SimpleNamespace(id=uuid.uuid4())
        )
        orchestrator_agent.finish_analysis_run = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.create_stage_run = _create_stage
        orchestrator_agent.finish_stage_run = _finish_stage
        orchestrator_agent.set_analysis_status = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.get_paper_analysis = lambda _db, pid: _async_val(
            SimpleNamespace(id=uuid.UUID(pid), filename=current_paper[pid]["title"] + ".pdf")
        )
        orchestrator_agent.get_paper_analyses = lambda *_a: _async_val([])
        orchestrator_agent._fetch_sections = lambda _cid, pid: _async_val(
            {ch["section"]: ch["text"] for ch in current_paper[pid]["chunks"]}
        )
        orchestrator_agent.save_entities = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.save_summaries = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.save_critic_output = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.save_hallucination = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.save_triples = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.save_similar_papers = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.save_gaps = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.save_comparison = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.save_literature_review = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent.GraphBuilder.build = lambda *_a, **_kw: _async_val(None)
        orchestrator_agent._fetch_similar_papers = lambda *_a, **_kw: _async_val([])
        orchestrator_agent.GraphEvolutionTracker.snapshot = lambda *_a, **_kw: _async_val(None)

        if mode == "fake":
            fake_llm = FakeLLM()
            fake_ce = FakeCrossEncoder()
            for mod in (
                extraction_agent,
                summarizer_agent,
                critic_agent,
                triple_extractor,
                gap_detection_agent,
                comparison_agent,
                literature_review_agent,
            ):
                mod._get_llm = lambda _lid: fake_llm
            for mod in (extraction_agent, summarizer_agent, triple_extractor, gap_detection_agent):
                mod.wait_for_groq = lambda *_a, **_kw: _async_val(None)
            for mod in (critic_agent, comparison_agent, literature_review_agent):
                mod.sync_wait_for_groq = lambda *_a, **_kw: None
            orchestrator_agent.notify_groq_complete = lambda: None
            summarizer_agent._bart_summarize = lambda text, max_tokens, min_tokens=30: text[:150]
            hallucination_detector._get_model = lambda: fake_ce
            hallucination_detector.get_cross_encoder = lambda: fake_ce
            gap_detection_agent._compute_missing_edges_from_neo4j = lambda _cid, ents: (
                gap_detection_agent._compute_missing_edges_from_entities(ents)
            )

        for p in papers:
            pid = str(uuid.uuid4())
            current_paper[pid] = p
            await orchestrator_agent.OrchestratorAgent(llm_id=llm_id).run_full_analysis(
                chat_id=str(uuid.uuid4()),
                paper_ids=[pid],
                db=SimpleNamespace(),
            )
    finally:
        orchestrator_agent.create_analysis_run = orig["create_run"]
        orchestrator_agent.finish_analysis_run = orig["finish_run"]
        orchestrator_agent.create_stage_run = orig["create_stage"]
        orchestrator_agent.finish_stage_run = orig["finish_stage"]
        orchestrator_agent.set_analysis_status = orig["set_status"]
        orchestrator_agent.get_paper_analysis = orig["get_paper"]
        orchestrator_agent.get_paper_analyses = orig["get_papers"]
        orchestrator_agent._fetch_sections = orig["fetch_sections"]
        orchestrator_agent.save_entities = orig["save_entities"]
        orchestrator_agent.save_summaries = orig["save_summaries"]
        orchestrator_agent.save_critic_output = orig["save_critic"]
        orchestrator_agent.save_hallucination = orig["save_hall"]
        orchestrator_agent.save_triples = orig["save_triples"]
        orchestrator_agent.save_similar_papers = orig["save_sim"]
        orchestrator_agent.save_gaps = orig["save_gaps"]
        orchestrator_agent.save_comparison = orig["save_comp"]
        orchestrator_agent.save_literature_review = orig["save_lit"]
        orchestrator_agent.GraphBuilder.build = orig["kg_build"]
        orchestrator_agent._fetch_similar_papers = orig["arxiv"]
        orchestrator_agent.GraphEvolutionTracker.snapshot = orig["snapshot"]
        hallucination_detector._get_model = orig["ce"]
        hallucination_detector.get_cross_encoder = orig["get_ce"]
        extraction_agent._get_llm = orig["ext_llm"]
        summarizer_agent._get_llm = orig["sum_llm"]
        critic_agent._get_llm = orig["crit_llm"]
        triple_extractor._get_llm = orig["tr_llm"]
        gap_detection_agent._get_llm = orig["gap_llm"]
        comparison_agent._get_llm = orig["comp_llm"]
        literature_review_agent._get_llm = orig["lit_llm"]
        extraction_agent.wait_for_groq = orig["ext_wait"]
        summarizer_agent.wait_for_groq = orig["sum_wait"]
        triple_extractor.wait_for_groq = orig["tr_wait"]
        gap_detection_agent.wait_for_groq = orig["gap_wait"]
        gap_detection_agent._compute_missing_edges_from_neo4j = orig["gap_edges"]
        critic_agent.sync_wait_for_groq = orig["crit_wait"]
        comparison_agent.sync_wait_for_groq = orig["comp_wait"]
        literature_review_agent.sync_wait_for_groq = orig["lit_wait"]
        summarizer_agent._bart_summarize = orig["bart"]
        orchestrator_agent.notify_groq_complete = orig["notify"]

    grouped: Dict[str, Dict[str, List[float]]] = {}
    for rec in stage_records:
        st = rec["stage"]
        grouped.setdefault(st, {"duration_ms": [], "total_tokens": []})
        grouped[st]["duration_ms"].append(rec.get("duration_ms", 0.0))
        grouped[st]["total_tokens"].append(float(rec.get("total_tokens", 0)))

    agg: Dict[str, Dict[str, float]] = {}
    rows = []
    for stage_name, vals in grouped.items():
        d_ms = mean(vals["duration_ms"])
        toks = mean(vals["total_tokens"])
        agg[stage_name] = {"avg_duration_ms": d_ms, "avg_tokens": toks}
        rows.append([stage_name, f"{d_ms:.2f}", f"{toks:.1f}"])

    table_md = format_markdown_table(["Stage", "Avg Duration (ms)", "Avg Groq Tokens"], rows)
    return {
        "metadata": build_provenance_metadata(
            suite="cost",
            mode=mode,
            seed=seed,
            extra={"llm_id": llm_id, "paper_count": len(papers)},
        ),
        "metrics": agg,
        "markdown": table_md,
    }
