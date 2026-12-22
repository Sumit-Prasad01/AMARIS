"""
summarizer_agent.py — Two-stage summarization
Stage 1: BART extracts section summaries (GPU, fast, grounded)
Stage 2: OpenRouter synthesizes a single detailed comprehensive summary
This is novel — combines local deep learning + LLM reasoning
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Optional, TypedDict

from src.research_intelligence_system.rag.llm import OpenRouterChatModel, load_llm
from langgraph.graph import END, StateGraph
from src.research_intelligence_system.core.llm_limiter import wait_for_llm
from src.research_intelligence_system.ml.model_manager import Priority, model_manager
from src.research_intelligence_system.utils.hf_loader import load_with_local_fallback
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import (
    record_llm_usage,
    run_in_context,
)

logger = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="summarizer")


def _get_llm(llm_id: str) -> OpenRouterChatModel:
    return load_llm(model=llm_id, temperature=0.1)


# ── Stage-loaded BART model (managed by ModelManager) ─────────────────────────
def _load_bart_bundle(device: str) -> Dict[str, Any]:
    import torch
    from transformers import BartForConditionalGeneration, BartTokenizer

    logger.info(f"Loading BART on {device.upper()} (stage-loaded, fp16={device == 'cuda'}) …")
    tokenizer = load_with_local_fallback(
        BartTokenizer.from_pretrained,
        "facebook/bart-large-cnn",
    )
    load_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    model_obj = load_with_local_fallback(
        BartForConditionalGeneration.from_pretrained,
        "facebook/bart-large-cnn",
        **load_kwargs,
    ).to(device)
    model_obj.eval()
    return {"tokenizer": tokenizer, "model": model_obj, "device": device}


def _unload_bart_bundle(bundle: Dict[str, Any]) -> None:
    model_obj = bundle.get("model") if isinstance(bundle, dict) else None
    if model_obj is not None and hasattr(model_obj, "to"):
        model_obj.to("cpu")
    if isinstance(bundle, dict):
        bundle.clear()


class _BARTModel:
    _lock = threading.Lock()

    @classmethod
    def register(cls) -> None:
        model_manager.register(
            "bart_summarizer",
            loader=_load_bart_bundle,
            approx_gb=0.90,
            policy="stage",
            unloader=_unload_bart_bundle,
            dtype="float16",
        )


# ── Config ────────────────────────────────────────────────────────────────────
_SECTION_MAX_TOKENS = {
    "abstract": 150,
    "introduction": 150,
    "methodology": 200,
    "results": 200,
    "conclusion": 150,
}
_MIN_INPUT_CHARS = 100

_SYNTHESIS_PROMPT = """You are an expert research paper analyst.
Based on the BART-extracted section summaries and key entities below, write a single comprehensive summary of this research paper.

Section Summaries (extracted by BART):
Abstract:    {abstract}
Methodology: {methodology}
Results:     {results}
Conclusion:  {conclusion}

Key Entities:
Models:   {models}
Datasets: {datasets}
Metrics:  {metrics}
Methods:  {methods}

Write a detailed 400-500 word comprehensive summary that covers:
1. Problem Statement: What problem does this paper solve?
2. Proposed Approach: What method/model/technique is proposed?
3. Key Results: What are the main results with specific numbers/metrics?
4. Main Contributions: What are the 2-3 key contributions?
5. Limitations: Any limitations mentioned?

Write in academic style. Be specific — include model names, dataset names, and metric values.
Return ONLY the summary text, no JSON, no headers."""


# ── Core BART summarization ───────────────────────────────────────────────────
def _bart_summarize(
    text: str,
    max_tokens: int,
    min_tokens: int = 30,
    bundle: Optional[Dict[str, Any]] = None,
) -> str:
    if len(text) < _MIN_INPUT_CHARS:
        return text
    import torch

    if bundle is None:
        _BARTModel.register()
        with model_manager.acquire("bart_summarizer", priority=Priority.ANALYSIS) as b:
            return _bart_summarize(text, max_tokens=max_tokens, min_tokens=min_tokens, bundle=b)

    tokenizer = bundle["tokenizer"]
    model_obj = bundle["model"]
    device = bundle["device"]
    inputs = tokenizer(
        text[:3000],
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(device)
    with torch.inference_mode():
        ids = model_obj.generate(
            inputs["input_ids"],
            max_length=max_tokens,
            min_length=min_tokens,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True,
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True)


def _summarize_section_task(args: tuple, bundle: Optional[Dict[str, Any]] = None) -> tuple:
    section, text, max_tok = args
    summary = _bart_summarize(text, max_tokens=max_tok, bundle=bundle)
    return section, summary


# ── State ─────────────────────────────────────────────────────────────────────
class SummaryState(TypedDict):
    paper_id: str
    llm_id: str
    sections: Dict[str, str]
    entities: Dict[str, Any]
    section_summaries: Dict[str, str]  # BART outputs
    comprehensive: str  # final LLM synthesis
    retry_count: int
    error: str


# ── Node 1: BART section summarization ───────────────────────────────────────
def _bart_sections_node(state: SummaryState) -> SummaryState:
    """Stage 1 — BART extracts section summaries in parallel."""
    logger.info(f"[SUMMARIZER] paper_id={state['paper_id']}")

    sections = state["sections"]
    section_order = ["abstract", "introduction", "methodology", "results", "conclusion"]

    tasks = [
        (s, sections[s][:3000], _SECTION_MAX_TOKENS.get(s, 150))
        for s in section_order
        if sections.get(s) and len(sections.get(s, "")) >= _MIN_INPUT_CHARS
    ]

    if not tasks:
        return {**state, "section_summaries": {}, "error": "no valid sections"}

    try:
        # Acquire BART as a stage-loaded model so it releases VRAM right after summarization.
        _BARTModel.register()
        with model_manager.acquire(
            "bart_summarizer", priority=Priority.ANALYSIS, release_on_exit=True
        ) as bundle:
            section_summaries = dict(_summarize_section_task(t, bundle=bundle) for t in tasks)
        logger.info(f"[SUMMARIZER] {len(section_summaries)} sections summarized (BART released)")
        return {**state, "section_summaries": section_summaries, "error": ""}

    except Exception as e:
        logger.warning(f"[SUMMARIZER] BART failed: {e}")
        return {**state, "error": str(e), "retry_count": state["retry_count"] + 1}


# ── Node 2: LLM comprehensive synthesis ──────────────────────────────────────
def _llm_synthesis_node(state: SummaryState) -> SummaryState:
    """Stage 2 — OpenRouter synthesizes one detailed comprehensive summary."""
    logger.info(f"[SUMMARIZER] synthesizing comprehensive summary paper_id={state['paper_id']}")

    section_summaries = state.get("section_summaries", {})
    entities = state.get("entities", {})

    # fallback — if BART failed use raw sections
    sections = state["sections"]

    prompt = _SYNTHESIS_PROMPT.format(
        abstract=section_summaries.get("abstract", sections.get("abstract", ""))[:500],
        methodology=section_summaries.get("methodology", sections.get("methodology", ""))[:500],
        results=section_summaries.get("results", sections.get("results", ""))[:500],
        conclusion=section_summaries.get("conclusion", sections.get("conclusion", ""))[:400],
        models=", ".join(entities.get("models", [])[:8]),
        datasets=", ".join(entities.get("datasets", [])[:8]),
        metrics=", ".join(entities.get("metrics", [])[:8]),
        methods=", ".join(entities.get("methods", [])[:8]),
    )

    try:
        llm = _get_llm(state["llm_id"])
        response = llm.invoke(prompt)
        record_llm_usage(state["llm_id"], response)
        comprehensive = response.content.strip()

        logger.info(f"[SUMMARIZER] comprehensive summary: {len(comprehensive)} chars")
        return {**state, "comprehensive": comprehensive, "error": ""}

    except Exception as e:
        logger.warning(f"[SUMMARIZER] LLM synthesis failed: {e}")
        # fallback to combined BART outputs
        fallback = " ".join(section_summaries.values())
        return {**state, "comprehensive": fallback, "error": ""}


# ── Conditional edges ─────────────────────────────────────────────────────────
def _should_retry(state: SummaryState) -> str:
    if state.get("error") and state["retry_count"] < 2:
        return "bart_sections"
    return "llm_synthesis"


# ── Graph ─────────────────────────────────────────────────────────────────────
def _build_graph() -> Any:
    graph = StateGraph(SummaryState)

    graph.add_node("bart_sections", _bart_sections_node)
    graph.add_node("llm_synthesis", _llm_synthesis_node)

    graph.set_entry_point("bart_sections")
    graph.add_conditional_edges(
        "bart_sections",
        _should_retry,
        {
            "bart_sections": "bart_sections",
            "llm_synthesis": "llm_synthesis",
        },
    )
    graph.add_edge("llm_synthesis", END)

    return graph.compile()


_graph = _build_graph()


# ── Public API ────────────────────────────────────────────────────────────────
class SummarizerAgent:
    def __init__(self, llm_id: str = "openrouter/free"):
        self.llm_id = llm_id

    async def summarize(
        self,
        paper_id: str,
        sections: Dict[str, str],
        entities: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """
        Two-stage summarization:
        1. BART → section summaries (grounded, local GPU)
        2. OpenRouter → single comprehensive summary (400-500 words)

        Returns:
          section_summaries: {abstract, methodology, results, conclusion}
          comprehensive:     single detailed summary
          overall:           alias for comprehensive (backward compat)
        """
        await wait_for_llm(self.llm_id, "summarization")

        initial_state: SummaryState = {
            "paper_id": paper_id,
            "llm_id": self.llm_id,
            "sections": sections,
            "entities": entities or {},
            "section_summaries": {},
            "comprehensive": "",
            "retry_count": 0,
            "error": "",
        }

        result = await run_in_context(_POOL, lambda: _graph.invoke(initial_state))

        section_summaries = result.get("section_summaries", {})
        comprehensive = result.get("comprehensive", "")

        if not comprehensive:
            logger.warning(f"[SUMMARIZER] empty result for paper_id={paper_id}")
            comprehensive = " ".join(section_summaries.values()) or "Summary generation failed."

        # return both for storage and display
        return {
            **section_summaries,  # abstract, methodology, results, conclusion
            "overall": comprehensive,
            "comprehensive": comprehensive,
        }
