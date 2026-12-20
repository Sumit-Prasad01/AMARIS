"""
literature_review_agent.py — LangGraph-based literature review generator
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from src.research_intelligence_system.rag.llm import OpenRouterChatModel, load_llm
from langgraph.graph import END, StateGraph
from src.research_intelligence_system.core.llm_limiter import (
    sync_wait_for_llm,
    notify_llm_complete,
)
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import (
    record_llm_usage,
    run_in_context,
)
from src.research_intelligence_system.utils.text_utils import (
    clean_hyphenated_text,
    parse_llm_json,
)

logger = get_logger(__name__)


# ── State ─────────────────────────────────────────────────────────────────────
class LitReviewState(TypedDict):
    chat_id: str
    llm_id: str
    paper_analyses: List[Any]
    comparison: Dict[str, Any]
    resolved_references: List[Dict[str, Any]]
    bibliography: List[Dict[str, Any]]
    themes: List[str]
    review_text: str
    research_gaps_summary: str
    future_directions: str
    overall_quality: float
    retry_count: int
    error: str


# ── LLM ──────────────────────────────────────────────────────────────────────
def _get_llm(llm_id: str) -> OpenRouterChatModel:
    return load_llm(model=llm_id, temperature=0.3, max_tokens=2500)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _clean_text(text: str) -> str:
    return clean_hyphenated_text(text)


def _parse_json_safe(raw: str) -> Dict:
    """
    Robustly extract and parse JSON from an LLM response.
    Handles markdown fences, prose preamble, single-quote dicts.
    Does NOT collapse structural newlines.
    """
    return parse_llm_json(raw)


def format_bibliography(references: List[Dict[str, Any]], max_items: int = 25) -> List[Dict[str, Any]]:
    """Deduplicate resolved references into a numbered bibliography list."""
    seen = set()
    items: List[Dict[str, Any]] = []
    for ref in references or []:
        if not ref.get("resolved", False):
            continue
        title = str(ref.get("title") or "").strip()
        if not title:
            continue
        key = (
            str(ref.get("doi") or "").lower()
            or str(ref.get("arxiv_id") or "").lower()
            or title.lower()
        )
        if key in seen:
            continue
        seen.add(key)
        authors = [str(a) for a in (ref.get("authors") or [])[:4]]
        year = ref.get("year")
        venue = str(ref.get("venue") or "").strip()
        doi = str(ref.get("doi") or "").strip()
        arxiv_id = str(ref.get("arxiv_id") or "").strip()
        idx = len(items) + 1
        auth_str = ", ".join(authors) if authors else "Unknown authors"
        if len(ref.get("authors") or []) > 4:
            auth_str += " et al."
        year_str = f" ({year})" if year else ""
        venue_str = f" {venue}." if venue else ""
        id_str = f" doi:{doi}" if doi else (f" arXiv:{arxiv_id}" if arxiv_id else "")
        items.append(
            {
                "index": idx,
                "title": title,
                "authors": authors,
                "year": year,
                "venue": venue,
                "doi": doi,
                "arxiv_id": arxiv_id,
                "url": str(ref.get("url") or ""),
                "source": str(ref.get("resolved_source") or ref.get("source") or ""),
                "formatted": f"[{idx}] {auth_str}{year_str}. {title}.{venue_str}{id_str}".strip(),
            }
        )
        if len(items) >= max_items:
            break
    return items


# ── Prompts ───────────────────────────────────────────────────────────────────

_THEME_EXTRACTION_PROMPT = """\
RESPOND WITH JSON ONLY. NO PREAMBLE. NO EXPLANATION. NO MARKDOWN.

You are a research literature analyst. Identify the main research themes \
across the papers listed below.

Papers:
{papers_summary}

Return ONLY this JSON structure — no other text:
{{
  "themes": [
    "Theme 1: brief description of first distinct research dimension",
    "Theme 2: brief description of second distinct research dimension",
    "Theme 3: brief description of third distinct research dimension",
    "Theme 4: brief description of fourth distinct research dimension"
  ]
}}

Rules:
- Generate exactly 4–5 themes.
- Each theme must be a DISTINCT research dimension with no overlap.
- Themes must reflect actual content from the papers above.
- First character of your response must be {{. Last character must be }}.\
"""


_REVIEW_PROMPT = """\
RESPOND WITH JSON ONLY. NO PREAMBLE. NO EXPLANATION. NO MARKDOWN.

You are an academic writer generating a structured literature review.

━━━ INPUT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Papers analyzed:
{papers_text}

Research themes:
{themes}

Comparison context:
{comparison}

Resolved references (cite inline as [1], [2], ... when relevant):
{references_context}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

━━━ OUTPUT RULES ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

review_text:
  • Exactly 4 paragraphs separated by [PARA] — use [PARA] not actual line breaks.
  • Each paragraph: minimum 3 sentences, minimum 80 words.
  • Para 1 — Introduction and Background.
  • Para 2 — Thematic Analysis: compare how papers address the themes.
  • Para 3 — Comparative Analysis: strengths, limitations, specific results.
  • Para 4 — Future Directions: 4–5 specific, actionable research directions.
  • Minimum 300 words total.

research_gaps_summary: Exactly 3 complete sentences summarising key gaps.
future_directions: 4–5 complete sentences, each a specific research direction.
overall_quality: Float 1.0–10.0.

━━━ HALLUCINATION RULE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Every specific claim must appear in the INPUT above.

━━━ STRICT OUTPUT FORMAT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━
First character: {{   Last character: }}

{{
  "review_text": "Para 1 [PARA] Para 2 [PARA] Para 3 [PARA] Para 4",
  "research_gaps_summary": "Sentence 1. Sentence 2. Sentence 3.",
  "future_directions": "Direction 1. Direction 2. Direction 3. Direction 4. Direction 5.",
  "overall_quality": 7.5
}}\
"""


# ── Nodes ─────────────────────────────────────────────────────────────────────


def _extract_themes_node(state: LitReviewState) -> LitReviewState:
    logger.info(f"[LIT REVIEW] extracting themes chat_id={state['chat_id']}")

    analyses = state["paper_analyses"]
    if not analyses:
        return {**state, "themes": [], "error": "no papers to review"}

    # wait before LLM call
    sync_wait_for_llm(state["llm_id"], "lit_review_themes")

    papers_summary = "\n".join(
        [
            f"Paper {i + 1} ({a.filename or 'Unknown'}):\n"
            f"  Summary: {(a.refined_summary or '')[:300]}\n"
            f"  Methods: {', '.join((a.entities or {}).get('methods', [])[:5])}\n"
            f"  Tasks:   {', '.join((a.entities or {}).get('tasks', [])[:5])}"
            for i, a in enumerate(analyses)
        ]
    )

    try:
        llm = _get_llm(state["llm_id"])
        response = llm.invoke(_THEME_EXTRACTION_PROMPT.format(papers_summary=papers_summary[:3000]))
        notify_llm_complete()  # ← update _last_call to NOW (after LLM responded)
        record_llm_usage(state["llm_id"], response)

        result = _parse_json_safe(response.content.strip())
        themes = [_clean_text(t) for t in result.get("themes", []) if isinstance(t, str)]

        logger.info(f"[LIT REVIEW] extracted {len(themes)} themes")
        return {**state, "themes": themes, "error": ""}

    except Exception as e:
        notify_llm_complete()  # always update even on failure
        logger.warning(f"[LIT REVIEW] theme extraction failed: {e}")
        all_methods: List[str] = []
        for a in analyses:
            all_methods.extend((a.entities or {}).get("methods", [])[:2])
        themes = list(dict.fromkeys(all_methods))[:5]
        return {**state, "themes": themes, "error": ""}


def _generate_review_node(state: LitReviewState) -> LitReviewState:
    logger.info(f"[LIT REVIEW] generating review attempt={state['retry_count'] + 1}")

    # wait before LLM call — enforces gap since themes call completed
    sync_wait_for_llm(state["llm_id"], "lit_review_generate")

    analyses = state["paper_analyses"]
    themes = state.get("themes", [])
    comparison = state.get("comparison", {})

    papers_text = ""
    for i, a in enumerate(analyses, 1):
        entities = a.entities or {}
        gaps = a.research_gaps or []
        gaps_text = "; ".join([g["gap"] if isinstance(g, dict) else str(g) for g in gaps[:3]])
        papers_text += (
            f"\nPaper {i}: {a.filename or f'Paper {i}'}\n"
            f"Summary:       {(a.refined_summary or '')[:400]}\n"
            f"Models:        {', '.join(entities.get('models', [])[:6])}\n"
            f"Datasets:      {', '.join(entities.get('datasets', [])[:6])}\n"
            f"Metrics:       {', '.join(entities.get('metrics', [])[:6])}\n"
            f"Methods:       {', '.join(entities.get('methods', [])[:6])}\n"
            f"Quality Score: {a.quality_score or 0:.1f}/10\n"
            f"Key Gaps:      {gaps_text}\n---"
        )

    comp_text = ""
    if comparison:
        comp_text = (
            f"Evolution trends: {comparison.get('evolution_trends', '')[:300]}\n"
            f"Positioning: {comparison.get('positioning', '')[:300]}"
        )

    themes_text = "\n".join([f"- {t['gap'] if isinstance(t, dict) else t}" for t in themes])
    bibliography = state.get("bibliography") or format_bibliography(
        state.get("resolved_references") or []
    )
    refs_context = (
        "\n".join(b["formatted"] for b in bibliography[:15])
        if bibliography
        else "No resolved references available."
    )

    prompt = _REVIEW_PROMPT.format(
        papers_text=papers_text[:4000],
        themes=themes_text or "No themes extracted.",
        comparison=comp_text or "No comparison data available.",
        references_context=refs_context[:2000],
    )

    try:
        llm = _get_llm(state["llm_id"])
        response = llm.invoke(prompt)
        notify_llm_complete()  # ← update _last_call immediately after LLM responds
        record_llm_usage(state["llm_id"], response)

        raw = response.content.strip()
        result = _parse_json_safe(raw)

        review_text = result.get("review_text", "")
        research_gaps_summary = result.get("research_gaps_summary", "")
        future_directions = result.get("future_directions", "")
        overall_quality = float(result.get("overall_quality", 7.0))

        review_text = review_text.replace("[PARA]", "\n\n")
        review_text = _clean_text(review_text)
        research_gaps_summary = _clean_text(research_gaps_summary)
        future_directions = _clean_text(future_directions)

        if len(review_text) < 800 and state["retry_count"] < 2:
            logger.warning(f"[LIT REVIEW] review too short ({len(review_text)} chars) — retrying")
            return {**state, "error": "review too short", "retry_count": state["retry_count"] + 1}

        logger.info(f"[LIT REVIEW] generated {len(review_text)} chars quality={overall_quality}")
        return {
            **state,
            "review_text": review_text,
            "research_gaps_summary": research_gaps_summary,
            "future_directions": future_directions,
            "overall_quality": overall_quality,
            "error": "",
        }

    except Exception as e:
        notify_llm_complete()  # always update even on failure
        logger.warning(f"[LIT REVIEW] generation failed attempt {state['retry_count'] + 1}: {e}")
        return {**state, "error": str(e), "retry_count": state["retry_count"] + 1}


# ── Graph ─────────────────────────────────────────────────────────────────────


def _should_retry(state: LitReviewState) -> str:
    if state.get("error") and state["retry_count"] < 2:
        return "generate_review"
    return END


def _build_graph():
    graph = StateGraph(LitReviewState)
    graph.add_node("extract_themes", _extract_themes_node)
    graph.add_node("generate_review", _generate_review_node)
    graph.set_entry_point("extract_themes")
    graph.add_edge("extract_themes", "generate_review")
    graph.add_conditional_edges(
        "generate_review",
        _should_retry,
        {
            "generate_review": "generate_review",
            END: END,
        },
    )
    return graph.compile()


_graph = _build_graph()


# ── Public API ────────────────────────────────────────────────────────────────


class LiteratureReviewAgent:
    def __init__(self, llm_id: str = "openrouter/free"):
        self.llm_id = llm_id

    async def generate(
        self,
        chat_id: str,
        analyses: List[Any],
        comparison: Optional[Dict[str, Any]] = None,
        resolved_references: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        NOTE: wait_for_llm is called INSIDE each node (sync_wait_for_llm),
        not here. notify_llm_complete() is called after each llm.invoke().
        Do NOT add wait_for_llm here — it would double-count the token budget.
        """
        bibliography = format_bibliography(resolved_references or [])
        initial_state: LitReviewState = {
            "chat_id": chat_id,
            "llm_id": self.llm_id,
            "paper_analyses": analyses,
            "comparison": comparison or {},
            "resolved_references": list(resolved_references or []),
            "bibliography": bibliography,
            "themes": [],
            "review_text": "",
            "research_gaps_summary": "",
            "future_directions": "",
            "overall_quality": 0.0,
            "retry_count": 0,
            "error": "",
        }

        result = await run_in_context(None, lambda: _graph.invoke(initial_state))

        return {
            "themes": result.get("themes", []),
            "review_text": result.get("review_text", ""),
            "research_gaps_summary": result.get("research_gaps_summary", ""),
            "future_directions": result.get("future_directions", ""),
            "overall_quality": result.get("overall_quality", 0.0),
            "bibliography": bibliography,
        }
