"""
orchestrator_agent.py — LangGraph-based orchestrator
Runs all agents in correct order for each paper, then cross-paper agents.
Per-paper agents run in parallel across multiple papers.

── THROTTLING ARCHITECTURE ───────────────────────────────────────────────────
Agents fall into two categories:

SELF-THROTTLING (handle wait + notify internally per node):
  CriticAgent           — each node calls sync_wait_for_llm + notify_llm_complete
  ComparisonAgent       — _compare_node calls sync_wait_for_llm + notify_llm_complete
  LiteratureReviewAgent — each node calls sync_wait_for_llm + notify_llm_complete

PUBLIC-METHOD THROTTLING (call wait_for_llm in public method, ONE call):
  ExtractionAgent    — wait_for_llm in .extract()
  SummarizerAgent    — wait_for_llm in .summarize()
  TripleExtractor    — wait_for_llm in .extract()
  GapDetectionAgent  — wait_for_llm in .detect()

For public-method agents, the orchestrator MUST call notify_llm_complete()
after the await returns — in BOTH the success and except paths.
For self-throttling agents, the orchestrator must NOT call notify_llm_complete().

── PIPELINE STAGES ───────────────────────────────────────────────────────────
Per-paper (parallel across papers):
  Stage 3:  Entity Extraction
  Stage 4:  Two-stage BART+LLM Summarization
  Stage 5:  Critic Self-reflection
  Stage 5b: Hallucination Detection (cross-encoder, no LLM)
  Stage 6:  Triple Extraction → Neo4j
  Stage 6b: Triple Faithfulness Filter (cross-encoder, no LLM)
  Stage 7:  Knowledge Graph Construction
  Stage 8:  Similar Papers (arXiv)
  Stage 9:  Research Gap Detection
  Stage 9b: Gap Evidence Scoring (cross-encoder, no LLM)
  Stage 9c: Graph Evolution Snapshot  ← Contribution 2

Cross-paper (sequential):
  Stage 10: Comparison
  Stage 11: Cross-paper Gap Detection (multi-paper only)
  Stage 12: Literature Review
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple, TypedDict, TypeVar

from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.agents.comparison_agent import ComparisonAgent
from src.research_intelligence_system.agents.critic_agent import CriticAgent
from src.research_intelligence_system.agents.extraction_agent import ExtractionAgent
from src.research_intelligence_system.agents.gap_detection_agent import GapDetectionAgent
from src.research_intelligence_system.agents.hallucination_detector import (
    compute_hallucination_score,
    filter_triples_by_faithfulness,
    score_gap_evidence,
)
from src.research_intelligence_system.agents.literature_review_agent import LiteratureReviewAgent
from src.research_intelligence_system.agents.summarizer_agent import SummarizerAgent
from src.research_intelligence_system.constants import COLLECTION_NAME
from src.research_intelligence_system.core.llm_limiter import notify_llm_complete
from src.research_intelligence_system.ml.model_manager import get_gpu_memory_info
from src.research_intelligence_system.database.job_repository import (
    create_job_stage,
    finish_job_stage,
    get_completed_stage_keys,
    is_job_cancelled,
)
from src.research_intelligence_system.database.paper_repository import (
    create_analysis_run,
    create_stage_run,
    finish_analysis_run,
    finish_stage_run,
    get_chat_references,
    get_comparison,
    get_literature_review,
    get_paper_analyses,
    get_paper_analysis,
    get_paper_references,
    save_comparison,
    save_critic_output,
    save_entities,
    save_gaps,
    save_hallucination,
    save_literature_review,
    save_paper_references,
    save_similar_papers,
    save_summaries,
    save_triples,
    set_analysis_status,
)
from src.research_intelligence_system.knowledge_graph.graph_builder import GraphBuilder
from src.research_intelligence_system.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
)
from src.research_intelligence_system.knowledge_graph.triple_extractor import TripleExtractor
from src.research_intelligence_system.rag.vector_store import _store
from src.research_intelligence_system.tools.arxiv_service import ArxivService
from src.research_intelligence_system.tools.reference_parser import (
    discover_related_papers,
    parse_references_raw,
    resolve_references_batch,
)
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import (
    begin_stage_usage,
    chat_id_var,
    end_stage_usage,
    paper_id_var,
)
from qdrant_client.models import FieldCondition, Filter, MatchValue

logger = get_logger(__name__)
_T = TypeVar("_T")


class JobCancelledError(RuntimeError):
    """Raised cleanly between stages when a user cancels an active analysis job."""


_TRANSIENT_MARKERS = (
    "429",
    "rate limit",
    "too many requests",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "502",
    "503",
    "504",
    "connection reset",
    "connection aborted",
    "connection refused",
)


def _is_transient_error(exc: Exception) -> bool:
    """Return True only for retryable transient network/rate-limit errors."""
    if isinstance(exc, (JobCancelledError, ValueError, TypeError, KeyError)):
        return False
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


async def _retry_transient(
    fn: Callable[[], Awaitable[_T]],
    stage: str,
    max_attempts: int = 3,
    base_delay: float = 0.5,
) -> Tuple[_T, int]:
    """Run an async stage callable with bounded exponential backoff on transient errors."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return await fn(), attempt
        except Exception as exc:
            if attempt >= max_attempts or not _is_transient_error(exc):
                raise
            delay = min(8.0, base_delay * (2 ** (attempt - 1))) + random.uniform(0.05, 0.25)
            logger.warning(
                f"[ORCHESTRATOR] transient failure stage={stage} attempt={attempt}/{max_attempts} "
                f"retrying in {delay:.2f}s: {exc}"
            )
            await asyncio.sleep(delay)


# ── Constants ─────────────────────────────────────────────────────────────────
_ARXIV_DELAY = 5  # seconds between arXiv calls to avoid 429
_QDRANT_LIMIT = 200  # max chunks to fetch per paper


# ── State ─────────────────────────────────────────────────────────────────────
class OrchestratorState(TypedDict):
    chat_id: str
    paper_ids: List[str]
    llm_id: str
    paper_count: int
    results: Dict[str, Any]
    comparison: Dict[str, Any]
    lit_review: Dict[str, Any]
    cross_paper_gaps: Dict[str, Any]
    errors: List[str]
    current_step: str


# ── Helpers ───────────────────────────────────────────────────────────────────
async def _fetch_sections_and_chunks(
    chat_id: str, paper_id: str
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """Fetch chunks for a single paper from Qdrant, returning section texts and provenance chunks."""
    results, _ = await asyncio.to_thread(
        _store.client.scroll,
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[
                FieldCondition(key="metadata.chat_id", match=MatchValue(value=chat_id)),
                FieldCondition(key="metadata.paper_id", match=MatchValue(value=str(paper_id))),
            ]
        ),
        limit=_QDRANT_LIMIT,
        with_payload=True,
        with_vectors=False,
    )

    sections: Dict[str, List[str]] = {
        "abstract": [],
        "introduction": [],
        "methodology": [],
        "results": [],
        "conclusion": [],
        "body": [],
    }
    rich_chunks: List[Dict[str, Any]] = []

    for point in results:
        payload = point.payload or {}
        meta = payload.get("metadata", {}) or {}
        section = meta.get("section", "body")
        content = payload.get("page_content", "")
        if content:
            if meta.get("type") == "table":
                sections.setdefault("tables", []).append(content)
            else:
                sections.setdefault(section, []).append(content)
            page_num = (
                int(meta["page_number"])
                if meta.get("page_number") is not None
                else (int(meta["page"]) + 1 if meta.get("page") is not None else 1)
            )
            rich_chunks.append(
                {
                    "text": content,
                    "page": page_num,
                    "chunk_id": str(meta.get("chunk_id") or ""),
                    "paper_id": str(meta.get("paper_id") or paper_id),
                }
            )

    return {k: " ".join(v)[:3000] for k, v in sections.items() if v}, rich_chunks


async def _fetch_sections(chat_id: str, paper_id: str) -> Dict[str, str]:
    """Fetch chunks for a single paper from Qdrant and group by section."""
    sections, _ = await _fetch_sections_and_chunks(chat_id, paper_id)
    return sections


_ORIG_FETCH_SECTIONS = _fetch_sections


async def _fetch_similar_papers(
    entities: Dict[str, Any],
    filename: str,
    resolved_references: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict]:
    """Discover related papers across arXiv, OpenAlex, and Semantic Scholar."""
    try:
        discovered = await discover_related_papers(
            entities=entities,
            title=str(entities.get("title") or filename or ""),
            resolved_references=resolved_references,
            max_results=8,
            per_source=5,
        )
        if discovered:
            await asyncio.sleep(_ARXIV_DELAY)
            return discovered
    except Exception as e:
        logger.warning(f"[ORCHESTRATOR] multi-source discovery failed (falling back): {e}")
    try:
        similar = await ArxivService().search_by_entities(
            models=entities.get("models", []),
            datasets=entities.get("datasets", []),
            methods=entities.get("methods", []),
            tasks=entities.get("tasks", []),
            title=entities.get("title", filename or ""),
            max_results=5,
        )
        await asyncio.sleep(_ARXIV_DELAY)
        return similar
    except Exception as e:
        logger.warning(f"[ORCHESTRATOR] arXiv search failed (non-fatal): {e}")
        return []


async def _check_cancelled(
    db: Optional[AsyncSession],
    db_lock: asyncio.Lock,
    job_id: Optional[str],
) -> bool:
    if not job_id:
        return False
    try:
        from src.research_intelligence_system.services.redis_service import get_redis

        r = await get_redis()
        if await r.exists(f"job:cancel:{job_id}"):
            return True
    except Exception:
        pass
    if db is not None:
        try:
            async with db_lock:
                return await is_job_cancelled(db, job_id)
        except Exception:
            return False
    return False


# ── Per-paper pipeline ────────────────────────────────────────────────────────
async def _execute_tracked_stage(
    db: Optional[AsyncSession],
    db_lock: asyncio.Lock,
    run_id: Optional[str],
    chat_id: str,
    stage: str,
    fn: Callable[[], Awaitable[_T]],
    paper_id: Optional[str] = None,
    non_fatal: bool = False,
    default: Any = None,
    job_id: Optional[str] = None,
    completed_keys: Optional[Set[Tuple[Optional[str], str]]] = None,
    skip_value: Optional[Callable[[], Awaitable[Any]]] = None,
    output_pointer: Optional[str] = None,
    retry_on_transient: bool = True,
) -> Any:
    """Execute one pipeline stage with checkpoint resume, transient retries, and cancel checks."""
    if await _check_cancelled(db, db_lock, job_id):
        raise JobCancelledError(f"Job cancelled before stage '{stage}'.")

    if completed_keys is not None and (paper_id, stage) in completed_keys:
        logger.info(f"[ORCHESTRATOR] skipping completed stage={stage} paper_id={paper_id}")
        if job_id and db is not None:
            try:
                async with db_lock:
                    await create_job_stage(
                        db,
                        job_id=job_id,
                        chat_id=chat_id,
                        stage=stage,
                        paper_id=paper_id,
                        status="skipped",
                        attempts=0,
                        output_pointer=output_pointer,
                    )
            except Exception as track_err:
                logger.warning(f"[JOB STAGE] skip record failed ({stage}): {track_err}")
        if skip_value is not None:
            return await skip_value()
        return default

    stage_row_id: Optional[str] = None
    if run_id and db is not None:
        try:
            async with db_lock:
                sr = await create_stage_run(db, run_id, chat_id, stage, paper_id=paper_id)
                stage_row_id = str(sr.id)
        except Exception as track_err:
            logger.warning(f"[OBSERVABILITY] create_stage_run failed ({stage}): {track_err}")

    job_stage_id: Optional[str] = None
    if job_id and db is not None:
        try:
            async with db_lock:
                js = await create_job_stage(
                    db,
                    job_id=job_id,
                    chat_id=chat_id,
                    stage=stage,
                    paper_id=paper_id,
                    status="running",
                )
                job_stage_id = str(js.id)
        except Exception as track_err:
            logger.warning(f"[JOB STAGE] create_job_stage failed ({stage}): {track_err}")

    usage_tok = begin_stage_usage()
    t0 = time.monotonic()
    stage_status = "complete"
    job_stage_status = "succeeded"
    stage_error: Optional[str] = None
    attempts_used = 1
    try:
        if retry_on_transient:
            result, attempts_used = await _retry_transient(fn, stage=stage)
        else:
            result = await fn()
        return result
    except Exception as exc:
        stage_status = "failed"
        job_stage_status = "failed"
        stage_error = str(exc)
        if non_fatal and not isinstance(exc, JobCancelledError):
            logger.warning(f"[ORCHESTRATOR] {stage} failed (non-fatal): {exc}")
            return default
        raise
    finally:
        duration_ms = (time.monotonic() - t0) * 1000.0
        usage = end_stage_usage(usage_tok)
        try:
            vram = get_gpu_memory_info()
            if vram.get("cuda_available"):
                logger.info(
                    f"[VRAM] stage={stage} alloc={vram['allocated_mb']}MB "
                    f"peak={vram['max_allocated_mb']}MB free={vram['free_mb']}MB"
                )
        except Exception:
            pass
        if stage_row_id and db is not None:
            try:
                async with db_lock:
                    await finish_stage_run(
                        db,
                        stage_id=stage_row_id,
                        status=stage_status,
                        duration_ms=duration_ms,
                        model_name=usage.get("model_name"),
                        input_tokens=usage.get("input_tokens"),
                        output_tokens=usage.get("output_tokens"),
                        total_tokens=usage.get("total_tokens"),
                        error=stage_error,
                    )
            except Exception as track_err:
                logger.warning(f"[OBSERVABILITY] finish_stage_run failed ({stage}): {track_err}")
        if job_stage_id and db is not None:
            try:
                async with db_lock:
                    await finish_job_stage(
                        db,
                        stage_id=job_stage_id,
                        status=job_stage_status,
                        duration_ms=duration_ms,
                        attempts=attempts_used,
                        output_pointer=output_pointer if job_stage_status == "succeeded" else None,
                        error=stage_error,
                    )
            except Exception as track_err:
                logger.warning(f"[JOB STAGE] finish_job_stage failed ({stage}): {track_err}")


async def _run_single_paper(
    chat_id: str,
    paper_id: str,
    llm_id: str,
    db: AsyncSession,
    run_id: Optional[str] = None,
    db_lock: Optional[asyncio.Lock] = None,
    job_id: Optional[str] = None,
    completed_keys: Optional[Set[Tuple[Optional[str], str]]] = None,
) -> Dict[str, Any]:
    """
    Full per-paper agent pipeline (Stages 3–9c).

    Throttling contract:
      PUBLIC-METHOD agents: orchestrator calls notify_llm_complete() after await,
                            in BOTH success and except paths.
      SELF-THROTTLING agents: orchestrator never calls notify_llm_complete().
    """
    lock = db_lock or asyncio.Lock()
    paper_tok = paper_id_var.set(paper_id)
    t0 = time.monotonic()
    logger.info(f"[ORCHESTRATOR] starting paper_id={paper_id}")
    async with lock:
        await set_analysis_status(db, paper_id, "running")

    entities = {}
    gap_result: Optional[Dict] = None

    try:
        async with lock:
            paper = await get_paper_analysis(db, paper_id)
        if not paper:
            raise ValueError(f"PaperAnalysis not found: {paper_id}")

        rich_chunks: List[Dict[str, Any]] = []
        if _fetch_sections is _ORIG_FETCH_SECTIONS:
            sections_text, rich_chunks = await _fetch_sections_and_chunks(chat_id, paper_id)
        else:
            sections_text = await _fetch_sections(chat_id, paper_id)
        if not sections_text:
            raise ValueError(
                f"No sections found in Qdrant for chat_id={chat_id} paper_id={paper_id}"
            )

        chunks = list(sections_text.values())
        hallucination_chunks = rich_chunks or chunks

        async def _reload_paper():
            async with lock:
                refreshed = await get_paper_analysis(db, paper_id)
            return refreshed or paper

        # ── Stage 3: Entity Extraction ────────────────────────────────────────
        async def _stage_extraction() -> Dict[str, Any]:
            logger.info(f"[ORCHESTRATOR] extraction paper_id={paper_id}")
            t = time.monotonic()
            try:
                ext = await ExtractionAgent(llm_id=llm_id).extract(paper_id, sections_text)
            except Exception as e:
                raise RuntimeError(f"Extraction failed: {e}") from e
            finally:
                notify_llm_complete()
            async with lock:
                await save_entities(db, paper_id, ext)
            logger.info(
                f"[ORCHESTRATOR] extraction done ({time.monotonic() - t:.1f}s) "
                f"entities={sum(len(v) for v in ext.values() if isinstance(v, list))}"
            )
            return ext

        entities = await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "entity_extraction",
            _stage_extraction,
            paper_id=paper_id,
            job_id=job_id,
            completed_keys=completed_keys,
            skip_value=lambda: _async_get_attr(_reload_paper(), "entities", {}),
            output_pointer=f"paper_analyses:{paper_id}:entities",
        )

        # ── Stage 4: Two-stage Summarization ─────────────────────────────────
        async def _stage_summarization() -> Dict[str, str]:
            logger.info(f"[ORCHESTRATOR] summarization paper_id={paper_id}")
            t = time.monotonic()
            try:
                sums = await SummarizerAgent(llm_id=llm_id).summarize(
                    paper_id, sections_text, entities
                )
            except Exception as e:
                raise RuntimeError(f"Summarization failed: {e}") from e
            finally:
                notify_llm_complete()
            async with lock:
                await save_summaries(db, paper_id, sums)
            logger.info(f"[ORCHESTRATOR] summarization done ({time.monotonic() - t:.1f}s)")
            return sums

        summaries = await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "summarization",
            _stage_summarization,
            paper_id=paper_id,
            job_id=job_id,
            completed_keys=completed_keys,
            skip_value=lambda: _async_get_attr(_reload_paper(), "summaries", {}),
            output_pointer=f"paper_analyses:{paper_id}:summaries",
        )

        # ── Stage 5: Critic Self-reflection ───────────────────────────────────
        # SELF-THROTTLING — do NOT call notify_llm_complete() here.
        async def _stage_critic() -> Dict[str, Any]:
            logger.info(f"[ORCHESTRATOR] critic paper_id={paper_id}")
            t = time.monotonic()
            critic_summaries = {
                **summaries,
                "overall": summaries.get("comprehensive", summaries.get("overall", "")),
            }
            res = await CriticAgent(llm_id=llm_id).evaluate(
                paper_id,
                critic_summaries,
                entities,
                chunks=chunks,
            )
            async with lock:
                await save_critic_output(
                    db,
                    paper_id,
                    refined_summary=res["refined_summary"],
                    quality_score=res["quality_score"],
                    missing_entities=res["missing_entities"],
                    critic_validated=res["critic_validated"],
                )
            logger.info(
                f"[ORCHESTRATOR] critic done ({time.monotonic() - t:.1f}s) "
                f"score={res['quality_score']}"
            )
            return res

        async def _skip_critic() -> Dict[str, Any]:
            p = await _reload_paper()
            return {
                "refined_summary": p.refined_summary or summaries.get("comprehensive", ""),
                "quality_score": float(p.quality_score or 0.0),
                "missing_entities": list(p.missing_entities or []),
                "critic_validated": bool(p.critic_validated),
            }

        critic_result = await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "critic",
            _stage_critic,
            paper_id=paper_id,
            job_id=job_id,
            completed_keys=completed_keys,
            skip_value=_skip_critic,
            output_pointer=f"paper_analyses:{paper_id}:refined_summary",
        )

        # ── Stage 5b: Hallucination Detection ────────────────────────────────
        # Cross-encoder only — no LLM, no throttling.
        async def _stage_hallucination() -> None:
            logger.info(f"[ORCHESTRATOR] hallucination detection paper_id={paper_id}")
            t = time.monotonic()
            hall_result = await compute_hallucination_score(
                summary=critic_result["refined_summary"],
                chunks=hallucination_chunks,
            )
            async with lock:
                await save_hallucination(
                    db,
                    paper_id,
                    hallucination_score=hall_result["hallucination_score"],
                    faithfulness_score=hall_result["faithfulness_score"],
                    hallucinated_sentences=hall_result["hallucinated_sentences"],
                    summary_sentence_support=hall_result.get("sentence_details", []),
                )
            logger.info(
                f"[HALLUCINATION] sentences={hall_result.get('total_sentences', 0)} "
                f"supported={hall_result.get('supported_count', 0)} "
                f"hallucinated={hall_result.get('hallucinated_count', 0)} "
                f"rate={hall_result['hallucination_score']:.2f} "
                f"({time.monotonic() - t:.1f}s)"
            )

        await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "hallucination_detection",
            _stage_hallucination,
            paper_id=paper_id,
            non_fatal=True,
            job_id=job_id,
            completed_keys=completed_keys,
            output_pointer=f"paper_analyses:{paper_id}:hallucination",
        )

        # ── Stage 6: Triple Extraction ────────────────────────────────────────
        async def _stage_triples() -> List[Dict]:
            logger.info(f"[ORCHESTRATOR] triples paper_id={paper_id}")
            t = time.monotonic()
            try:
                extracted = await TripleExtractor(llm_id=llm_id).extract(
                    paper_id, sections_text, entities
                )
            finally:
                notify_llm_complete()
            logger.info(
                f"[ORCHESTRATOR] triples done ({time.monotonic() - t:.1f}s) count={len(extracted)}"
            )
            return extracted

        triples_skipped = (
            completed_keys is not None and (paper_id, "triple_extraction") in completed_keys
        )
        triples = await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "triple_extraction",
            _stage_triples,
            paper_id=paper_id,
            non_fatal=True,
            default=[],
            job_id=job_id,
            completed_keys=completed_keys,
            skip_value=lambda: _async_get_attr(_reload_paper(), "triples", []),
            output_pointer=f"knowledge_triples:{paper_id}",
        )

        # ── Stage 6b: Triple Faithfulness Filter + Persistence ────────────────
        # Filter BEFORE persisting so KnowledgeTriple (is_supported=True/False)
        # and PaperAnalysis.triples (supported only) stay consistent.
        all_triples: List[Dict] = []
        triple_filter_skipped = (
            completed_keys is not None and (paper_id, "triple_filter") in completed_keys
        )
        if triples and not triple_filter_skipped:

            async def _stage_triple_filter() -> Tuple[List[Dict], List[Dict]]:
                logger.info(f"[ORCHESTRATOR] triple faithfulness filter paper_id={paper_id}")
                t = time.monotonic()
                triple_result = await filter_triples_by_faithfulness(triples, chunks)
                kept = triple_result["filtered_triples"]
                all_tr = triple_result.get("all_triples", kept)
                logger.info(
                    f"[TRIPLE FILTER] kept={triple_result['kept_count']} "
                    f"removed={triple_result['removed_count']} "
                    f"faithfulness={triple_result.get('faithfulness_rate', 1.0):.2f} "
                    f"({time.monotonic() - t:.1f}s)"
                )
                return kept, all_tr

            filtered_pair = await _execute_tracked_stage(
                db,
                lock,
                run_id,
                chat_id,
                "triple_filter",
                _stage_triple_filter,
                paper_id=paper_id,
                non_fatal=True,
                default=None,
                job_id=job_id,
                completed_keys=completed_keys,
                output_pointer=f"knowledge_triples:{paper_id}",
            )
            if filtered_pair is not None:
                triples, all_triples = filtered_pair
            else:
                all_triples = [{**tr, "is_supported": True} for tr in triples]
                triples = all_triples
        elif triple_filter_skipped:
            await _execute_tracked_stage(
                db,
                lock,
                run_id,
                chat_id,
                "triple_filter",
                _noop_coro,
                paper_id=paper_id,
                non_fatal=True,
                default=None,
                job_id=job_id,
                completed_keys=completed_keys,
                output_pointer=f"knowledge_triples:{paper_id}",
            )

        if not (triples_skipped and triple_filter_skipped):
            async with lock:
                await save_triples(db, paper_id, chat_id, all_triples)

        # ── Stage 7: Knowledge Graph Construction ────────────────────────────
        async def _stage_kg() -> None:
            logger.info(f"[ORCHESTRATOR] building graph paper_id={paper_id}")
            t = time.monotonic()
            await GraphBuilder().build(
                chat_id,
                paper_id,
                entities,
                triples,
                filename=paper.filename or "",
            )
            logger.info(f"[ORCHESTRATOR] graph built ({time.monotonic() - t:.1f}s)")

        await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "knowledge_graph",
            _stage_kg,
            paper_id=paper_id,
            non_fatal=True,
            job_id=job_id,
            completed_keys=completed_keys,
            output_pointer=f"neo4j:{chat_id}:{paper_id}",
        )

        # ── Stage 7b: Reference Parsing, Resolution & Citation Graph ─────────
        async def _stage_references() -> List[Dict[str, Any]]:
            raw_refs = str(getattr(paper, "references_raw", "") or "")
            if not raw_refs.strip():
                return []
            t = time.monotonic()
            parsed = parse_references_raw(raw_refs)
            if not parsed:
                return []
            uploaded_meta: List[Dict[str, Any]] = []
            if db is not None:
                try:
                    async with lock:
                        all_papers = await get_paper_analyses(db, chat_id)
                    for ap in all_papers:
                        ents = ap.entities if isinstance(ap.entities, dict) else {}
                        uploaded_meta.append(
                            {
                                "paper_id": str(ap.id),
                                "filename": ap.filename or "",
                                "title": ents.get("title") or ap.filename or "",
                                "doi": ents.get("doi") or "",
                                "arxiv_id": ents.get("arxiv_id") or "",
                            }
                        )
                except Exception as exc:
                    logger.warning(f"[REFS] failed loading sibling papers for cross-link: {exc}")

            batch = await resolve_references_batch(
                parsed,
                uploaded_papers=uploaded_meta,
                self_paper_id=paper_id,
            )
            refs = batch["references"]
            if db is not None:
                async with lock:
                    await save_paper_references(db, paper_id, chat_id, refs)
            try:
                await GraphBuilder().build_citations(chat_id, paper_id, refs)
            except Exception as exc:
                logger.warning(f"[REFS] Neo4j citation graph write failed (non-fatal): {exc}")
            logger.info(
                f"[ORCHESTRATOR] references done ({time.monotonic() - t:.1f}s) "
                f"resolved={batch['resolved_count']}/{len(refs)}"
            )
            return refs

        async def _skip_references() -> List[Dict[str, Any]]:
            if db is None:
                return []
            try:
                async with lock:
                    rows = await get_paper_references(db, paper_id)
                return [
                    {
                        "title": r.title,
                        "doi": r.doi,
                        "arxiv_id": r.arxiv_id,
                        "external_id": r.external_id,
                        "resolved": r.resolved,
                        "resolved_source": r.resolved_source,
                        "linked_paper_id": str(r.linked_paper_id) if r.linked_paper_id else None,
                    }
                    for r in rows
                ]
            except Exception:
                return []

        resolved_refs = await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "reference_resolution",
            _stage_references,
            paper_id=paper_id,
            non_fatal=True,
            default=[],
            job_id=job_id,
            completed_keys=completed_keys,
            skip_value=_skip_references,
            output_pointer=f"paper_references:{paper_id}",
        )

        # ── Stage 8: Related Papers (arXiv + OpenAlex + Semantic Scholar) ────
        async def _stage_similar() -> List[Dict]:
            logger.info(f"[ORCHESTRATOR] fetching similar papers paper_id={paper_id}")
            t = time.monotonic()
            sim = await _fetch_similar_papers(
                entities,
                paper.filename or "",
                resolved_references=resolved_refs,
            )
            async with lock:
                await save_similar_papers(db, paper_id, sim)
            logger.info(
                f"[ORCHESTRATOR] similar papers done ({time.monotonic() - t:.1f}s) count={len(sim)}"
            )
            return sim

        similar = await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "similar_papers",
            _stage_similar,
            paper_id=paper_id,
            job_id=job_id,
            completed_keys=completed_keys,
            skip_value=lambda: _async_get_attr(_reload_paper(), "similar_papers", []),
            output_pointer=f"paper_analyses:{paper_id}:similar_papers",
        )

        # ── Stage 9: Research Gap Detection ──────────────────────────────────
        async def _stage_gap_detection() -> Dict[str, Any]:
            logger.info(f"[ORCHESTRATOR] gap detection paper_id={paper_id}")
            t = time.monotonic()
            try:
                res = await GapDetectionAgent(llm_id=llm_id).detect(
                    chat_id=chat_id,
                    paper_id=paper_id,
                    entities=entities,
                    similar_papers=similar,
                )
            finally:
                notify_llm_complete()
            async with lock:
                await save_gaps(
                    db,
                    paper_id,
                    research_gaps=res["research_gaps"],
                    missing_edges=res["missing_edges"],
                    future_directions=res["future_directions"],
                    novelty_score=res["novelty_score"],
                )
            logger.info(
                f"[ORCHESTRATOR] gap detection done ({time.monotonic() - t:.1f}s) "
                f"gaps={len(res['research_gaps'])} "
                f"novelty={res['novelty_score']}"
            )
            return res

        async def _skip_gaps() -> Optional[Dict[str, Any]]:
            p = await _reload_paper()
            if not p.research_gaps and not p.future_directions:
                return None
            return {
                "research_gaps": list(p.research_gaps or []),
                "missing_edges": list(p.missing_edges or []),
                "future_directions": list(p.future_directions or []),
                "novelty_score": float(p.novelty_score or 0.0),
            }

        gap_result = await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "gap_detection",
            _stage_gap_detection,
            paper_id=paper_id,
            non_fatal=True,
            default=None,
            job_id=job_id,
            completed_keys=completed_keys,
            skip_value=_skip_gaps,
            output_pointer=f"paper_analyses:{paper_id}:research_gaps",
        )

        # ── Stage 9b: Gap Evidence Scoring ───────────────────────────────────
        # Cross-encoder only — no LLM, no throttling.
        if gap_result:

            async def _stage_gap_scoring() -> None:
                logger.info(f"[ORCHESTRATOR] gap evidence scoring paper_id={paper_id}")
                t = time.monotonic()
                gap_scored = await score_gap_evidence(gap_result["research_gaps"], chunks)
                gap_result["research_gaps"] = gap_scored["scored_gaps"]
                logger.info(
                    f"[GAP FILTER] scored={len(gap_scored['scored_gaps'])} "
                    f"low_confidence={gap_scored['low_confidence_count']} "
                    f"({time.monotonic() - t:.1f}s)"
                )
                async with lock:
                    await save_gaps(
                        db,
                        paper_id,
                        research_gaps=gap_result["research_gaps"],
                        missing_edges=gap_result["missing_edges"],
                        future_directions=gap_result["future_directions"],
                        novelty_score=gap_result["novelty_score"],
                    )

            await _execute_tracked_stage(
                db,
                lock,
                run_id,
                chat_id,
                "gap_scoring",
                _stage_gap_scoring,
                paper_id=paper_id,
                non_fatal=True,
                job_id=job_id,
                completed_keys=completed_keys,
                output_pointer=f"paper_analyses:{paper_id}:research_gaps",
            )

        # ── Stage 9c: Graph Evolution Snapshot ───────────────────────────────
        # Contribution 2: records graph state for KG evolution tracking.
        # Always non-fatal — must never block pipeline completion.
        async def _stage_graph_evolution() -> None:
            logger.info(f"[ORCHESTRATOR] graph evolution snapshot paper_id={paper_id}")
            paper_year = int(entities.get("year") or 0)
            current_gaps = gap_result["research_gaps"] if gap_result else []
            async with lock:
                await GraphEvolutionTracker().snapshot(
                    db=db,
                    chat_id=chat_id,
                    paper_id=paper_id,
                    paper_year=paper_year,
                    gaps=current_gaps,
                )

        await _execute_tracked_stage(
            db,
            lock,
            run_id,
            chat_id,
            "graph_evolution",
            _stage_graph_evolution,
            paper_id=paper_id,
            non_fatal=True,
            job_id=job_id,
            completed_keys=completed_keys,
            output_pointer=f"graph_snapshots:{chat_id}:{paper_id}",
        )

        # ── Done ──────────────────────────────────────────────────────────────
        async with lock:
            await set_analysis_status(db, paper_id, "complete")
        elapsed = time.monotonic() - t0
        logger.info(f"[ORCHESTRATOR] paper_id={paper_id} complete ({elapsed:.1f}s total)")

        return {
            "paper_id": paper_id,
            "entities": entities,
            "summaries": summaries,
            "critic_result": critic_result,
            "triples": triples,
            "gap_result": gap_result,
            "status": "complete",
        }

    except JobCancelledError:
        logger.info(f"[ORCHESTRATOR] paper_id={paper_id} cancelled")
        async with lock:
            await set_analysis_status(db, paper_id, "failed", "Cancelled by user.")
        raise
    except Exception as e:
        logger.error(f"[ORCHESTRATOR] paper_id={paper_id} failed: {e}", exc_info=True)
        async with lock:
            await set_analysis_status(db, paper_id, "failed", str(e))
        return {"paper_id": paper_id, "status": "failed", "error": str(e)}
    finally:
        paper_id_var.reset(paper_tok)


async def _async_get_attr(coro: Awaitable[Any], attr: str, default: Any) -> Any:
    obj = await coro
    val = getattr(obj, attr, None)
    return val if val is not None else default


async def _noop_coro() -> None:
    return None


# ── Orchestrator nodes ────────────────────────────────────────────────────────
def _detect_task_node(state: OrchestratorState) -> OrchestratorState:
    count = len(state["paper_ids"])
    task = "single_paper_with_web" if count == 1 else "multi_paper_comparison"
    logger.info(f"[ORCHESTRATOR] task={task} papers={count}")
    return {**state, "paper_count": count, "current_step": task}


async def _run_per_paper_node(
    state: OrchestratorState,
    db: AsyncSession,
    run_id: Optional[str] = None,
    db_lock: Optional[asyncio.Lock] = None,
    job_id: Optional[str] = None,
    completed_keys: Optional[Set[Tuple[Optional[str], str]]] = None,
) -> OrchestratorState:
    """Run all per-paper pipelines in parallel."""
    lock = db_lock or asyncio.Lock()
    logger.info(f"[ORCHESTRATOR] running {state['paper_count']} papers in parallel")

    results_list = await asyncio.gather(
        *[
            _run_single_paper(
                chat_id=state["chat_id"],
                paper_id=pid,
                llm_id=state["llm_id"],
                db=db,
                run_id=run_id,
                db_lock=lock,
                job_id=job_id,
                completed_keys=completed_keys,
            )
            for pid in state["paper_ids"]
        ],
        return_exceptions=True,
    )

    results: Dict[str, Any] = {}
    errors = list(state.get("errors", []))

    for r in results_list:
        if isinstance(r, JobCancelledError):
            raise r
        if isinstance(r, Exception):
            errors.append(str(r))
        elif isinstance(r, dict) and r.get("status") != "failed":
            results[r["paper_id"]] = r
        elif isinstance(r, dict):
            errors.append(r.get("error", "unknown failure"))

    return {**state, "results": results, "errors": errors}


async def _run_comparison_node(
    state: OrchestratorState,
    db: AsyncSession,
    run_id: Optional[str] = None,
    db_lock: Optional[asyncio.Lock] = None,
    job_id: Optional[str] = None,
    completed_keys: Optional[Set[Tuple[Optional[str], str]]] = None,
) -> OrchestratorState:
    """
    Cross-paper comparison (Stage 10).
    ComparisonAgent is SELF-THROTTLING — do NOT call notify_llm_complete() here.
    """
    lock = db_lock or asyncio.Lock()

    async def _stage_comparison() -> Dict[str, Any]:
        logger.info(f"[ORCHESTRATOR] comparison type={state['current_step']}")
        t = time.monotonic()
        analyses = await get_paper_analyses(db, state["chat_id"])
        comparison = await ComparisonAgent(llm_id=state["llm_id"]).compare(
            chat_id=state["chat_id"],
            paper_analyses=analyses,
            use_web=len(analyses) == 1,
        )
        await save_comparison(
            db,
            chat_id=state["chat_id"],
            paper_ids=[str(a.id) for a in analyses],
            comparison_type="web_augmented" if len(analyses) == 1 else "direct",
            comparison_table=comparison.get("comparison_table", {}),
            ranking=comparison.get("ranking", ""),
            evolution_trends=comparison.get("evolution_trends", ""),
            positioning=comparison.get("positioning", ""),
            web_papers_used=comparison.get("web_papers_used", []),
        )
        logger.info(f"[ORCHESTRATOR] comparison done ({time.monotonic() - t:.1f}s)")
        return comparison

    async def _skip_comparison() -> Dict[str, Any]:
        comp = await get_comparison(db, state["chat_id"])
        if not comp:
            return {}
        return {
            "comparison_table": comp.comparison_table or {},
            "ranking": comp.ranking or "",
            "evolution_trends": comp.evolution_trends or "",
            "positioning": comp.positioning or "",
            "web_papers_used": comp.web_papers_used or [],
        }

    comparison = await _execute_tracked_stage(
        db,
        lock,
        run_id,
        state["chat_id"],
        "comparison",
        _stage_comparison,
        non_fatal=True,
        default={},
        job_id=job_id,
        completed_keys=completed_keys,
        skip_value=_skip_comparison,
        output_pointer=f"paper_comparisons:{state['chat_id']}",
    )
    return {**state, "comparison": comparison}


async def _run_cross_paper_gaps_node(
    state: OrchestratorState,
    db: AsyncSession,
    run_id: Optional[str] = None,
    db_lock: Optional[asyncio.Lock] = None,
    job_id: Optional[str] = None,
    completed_keys: Optional[Set[Tuple[Optional[str], str]]] = None,
) -> OrchestratorState:
    """Cross-paper gap detection (Stage 11) — multi-paper only."""
    if state["paper_count"] < 2:
        return {**state, "cross_paper_gaps": {}}

    lock = db_lock or asyncio.Lock()

    async def _stage_cross_gaps() -> Dict[str, Any]:
        logger.info("[ORCHESTRATOR] cross-paper gap detection")
        t = time.monotonic()
        from src.research_intelligence_system.agents.cross_paper_gap_detection import (
            detect_cross_paper_gaps,
        )

        analyses = await get_paper_analyses(db, state["chat_id"])
        result = await detect_cross_paper_gaps(
            chat_id=state["chat_id"],
            paper_analyses=analyses,
            llm_id=state["llm_id"],
        )
        logger.info(
            f"[CROSS GAP] {len(result.get('cross_paper_gaps', []))} gaps found "
            f"({time.monotonic() - t:.1f}s)"
        )
        return result

    async def _skip_cross_gaps() -> Dict[str, Any]:
        lr = await get_literature_review(db, state["chat_id"])
        if not lr:
            return {}
        return {
            "cross_paper_gaps": lr.cross_paper_gaps or [],
            "field_level_insight": lr.field_level_insight or "",
            "overall_novelty_score": lr.cross_paper_novelty or 0.0,
        }

    result = await _execute_tracked_stage(
        db,
        lock,
        run_id,
        state["chat_id"],
        "cross_paper_gaps",
        _stage_cross_gaps,
        non_fatal=True,
        default={},
        job_id=job_id,
        completed_keys=completed_keys,
        skip_value=_skip_cross_gaps,
        output_pointer=f"literature_reviews:{state['chat_id']}:cross_gaps",
    )
    return {**state, "cross_paper_gaps": result}


async def _run_literature_review_node(
    state: OrchestratorState,
    db: AsyncSession,
    run_id: Optional[str] = None,
    db_lock: Optional[asyncio.Lock] = None,
    job_id: Optional[str] = None,
    completed_keys: Optional[Set[Tuple[Optional[str], str]]] = None,
) -> OrchestratorState:
    """
    Literature review (Stage 12).
    LiteratureReviewAgent is SELF-THROTTLING — do NOT call notify_llm_complete() here.
    """
    lock = db_lock or asyncio.Lock()

    async def _stage_lit_review() -> Dict[str, Any]:
        logger.info("[ORCHESTRATOR] literature review")
        t = time.monotonic()
        analyses = await get_paper_analyses(db, state["chat_id"])
        ref_dicts: List[Dict[str, Any]] = []
        if db is not None:
            try:
                ref_rows = await get_chat_references(db, state["chat_id"])
                ref_dicts = [
                    {
                        "title": r.title,
                        "authors": r.authors or [],
                        "year": r.year,
                        "venue": r.venue,
                        "doi": r.doi,
                        "arxiv_id": r.arxiv_id,
                        "url": r.url,
                        "resolved": r.resolved,
                        "resolved_source": r.resolved_source,
                    }
                    for r in ref_rows
                ]
            except Exception as exc:
                logger.debug(f"[ORCHESTRATOR] skipping chat refs in lit review: {exc}")
        lit_review = await LiteratureReviewAgent(llm_id=state["llm_id"]).generate(
            chat_id=state["chat_id"],
            analyses=analyses,
            comparison=state.get("comparison", {}),
            resolved_references=ref_dicts,
        )
        await save_literature_review(
            db,
            chat_id=state["chat_id"],
            paper_ids=[str(a.id) for a in analyses],
            themes=lit_review.get("themes", []),
            review_text=lit_review.get("review_text", ""),
            research_gaps_summary=lit_review.get("research_gaps_summary", ""),
            future_directions=lit_review.get("future_directions", ""),
            overall_quality=lit_review.get("overall_quality", 0.0),
            cross_paper_gaps=state["cross_paper_gaps"].get("cross_paper_gaps", []),
            field_level_insight=state["cross_paper_gaps"].get("field_level_insight", ""),
            cross_paper_novelty=state["cross_paper_gaps"].get("overall_novelty_score", 0.0),
            bibliography=lit_review.get("bibliography", []),
        )
        logger.info(
            f"[ORCHESTRATOR] literature review done ({time.monotonic() - t:.1f}s) "
            f"quality={lit_review.get('overall_quality', 0.0)}"
        )
        return lit_review

    async def _skip_lit_review() -> Dict[str, Any]:
        lr = await get_literature_review(db, state["chat_id"])
        if not lr:
            return {}
        return {
            "themes": lr.themes or [],
            "review_text": lr.review_text or "",
            "research_gaps_summary": lr.research_gaps_summary or "",
            "future_directions": lr.future_directions or "",
            "overall_quality": float(lr.overall_quality or 0.0),
        }

    lit_review = await _execute_tracked_stage(
        db,
        lock,
        run_id,
        state["chat_id"],
        "literature_review",
        _stage_lit_review,
        non_fatal=True,
        default={},
        job_id=job_id,
        completed_keys=completed_keys,
        skip_value=_skip_lit_review,
        output_pointer=f"literature_reviews:{state['chat_id']}",
    )
    return {**state, "lit_review": lit_review}


# ── Public API ────────────────────────────────────────────────────────────────
class OrchestratorAgent:
    def __init__(self, llm_id: str = "openrouter/free"):
        self.llm_id = llm_id

    async def run_full_analysis(
        self,
        chat_id: str,
        paper_ids: List[str],
        db: AsyncSession,
        resume: bool = True,
        force: bool = False,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Full analysis pipeline for one or more papers.
        Supports idempotent stage checkpointing (resume/force) and cooperative cancellation.
        """
        chat_tok = chat_id_var.set(chat_id)
        db_lock = asyncio.Lock()
        t0 = time.monotonic()
        logger.info(
            f"[ORCHESTRATOR] full analysis "
            f"chat_id={chat_id} papers={len(paper_ids)} resume={resume} force={force}"
        )

        completed_keys: Optional[Set[Tuple[Optional[str], str]]] = None
        if job_id is not None and db is not None and resume and not force:
            try:
                completed_keys = await get_completed_stage_keys(db, chat_id)
            except Exception as exc:
                logger.warning(f"[ORCHESTRATOR] failed loading completed stage checkpoints: {exc}")
                completed_keys = None

        run_id: Optional[str] = None
        if db is not None:
            try:
                run = await create_analysis_run(db, chat_id, self.llm_id)
                run_id = str(run.id)
            except Exception as track_err:
                logger.warning(f"[OBSERVABILITY] create_analysis_run failed: {track_err}")

        state: OrchestratorState = {
            "chat_id": chat_id,
            "paper_ids": paper_ids,
            "llm_id": self.llm_id,
            "paper_count": len(paper_ids),
            "results": {},
            "comparison": {},
            "lit_review": {},
            "cross_paper_gaps": {},
            "errors": [],
            "current_step": "init",
        }

        run_status = "complete"
        run_error = ""
        try:
            state = _detect_task_node(state)
            state = await _run_per_paper_node(
                state,
                db,
                run_id=run_id,
                db_lock=db_lock,
                job_id=job_id,
                completed_keys=completed_keys,
            )
            state = await _run_comparison_node(
                state,
                db,
                run_id=run_id,
                db_lock=db_lock,
                job_id=job_id,
                completed_keys=completed_keys,
            )
            state = await _run_cross_paper_gaps_node(
                state,
                db,
                run_id=run_id,
                db_lock=db_lock,
                job_id=job_id,
                completed_keys=completed_keys,
            )
            state = await _run_literature_review_node(
                state,
                db,
                run_id=run_id,
                db_lock=db_lock,
                job_id=job_id,
                completed_keys=completed_keys,
            )

            if state["errors"]:
                run_error = "; ".join(state["errors"])
                if not state["results"]:
                    run_status = "failed"

            logger.info(
                f"[ORCHESTRATOR] all done chat_id={chat_id} "
                f"errors={state['errors']} "
                f"total={time.monotonic() - t0:.1f}s"
            )

            return {
                "results": state["results"],
                "comparison": state["comparison"],
                "lit_review": state["lit_review"],
                "errors": state["errors"],
                "cancelled": False,
            }
        except JobCancelledError as cancel_exc:
            run_status = "cancelled"
            run_error = str(cancel_exc)
            logger.info(f"[ORCHESTRATOR] cancelled chat_id={chat_id}")
            return {
                "results": state["results"],
                "comparison": state["comparison"],
                "lit_review": state["lit_review"],
                "errors": [*state["errors"], run_error],
                "cancelled": True,
            }
        except Exception as e:
            run_status = "failed"
            run_error = str(e)
            raise
        finally:
            if run_id and db is not None:
                try:
                    await finish_analysis_run(
                        db,
                        run_id=run_id,
                        status=run_status,
                        duration_ms=(time.monotonic() - t0) * 1000.0,
                        error=run_error,
                    )
                except Exception as track_err:
                    logger.warning(f"[OBSERVABILITY] finish_analysis_run failed: {track_err}")
            chat_id_var.reset(chat_tok)
