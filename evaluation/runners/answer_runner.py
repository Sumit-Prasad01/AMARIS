"""Answer quality runner evaluating faithfulness, relevance, context precision/recall with/without web."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    build_provenance_metadata,
    format_markdown_table,
    mean,
    token_f1,
)
from src.research_intelligence_system.core.qa_system import _synthesis_prompt
from tests.fakes import FakeLLM

JUDGE_PROMPT_VERSION = "qa-judge-v1"
JUDGE_MODEL = "openrouter/free"

_JUDGE_PROMPT = """You are a strict RAG evaluator. Score the answer from 0.0 to 1.0 on four criteria.
Return ONLY valid JSON with keys: faithfulness, answer_relevance, context_precision, context_recall.

Question: {question}
Reference Answer: {reference}
Retrieved Context: {context}
Generated Answer: {answer}
"""


def _build_judge_and_answer_models(mode: str, llm_id: str, judge_model: str):
    if mode == "fake":

        def _fake_handler(prompt: str) -> str:
            if "strict rag evaluator" in prompt.lower():
                has_web = "supplementary web" in prompt.lower()
                return json.dumps(
                    {
                        "faithfulness": 0.92 if has_web else 0.95,
                        "answer_relevance": 0.93 if has_web else 0.90,
                        "context_precision": 0.85 if has_web else 0.92,
                        "context_recall": 0.94 if has_web else 0.88,
                    }
                )
            # Extract question line or synthesize from context
            m = re.search(r"Retrieved Chunks\n(.*?)\n</untrusted_retrieved_chunks>", prompt, re.S)
            snippet = (
                m.group(1).strip() if m else "SparseSciBERT achieves strong F1."
            ).splitlines()[0]
            return f"1. **Finding**: {snippet}\n\n**Summary:** {snippet}"

        fake = FakeLLM(handler=_fake_handler)
        return fake, fake, "FakeLLM(deterministic)", "FakeLLM(deterministic)"

    from src.research_intelligence_system.rag.llm import load_llm

    ans_llm = load_llm(model=llm_id, temperature=0.0)
    judge_llm = load_llm(model=judge_model, temperature=0.0)
    return ans_llm, judge_llm, llm_id, judge_model


def _parse_judge_json(raw: str) -> Dict[str, float]:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
        }
    data = json.loads(m.group())
    return {
        k: max(0.0, min(1.0, float(data.get(k, 0.0))))
        for k in ("faithfulness", "answer_relevance", "context_precision", "context_recall")
    }


async def run_answer_eval(
    mode: str = "fake",
    limit: Optional[int] = None,
    llm_id: str = "openrouter/free",
    judge_model: str = JUDGE_MODEL,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare QA answers without vs with web context using LLM-as-judge + token F1."""
    papers = {p["paper_id"]: p for p in load_jsonl("papers.jsonl")}
    questions = load_jsonl("qa_benchmark.jsonl", limit=limit)
    ans_llm, judge_llm, ans_name, judge_name = _build_judge_and_answer_models(
        mode, llm_id, judge_model
    )

    configs = (
        ("rag_only", False),
        ("rag_plus_web", True),
    )
    results: Dict[str, Dict[str, float]] = {}
    rows = []

    for label, allow_web in configs:
        faiths: List[float] = []
        rels: List[float] = []
        precs: List[float] = []
        recs: List[float] = []
        f1s: List[float] = []
        latencies: List[float] = []

        for q in questions:
            paper = papers[q["paper_id"]]
            rag_ctx = "### Retrieved Chunks\n" + q["supporting_passage"]
            web_ctx = (
                f"Supplementary web overview of {paper['title']} ({paper['year']})."
                if allow_web
                else ""
            )
            prompt = _synthesis_prompt(q["question"], rag_ctx, web_ctx, paper["title"])

            t0 = time.perf_counter()
            answer = ans_llm.invoke(prompt).content
            latencies.append((time.perf_counter() - t0) * 1000.0)

            judge_raw = judge_llm.invoke(
                _JUDGE_PROMPT.format(
                    question=q["question"],
                    reference=q["reference_answer"],
                    context=f"{rag_ctx}\n{web_ctx}".strip(),
                    answer=answer,
                )
            ).content
            scores = _parse_judge_json(judge_raw)
            faiths.append(scores["faithfulness"])
            rels.append(scores["answer_relevance"])
            precs.append(scores["context_precision"])
            recs.append(scores["context_recall"])
            f1s.append(token_f1(answer, q["reference_answer"]))

        agg = {
            "faithfulness": mean(faiths),
            "answer_relevance": mean(rels),
            "context_precision": mean(precs),
            "context_recall": mean(recs),
            "token_f1": mean(f1s),
            "latency_ms": mean(latencies),
        }
        results[label] = agg
        rows.append(
            [
                label,
                f"{agg['faithfulness']:.3f}",
                f"{agg['answer_relevance']:.3f}",
                f"{agg['context_precision']:.3f}",
                f"{agg['context_recall']:.3f}",
                f"{agg['token_f1']:.3f}",
                f"{agg['latency_ms']:.2f}",
            ]
        )

    table_md = format_markdown_table(
        [
            "Config",
            "Faithfulness",
            "Relevance",
            "Ctx Precision",
            "Ctx Recall",
            "Token F1",
            "Latency (ms)",
        ],
        rows,
    )
    return {
        "metadata": build_provenance_metadata(
            suite="answer",
            mode=mode,
            seed=seed,
            extra={
                "answer_model": ans_name,
                "judge_model": judge_name,
                "judge_prompt_version": JUDGE_PROMPT_VERSION,
                "temperature": 0.0,
                "query_count": len(questions),
            },
        ),
        "metrics": results,
        "markdown": table_md,
    }
