"""CLI entrypoint for reproducible AMARIS evaluations (`python -m evaluation.run --suite ...`)."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.metrics import build_provenance_metadata

DEFAULT_RESULTS_DIR = Path("evaluation/results")
DEFAULT_DOC_PATH = Path("docs/EVALUATION.md")


def render_evaluation_doc(report: Dict[str, Any]) -> str:
    """Render docs/EVALUATION.md directly from an aggregated suite report."""
    meta = report.get("metadata", {})
    suites = report.get("suites", {})
    lines: List[str] = [
        "# AMARIS Evaluation Report",
        "",
        "This document is generated directly by `python -m evaluation.run --suite all --mode <fake|live> --update-docs`.",
        "",
        "## Reproducibility & Run Provenance",
        "",
        f"- **Mode:** `{meta.get('mode', 'unknown')}`",
        f"- **Git commit:** `{meta.get('git_commit', 'unknown')}`",
        f"- **Seed:** `{meta.get('seed', 42)}`",
        f"- **Python:** `{meta.get('python', '')}`",
        f"- **Timestamp (UTC):** `{meta.get('timestamp_utc', '')}`",
        "",
    ]

    if "retrieval" in suites:
        r = suites["retrieval"]
        lines.extend(
            [
                "## 1. Retrieval Ablation",
                "",
                f"Corpus chunks: `{r['metadata'].get('corpus_chunks')}`, queries: `{r['metadata'].get('query_count')}`, "
                f"embedder: `{r['metadata'].get('embedder')}`, reranker: `{r['metadata'].get('reranker')}`.",
                "",
                r["markdown"],
                "",
            ]
        )

    if "answer" in suites:
        a = suites["answer"]
        lines.extend(
            [
                "## 2. Answer Quality (With vs Without Web Search)",
                "",
                f"Answer model: `{a['metadata'].get('answer_model')}`, judge model: `{a['metadata'].get('judge_model')}`, "
                f"judge prompt: `{a['metadata'].get('judge_prompt_version')}`, temperature: `{a['metadata'].get('temperature')}`.",
                "",
                a["markdown"],
                "",
            ]
        )

    if "triples" in suites:
        t = suites["triples"]
        lines.extend(
            [
                "## 3. Triple Extraction & Faithfulness Filter",
                "",
                f"Model: `{t['metadata'].get('model')}`, papers evaluated: `{t['metadata'].get('paper_count')}`.",
                "",
                t["markdown"],
                "",
            ]
        )

    if "summary" in suites:
        s = suites["summary"]
        lines.extend(
            [
                "## 4. Summarization & Critic Ablation",
                "",
                f"LLM: `{s['metadata'].get('llm_id')}`, embedder: `{s['metadata'].get('embedder')}`, "
                f"papers evaluated: `{s['metadata'].get('paper_count')}`.",
                "",
                s["markdown"],
                "",
            ]
        )

    if "cost" in suites:
        c = suites["cost"]
        lines.extend(
            [
                "## 5. Cost & Stage Latency Breakdown",
                "",
                f"Papers benchmarked: `{c['metadata'].get('paper_count')}`.",
                "",
                c["markdown"],
                "",
            ]
        )

    lines.extend(
        [
            "## Methodology & Limitations",
            "",
            "- **Dataset scope:** Benchmark consists of 16 open-access arXiv ML/NLP/IR papers (`evaluation/datasets/papers.jsonl`, `v1.0.0`), 20 chunk/page-grounded QA items, 5 gold-triple papers, and 16 reference summaries.",
            "- **Mode distinction:** `--mode fake` exercises deterministic in-memory model doubles (`FakeLLM`, `FakeEmbeddings`, `FakeCrossEncoder`) to verify end-to-end harness logic offline without GPU/API spend; note that `FakeEmbeddings` uses deterministic SHA-256 hashing without semantic similarity (so lexical `bm25` dominates `dense` under `--mode fake`, while `hybrid_rrf`, `hybrid_rerank`, and `hybrid_rerank_graph` recover ranking over `dense`). `--mode live` invokes local `sentence-transformers` / `BAAI/bge-reranker-base` / `bart-large-cnn` and OpenRouter (`temperature=0`) and requires downloaded PDFs (`python -m evaluation.datasets.download_papers`) and API credentials.",
            "- **Known biases:** LLM-as-judge (`qa-judge-v1`) scores carry judge-model correlation bias, fuzzy entity matching can miss distant aliases until Phase 18 canonicalization, and `ROUGE` / embedding similarity proxy reference overlap rather than domain expert peer review.",
            "",
        ]
    )
    return "\n".join(lines)


async def execute_suite(
    suite: str,
    mode: str = "fake",
    limit: Optional[int] = None,
    seed: int = 42,
    out_dir: Path = DEFAULT_RESULTS_DIR,
    update_docs: bool = False,
    doc_path: Path = DEFAULT_DOC_PATH,
) -> Dict[str, Any]:
    """Execute one evaluation suite or `all`, persist JSON/Markdown reports, and optionally update docs."""
    random.seed(seed)
    if mode == "fake":
        os.environ.setdefault("AMARIS_DISABLE_PREWARM", "1")

    from evaluation.runners.answer_runner import run_answer_eval
    from evaluation.runners.cost_runner import run_cost_eval
    from evaluation.runners.retrieval_runner import run_retrieval_eval
    from evaluation.runners.summary_runner import run_summary_eval
    from evaluation.runners.triple_runner import run_triple_eval

    selected = ["retrieval", "answer", "triples", "summary", "cost"] if suite == "all" else [suite]

    suites_out: Dict[str, Any] = {}
    for name in selected:
        if name == "retrieval":
            suites_out[name] = await run_retrieval_eval(mode=mode, limit=limit, seed=seed)
        elif name == "answer":
            suites_out[name] = await run_answer_eval(mode=mode, limit=limit, seed=seed)
        elif name == "triples":
            suites_out[name] = await run_triple_eval(mode=mode, limit=limit, seed=seed)
        elif name == "summary":
            suites_out[name] = await run_summary_eval(mode=mode, limit=limit, seed=seed)
        elif name == "cost":
            suites_out[name] = await run_cost_eval(mode=mode, limit=limit or 2, seed=seed)
        elif name == "parser":
            from evaluation.runners.parser_runner import run_parser_eval

            suites_out[name] = await run_parser_eval(mode=mode, limit=limit, seed=seed)
        else:
            raise ValueError(f"Unknown suite: {name}")

    date_str = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    report = (
        {
            "metadata": build_provenance_metadata(suite="all", mode=mode, seed=seed),
            "suites": suites_out,
        }
        if suite == "all"
        else {**suites_out[suite], "suites": suites_out}
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{date_str}_{suite}.json"
    md_path = out_dir / f"{date_str}_{suite}.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_content = (
        render_evaluation_doc(report)
        if suite == "all"
        else f"# AMARIS Evaluation: {suite} (`{mode}`)\n\n{suites_out[suite]['markdown']}\n"
    )
    md_path.write_text(md_content, encoding="utf-8")

    if update_docs:
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        full_report = (
            report if suite == "all" else {"metadata": report["metadata"], "suites": suites_out}
        )
        doc_path.write_text(render_evaluation_doc(full_report), encoding="utf-8")

    return {"report": report, "json_path": str(json_path), "md_path": str(md_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="AMARIS evaluation harness CLI")
    parser.add_argument(
        "--suite",
        required=True,
        choices=["retrieval", "answer", "triples", "summary", "cost", "parser", "all"],
        help="Evaluation suite to run.",
    )
    parser.add_argument(
        "--mode",
        default="fake",
        choices=["fake", "live"],
        help="Use deterministic offline fakes (`fake`) or live local/OpenRouter models (`live`).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional max items per suite.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory for dated JSON and Markdown result files.",
    )
    parser.add_argument(
        "--update-docs",
        action="store_true",
        help="Regenerate docs/EVALUATION.md from this run's results.",
    )
    args = parser.parse_args()

    res = asyncio.run(
        execute_suite(
            suite=args.suite,
            mode=args.mode,
            limit=args.limit,
            seed=args.seed,
            out_dir=args.out_dir,
            update_docs=args.update_docs,
        )
    )
    print(f"Wrote {res['json_path']} and {res['md_path']}")


if __name__ == "__main__":
    main()
