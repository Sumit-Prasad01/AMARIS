"""Evaluation metrics for retrieval, QA, triple extraction, and summarization."""

from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Sequence, Set


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


# ── Retrieval Metrics ─────────────────────────────────────────────────────────
def recall_at_k(
    retrieved_ids: Sequence[str], relevant_ids: Set[str] | Sequence[str], k: int
) -> float:
    """Fraction of relevant items present in top-k retrieved items (hit ratio if >0)."""
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & rel)
    return hits / len(rel)


def mrr(retrieved_ids: Sequence[str], relevant_ids: Set[str] | Sequence[str]) -> float:
    """Reciprocal rank of the first relevant item in retrieved_ids."""
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    for idx, item in enumerate(retrieved_ids, start=1):
        if item in rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str], relevant_ids: Set[str] | Sequence[str], k: int
) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at rank k."""
    rel = set(relevant_ids)
    if not rel or k <= 0:
        return 0.0
    seen: Set[str] = set()
    dcg = 0.0
    for idx, item in enumerate(retrieved_ids[:k], start=1):
        if item in rel and item not in seen:
            seen.add(item)
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ── Token & Summary Metrics ───────────────────────────────────────────────────
def token_f1(prediction: str, reference: str) -> float:
    """Unigram token precision/recall harmonic mean."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    overlap = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(ref_toks)
    return 2 * prec * rec / (prec + rec)


def rouge_n(prediction: str, reference: str, n: int = 1) -> float:
    """ROUGE-N F1 score (pure Python, deterministic)."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if len(pred_toks) < n or len(ref_toks) < n or n <= 0:
        return 0.0
    pred_ng = Counter(tuple(pred_toks[i : i + n]) for i in range(len(pred_toks) - n + 1))
    ref_ng = Counter(tuple(ref_toks[i : i + n]) for i in range(len(ref_toks) - n + 1))
    overlap = sum((pred_ng & ref_ng).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(pred_ng.values())
    rec = overlap / sum(ref_ng.values())
    return 2 * prec * rec / (prec + rec)


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 via longest common subsequence (LCS) of tokens."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    m, n = len(pred_toks), len(ref_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if pred_toks[i - 1] == ref_toks[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec)


def semantic_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Cosine similarity clamped to [0, 1] as an embedding-based similarity metric."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


# ── Triple Metrics (Fuzzy Entity Matching) ────────────────────────────────────
def _norm_triple_part(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip().lower())


def _str_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    seq = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(_tokenize(a)), set(_tokenize(b))
    jacc = len(ta & tb) / len(ta | tb) if (ta and tb) else 0.0
    return max(seq, jacc)


def fuzzy_triple_match(pred: Dict[str, Any], gold: Dict[str, Any], threshold: float = 0.72) -> bool:
    """True when subject, relation, and object match within fuzzy similarity threshold."""
    ps, pr, po = (
        _norm_triple_part(pred.get("subject")),
        _norm_triple_part(pred.get("relation")).replace("-", "_").replace(" ", "_"),
        _norm_triple_part(pred.get("object")),
    )
    gs, gr, go = (
        _norm_triple_part(gold.get("subject")),
        _norm_triple_part(gold.get("relation")).replace("-", "_").replace(" ", "_"),
        _norm_triple_part(gold.get("object")),
    )
    if _str_similarity(ps, gs) < threshold:
        return False
    if _str_similarity(pr, gr) < 0.8:
        return False
    return _str_similarity(po, go) >= threshold


def triple_precision_recall_f1(
    predicted: Sequence[Dict[str, Any]],
    gold: Sequence[Dict[str, Any]],
    threshold: float = 0.72,
) -> Dict[str, float]:
    """Greedy bipartite fuzzy matching returning precision, recall, f1, and counts."""
    if not predicted and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    if not predicted:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": len(gold),
        }
    if not gold:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": len(predicted),
            "fn": 0,
        }

    matched_gold: Set[int] = set()
    tp = 0
    for pred in predicted:
        for idx, g in enumerate(gold):
            if idx not in matched_gold and fuzzy_triple_match(pred, g, threshold=threshold):
                matched_gold.add(idx)
                tp += 1
                break
    prec = tp / len(predicted)
    rec = tp / len(gold)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": len(predicted) - tp,
        "fn": len(gold) - tp,
    }


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return round(sum(vals) / len(vals), 4) if vals else 0.0


def build_provenance_metadata(
    suite: str,
    mode: str,
    seed: int = 42,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Capture git commit, library versions, seed, and run configuration."""
    import datetime as dt
    import importlib.metadata
    import platform
    import subprocess

    commit = "unknown"
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or "unknown"
        )
    except Exception:
        pass

    libs: Dict[str, str] = {}
    for pkg in ("torch", "transformers", "sentence-transformers", "langchain-groq", "pydantic"):
        try:
            libs[pkg] = importlib.metadata.version(pkg)
        except Exception:
            libs[pkg] = "not-installed"

    meta: Dict[str, Any] = {
        "suite": suite,
        "mode": mode,
        "seed": seed,
        "git_commit": commit,
        "python": platform.python_version(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "libraries": libs,
    }
    if extra:
        meta.update(extra)
    return meta


def format_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Format a clean GFM Markdown table from headers and rows."""
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def fmt_pct(val: float) -> str:
    return f"{val:.3f}"


def fmt_ms(val: float) -> str:
    return f"{val:.1f}"
