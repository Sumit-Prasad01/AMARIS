"""
verifier.py — Entailment-based claim verification, deterministic numeric/entity
checks, triple verbalization, F1 threshold calibration, logistic QA confidence
calibration (with ECE / reliability bins), and abstention helpers.

Zero extra dependencies (pure Python math + optional Transformers NLI via ModelManager).
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.ml.model_manager import Priority, model_manager
from src.research_intelligence_system.utils.hf_loader import load_with_local_fallback
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

ABSTENTION_MESSAGE = (
    "I could not find reliable support for this in the uploaded papers. "
    "Showing the closest retrieved passages below for reference."
)

# ── Triple verbalization templates ────────────────────────────────────────────
_RELATION_TEMPLATES: Dict[str, str] = {
    "EVALUATED_ON": "{s} is evaluated on {o}.",
    "TRAINED_ON": "{s} is trained on {o}.",
    "ACHIEVES": "{s} achieves {o}.",
    "USES": "{s} uses {o}.",
    "IMPROVES_OVER": "{s} improves over {o}.",
    "OUTPERFORMS": "{s} outperforms {o}.",
    "PROPOSED_BY": "{s} is proposed by {o}.",
    "APPLIED_TO": "{s} is applied to {o}.",
    "COMPARED_WITH": "{s} is compared with {o}.",
    "BASED_ON": "{s} is based on {o}.",
    "REPLACES": "{s} replaces {o}.",
    "MEASURED_BY": "{s} is measured by {o}.",
}


def verbalize_triple(subject: str, relation: str, obj: str) -> str:
    """Convert `(subject, relation, object)` into a natural-language hypothesis for NLI."""
    s = str(subject or "").strip()
    o = str(obj or "").strip()
    rel = str(relation or "").strip().upper().replace(" ", "_")
    template = _RELATION_TEMPLATES.get(rel)
    if template:
        return template.format(s=s, o=o)
    return f"{s} {rel.replace('_', ' ').lower()} {o}."


# ── Deterministic numeric & entity checks ─────────────────────────────────────
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)\s*(%?)")
_IGNORE_NUMS = frozenset({"0", "1", "2", "3", "4", "5"})


def _expand_numeric_forms(num_str: str, pct: str) -> Set[str]:
    """Generate normalized equivalent forms for e.g. `95.1%`, `95.1`, `0.951`."""
    forms: Set[str] = set()
    try:
        val = float(num_str)
    except ValueError:
        return forms

    def _fmt(x: float) -> str:
        return f"{x:.4f}".rstrip("0").rstrip(".") or "0"

    forms.add(_fmt(val))
    if pct == "%":
        forms.add(_fmt(val / 100.0))
    elif 0.0 < val <= 1.0:
        forms.add(_fmt(val * 100.0))
    return forms


def extract_numbers(text: str) -> List[Tuple[str, Set[str]]]:
    """Extract non-trivial numbers/percentages with their normalized equivalents."""
    found: List[Tuple[str, Set[str]]] = []
    for num_str, pct in _NUMBER_RE.findall(text or ""):
        # Skip plain small list indices like "1.", "2" and 4-digit years
        if not pct and num_str in _IGNORE_NUMS:
            continue
        if not pct and len(num_str) == 4 and num_str.isdigit() and 1900 <= int(num_str) <= 2039:
            continue
        forms = _expand_numeric_forms(num_str, pct)
        if forms:
            found.append((f"{num_str}{pct}", forms))
    return found


def run_deterministic_checks(
    claim: str,
    evidence_text: str,
    known_entities: Optional[Sequence[str]] = None,
) -> List[str]:
    """
    Fast rule-based grounding checks run before/alongside NLI:
    1. Every non-trivial number/percentage in `claim` must match `evidence_text`
       (normalized across `95.1`, `95.1%`, `0.951`).
    2. When `known_entities` is provided, capitalized entity names mentioned in `claim`
       must appear in `evidence_text` OR in `known_entities`.
    Returns a list of failed check tags (empty = all passed).
    """
    failed: List[str] = []
    claim_nums = extract_numbers(claim)
    if claim_nums:
        ev_forms: Set[str] = set()
        for num_str, pct in _NUMBER_RE.findall(evidence_text or ""):
            ev_forms.update(_expand_numeric_forms(num_str, pct))
        for raw, forms in claim_nums:
            if not (forms & ev_forms):
                failed.append(f"numeric_mismatch:{raw}")

    if known_entities is not None:
        ev_lower = (evidence_text or "").lower()
        known_lower = {str(e).strip().lower() for e in known_entities if str(e).strip()}
        # Check explicit hyphen/digit model identifiers (e.g., GPT-9, Llama-4, ResNet99)
        for token in re.findall(r"\b[A-Za-z]{2,}(?:[-_]?[A-Za-z]*\d+[A-Za-z0-9.\-]*)\b", claim or ""):
            tl = token.lower()
            if tl not in ev_lower and tl not in known_lower:
                failed.append(f"entity_missing:{token}")

    return failed


# ── Sigmoid helper ────────────────────────────────────────────────────────────
def _sigmoid(x: float) -> float:
    x_clamped = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x_clamped))


def _chunk_text_and_meta(chunk: Union[str, Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    if isinstance(chunk, dict):
        return str(chunk.get("text", "")), chunk
    return str(chunk or ""), {}


# ── Verifier interface & implementations ──────────────────────────────────────
class Verifier(ABC):
    """Unified interface for claim-vs-evidence verification."""

    @abstractmethod
    def score(
        self,
        claim: str,
        evidence_chunks: Sequence[Union[str, Dict[str, Any]]],
        known_entities: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        """Return `{entailment, contradiction, neutral, best_chunk_id, best_page, best_evidence, checks_failed}`."""


class RerankerVerifier(Verifier):
    """Baseline verifier wrapping a cross-encoder reranker via sigmoid mapping."""

    def __init__(self, model: Any):
        self.model = model

    def score(
        self,
        claim: str,
        evidence_chunks: Sequence[Union[str, Dict[str, Any]]],
        known_entities: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        if not claim or not evidence_chunks:
            return {
                "entailment": 0.0,
                "contradiction": 0.0,
                "neutral": 1.0,
                "best_chunk_id": "",
                "best_page": None,
                "best_evidence": "",
                "checks_failed": [],
            }
        normalized = [_chunk_text_and_meta(c) for c in evidence_chunks]
        pairs = [(claim[:512], txt[:512]) for txt, _ in normalized]
        raw_scores = [float(s) for s in self.model.predict(pairs)]
        best_idx = max(range(len(raw_scores)), key=lambda i: raw_scores[i])
        best_txt, best_meta = normalized[best_idx]
        ent = _sigmoid(raw_scores[best_idx])
        combined_ev = " ".join(txt for txt, _ in normalized)
        checks_failed = run_deterministic_checks(
            claim, best_txt if ent > 0.5 else combined_ev, known_entities=known_entities
        )
        return {
            "entailment": round(ent, 4),
            "contradiction": round(max(0.0, 1.0 - ent) if checks_failed else 0.0, 4),
            "neutral": round(max(0.0, 1.0 - ent), 4),
            "best_chunk_id": str(best_meta.get("chunk_id") or ""),
            "best_page": int(best_meta["page"]) if best_meta.get("page") is not None else None,
            "best_evidence": best_txt[:200],
            "checks_failed": checks_failed,
        }


def _load_nli_bundle(device: str) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_name = settings.NLI_MODEL_NAME
    logger.info(f"[VERIFIER] Loading NLI model '{model_name}' on {device.upper()} …")
    tokenizer = load_with_local_fallback(AutoTokenizer.from_pretrained, model_name)
    kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    model = load_with_local_fallback(
        AutoModelForSequenceClassification.from_pretrained, model_name, **kwargs
    ).to(device)
    model.eval()
    label_map = {int(k): str(v).lower() for k, v in (model.config.id2label or {}).items()}
    return {"tokenizer": tokenizer, "model": model, "device": device, "id2label": label_map}


def _unload_nli_bundle(bundle: Dict[str, Any]) -> None:
    mod = bundle.get("model") if isinstance(bundle, dict) else None
    if mod is not None and hasattr(mod, "to"):
        mod.to("cpu")
    if isinstance(bundle, dict):
        bundle.clear()


class NLIVerifier(Verifier):
    """
    True entailment/contradiction verifier using a base-size DeBERTa-v3 NLI model.
    Scores each single chunk independently (never concatenates premises) and aggregates
    max entailment and max contradiction across the top-k chunks.
    """

    def __init__(self, bundle: Optional[Dict[str, Any]] = None, max_length: int = 512):
        self._bundle = bundle
        self.max_length = max_length

    def _infer_pairs(
        self, bundle: Dict[str, Any], pairs: List[Tuple[str, str]]
    ) -> List[Tuple[float, float, float]]:
        import torch

        tok = bundle["tokenizer"]
        mod = bundle["model"]
        dev = bundle["device"]
        id2label = bundle["id2label"]

        ent_idx = next((i for i, lbl in id2label.items() if "entail" in lbl), 0)
        con_idx = next((i for i, lbl in id2label.items() if "contra" in lbl), 2)
        neu_idx = next((i for i, lbl in id2label.items() if "neutr" in lbl), 1)

        premises = [p for p, _ in pairs]
        hypotheses = [h for _, h in pairs]
        enc = tok(
            premises,
            hypotheses,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(dev)
        with torch.inference_mode():
            logits = mod(**enc).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
        return [(float(row[ent_idx]), float(row[con_idx]), float(row[neu_idx])) for row in probs]

    def score(
        self,
        claim: str,
        evidence_chunks: Sequence[Union[str, Dict[str, Any]]],
        known_entities: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        if not claim or not evidence_chunks:
            return {
                "entailment": 0.0,
                "contradiction": 0.0,
                "neutral": 1.0,
                "best_chunk_id": "",
                "best_page": None,
                "best_evidence": "",
                "checks_failed": [],
            }
        normalized = [_chunk_text_and_meta(c) for c in evidence_chunks]
        pairs = [(txt[:1800], claim[:512]) for txt, _ in normalized]

        if self._bundle is not None:
            triples = self._infer_pairs(self._bundle, pairs)
        else:
            model_manager.register(
                "nli_verifier",
                loader=_load_nli_bundle,
                approx_gb=0.38,
                policy="stage",
                unloader=_unload_nli_bundle,
                dtype="float16",
            )
            with model_manager.acquire("nli_verifier", priority=Priority.ANALYSIS) as b:
                triples = self._infer_pairs(b, pairs)

        best_idx = max(range(len(triples)), key=lambda i: triples[i][0])
        max_ent = max(t[0] for t in triples)
        max_con = max(t[1] for t in triples)
        best_neu = triples[best_idx][2]
        best_txt, best_meta = normalized[best_idx]

        checks_failed = run_deterministic_checks(
            claim, best_txt, known_entities=known_entities
        )
        return {
            "entailment": round(max_ent, 4),
            "contradiction": round(max_con, 4),
            "neutral": round(best_neu, 4),
            "best_chunk_id": str(best_meta.get("chunk_id") or ""),
            "best_page": int(best_meta["page"]) if best_meta.get("page") is not None else None,
            "best_evidence": best_txt[:200],
            "checks_failed": checks_failed,
        }


# ── Threshold calibration & logistic QA confidence ────────────────────────────
def sweep_f1_threshold(
    scores: Sequence[float],
    labels: Sequence[int],
    steps: int = 101,
) -> Dict[str, float]:
    """Find the probability threshold maximizing F1 for binary support classification."""
    if not scores or len(scores) != len(labels):
        return {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    best = {"threshold": 0.5, "precision": 0.0, "recall": 0.0, "f1": -1.0}
    for i in range(steps):
        th = i / max(1, steps - 1)
        tp = fp = fn = 0
        for s, y in zip(scores, labels):
            pred = 1 if s >= th else 0
            if pred == 1 and y == 1:
                tp += 1
            elif pred == 1 and y == 0:
                fp += 1
            elif pred == 0 and y == 1:
                fn += 1
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best["f1"]:
            best = {
                "threshold": round(th, 3),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
    return best


class LogisticCalibrator:
    """Lightweight pure-Python logistic regression calibrator for QA confidence."""

    def __init__(
        self,
        weights: Optional[Sequence[float]] = None,
        bias: float = -2.1,
    ):
        # Default priors over [top_rerank_score, verifier_entailment, norm_chunks, source_agreement]
        self.weights: List[float] = list(weights) if weights is not None else [2.4, 2.8, 1.2, 1.4]
        self.bias: float = float(bias)

    def predict_proba(self, features: Sequence[float]) -> float:
        z = self.bias + sum(w * float(x) for w, x in zip(self.weights, features))
        return _sigmoid(z)

    def fit(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[int],
        lr: float = 0.2,
        epochs: int = 300,
        l2: float = 0.01,
    ) -> "LogisticCalibrator":
        if not X or len(X) != len(y):
            return self
        n_features = len(X[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0
        n = float(len(X))
        for _ in range(epochs):
            grad_w = [0.0] * n_features
            grad_b = 0.0
            for xi, yi in zip(X, y):
                p = self.predict_proba(xi)
                err = p - float(yi)
                for j in range(n_features):
                    grad_w[j] += err * float(xi[j])
                grad_b += err
            for j in range(n_features):
                self.weights[j] -= lr * ((grad_w[j] / n) + l2 * self.weights[j])
            self.bias -= lr * (grad_b / n)
        return self


def compute_ece_and_bins(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and reliability-diagram bin summaries."""
    if not probs or len(probs) != len(labels):
        return {"ece": 0.0, "bins": []}
    n = len(probs)
    bins: List[Dict[str, Any]] = []
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i
            for i, p in enumerate(probs)
            if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)
        ]
        if not idxs:
            continue
        avg_conf = sum(float(probs[i]) for i in idxs) / len(idxs)
        avg_acc = sum(int(labels[i]) for i in idxs) / len(idxs)
        weight = len(idxs) / n
        ece += weight * abs(avg_acc - avg_conf)
        bins.append(
            {
                "bin": f"{lo:.1f}-{hi:.1f}",
                "count": len(idxs),
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
            }
        )
    return {"ece": round(ece, 4), "bins": bins}


def should_abstain(confidence: float, threshold: Optional[float] = None) -> bool:
    """Return True when calibrated QA confidence falls below the abstention threshold."""
    th = float(threshold if threshold is not None else settings.QA_ABSTENTION_THRESHOLD)
    return float(confidence) < th
