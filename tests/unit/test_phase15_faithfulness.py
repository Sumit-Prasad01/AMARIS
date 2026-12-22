"""Unit tests for Phase 15: NLI/reranker Verifier interface, deterministic numeric
and entity checks, triple verbalization, F1 threshold calibration, logistic QA
confidence calibration + ECE, and QA abstention behavior."""

from __future__ import annotations

from types import SimpleNamespace
from typing import List, Tuple

import pytest

from src.research_intelligence_system.ml.verifier import (
    ABSTENTION_MESSAGE,
    LogisticCalibrator,
    NLIVerifier,
    RerankerVerifier,
    compute_ece_and_bins,
    run_deterministic_checks,
    should_abstain,
    sweep_f1_threshold,
    verbalize_triple,
)


def test_verbalize_triple_templates():
    assert verbalize_triple("BERT", "EVALUATED_ON", "SQuAD") == "BERT is evaluated on SQuAD."
    assert verbalize_triple("ResNet", "ACHIEVES", "95.1%") == "ResNet achieves 95.1%."
    assert (
        verbalize_triple("ModelA", "CUSTOM_REL", "ModelB")
        == "ModelA custom rel ModelB."
    )


def test_deterministic_numeric_normalization_and_entity_checks():
    # Equivalent forms (95.1%, 95.1, 0.951) all pass
    assert run_deterministic_checks("Accuracy is 95.1%.", "The model reached 0.951 on test.") == []
    assert run_deterministic_checks("Score reached 0.884.", "Table reports 88.4% accuracy.") == []

    # Swapped number is caught even with matching wording
    fails = run_deterministic_checks("Accuracy is 99.4%.", "The model reached 95.1% on test.")
    assert any("numeric_mismatch:99.4%" in f for f in fails)

    # Hallucinated model ID caught when known_entities provided
    ent_fails = run_deterministic_checks(
        "GPT-99 outperforms BERT on SQuAD.",
        "BERT achieves strong performance on SQuAD.",
        known_entities=["BERT", "SQuAD"],
    )
    assert any("entity_missing:GPT-99" in f for f in ent_fails)


def test_reranker_and_nli_verifier_per_chunk_aggregation():
    class _FakeCrossEncoder:
        def predict(self, pairs: List[Tuple[str, str]]):
            return [2.5 if "95.1" in ev else -1.0 for _, ev in pairs]

    chunks = [
        {"text": "Unrelated introduction text.", "page": 1, "chunk_id": "c1"},
        {"text": "Our Transformer achieves 95.1% F1 on SciFact.", "page": 4, "chunk_id": "c2"},
    ]
    rv = RerankerVerifier(_FakeCrossEncoder())
    ok = rv.score("Transformer achieves 95.1% F1.", chunks)
    assert ok["best_chunk_id"] == "c2"
    assert ok["best_page"] == 4
    assert ok["entailment"] > 0.9
    assert ok["checks_failed"] == []

    swapped = rv.score("Transformer achieves 99.8% F1.", chunks)
    assert any("numeric_mismatch:99.8%" in f for f in swapped["checks_failed"])
    assert swapped["contradiction"] > 0.0

    # NLIVerifier scores chunks individually and takes max entailment & max contradiction
    nli = NLIVerifier(bundle={"mock": True})
    captured_pairs: List[Tuple[str, str]] = []

    def _fake_infer(_bundle, pairs):
        captured_pairs.extend(pairs)
        return [(0.15, 0.80, 0.05), (0.91, 0.04, 0.05)]

    nli._infer_pairs = _fake_infer  # type: ignore[method-assign]
    res = nli.score("Transformer achieves 95.1% F1.", chunks)
    assert len(captured_pairs) == 2  # never concatenated into 1 premise
    assert res["entailment"] == 0.91
    assert res["contradiction"] == 0.8
    assert res["best_chunk_id"] == "c2"


def test_hallucination_detector_persists_entailment_and_numeric_mismatch():
    from src.research_intelligence_system.agents import hallucination_detector as hd

    class _FakeCE:
        def predict(self, pairs):
            return [3.0 for _ in pairs]

    chunks = [{"text": "BLEU score on WMT14 is 28.4.", "page": 6, "chunk_id": "chk-6"}]
    summary = "The model achieves 28.4 BLEU on WMT14. It also reaches 99.9% accuracy overall."
    out = hd._compute_hallucination_sync(summary, chunks, model=_FakeCE())
    details = out["sentence_details"]
    assert len(details) == 2
    assert details[0]["is_supported"] is True
    assert details[0]["entailment"] > 0.9
    assert details[0]["checks_failed"] == []
    assert details[1]["is_supported"] is False  # caught swapped/missing number despite logit=3.0
    assert any("numeric_mismatch:99.9%" in f for f in details[1]["checks_failed"])


def test_calibration_sweep_logistic_and_ece():
    scores = [0.9, 0.85, 0.72, 0.65, 0.42, 0.31, 0.2, 0.1]
    labels = [1, 1, 1, 1, 0, 0, 0, 0]
    best = sweep_f1_threshold(scores, labels)
    assert best["f1"] == 1.0
    assert 0.42 < best["threshold"] <= 0.65

    X = [
        [0.9, 0.95, 1.0, 0.6],
        [0.8, 0.85, 0.8, 0.6],
        [0.1, 0.10, 0.2, 0.3],
        [0.15, 0.05, 0.2, 0.0],
    ]
    y = [1, 1, 0, 0]
    cal = LogisticCalibrator().fit(X, y, lr=0.5, epochs=400)
    p_hi = cal.predict_proba([0.9, 0.9, 1.0, 0.6])
    p_lo = cal.predict_proba([0.1, 0.05, 0.2, 0.0])
    assert p_hi > 0.8 and p_lo < 0.2

    ece_info = compute_ece_and_bins([p_hi, p_lo], [1, 0], n_bins=5)
    assert 0.0 <= ece_info["ece"] < 0.25
    assert len(ece_info["bins"]) >= 2
    assert should_abstain(0.15, threshold=0.25) is True
    assert should_abstain(0.75, threshold=0.25) is False


@pytest.mark.asyncio
async def test_qa_system_abstains_on_low_calibrated_confidence(monkeypatch):
    from src.research_intelligence_system.core import qa_system

    qa_system.invalidate_qa_cache()

    async def _fake_gather(_q, _cid, _allow):
        return (
            "Unrelated footer text.",
            [{"index": 1, "paper_id": "p1", "filename": "a.pdf", "page": 1, "score": -4.0, "snippet": "Footer."}],
            "",
            "",
        )

    monkeypatch.setattr(qa_system, "_gather_context", _fake_gather)
    monkeypatch.setattr(
        qa_system,
        "load_llm",
        lambda _id: SimpleNamespace(invoke=lambda _p: SimpleNamespace(content="Guessed answer.")),
    )

    res = await qa_system.run_qa_system(
        "What is the exact quantum latency bound?",
        chat_id="chat-abs",
        llm_id="openrouter/free",
        allow_search=False,
    )
    assert res["abstained"] is True
    assert res["answer"] == ABSTENTION_MESSAGE
    assert len(res["sources"]) == 1  # closest source still returned
