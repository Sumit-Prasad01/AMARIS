"""Unit tests for faithfulness verification and deterministic fakes."""

from __future__ import annotations

import math
import pytest

from src.research_intelligence_system.agents import hallucination_detector
from tests.fakes import FakeCrossEncoder, FakeEmbeddings


@pytest.mark.asyncio
async def test_filter_triples_by_faithfulness_splits_supported_and_rejected(monkeypatch) -> None:
    monkeypatch.setattr(hallucination_detector, "_get_model", lambda: FakeCrossEncoder())
    chunks = ["SparseSciBERT is evaluated on SciFact and achieves 74.2 F1."]
    triples = [
        {
            "subject": "SparseSciBERT",
            "relation": "EVALUATED_ON",
            "object": "SciFact",
            "confidence": 1.0,
        },
        {
            "subject": "UnrelatedModel",
            "relation": "OUTPERFORMS",
            "object": "ImageNet",
            "confidence": 0.9,
        },
    ]

    res = await hallucination_detector.filter_triples_by_faithfulness(triples, chunks)
    assert res["kept_count"] == 1
    assert res["removed_count"] == 1
    assert res["filtered_triples"][0]["is_supported"] is True
    assert res["rejected_triples"][0]["is_supported"] is False
    assert res["rejected_triples"][0]["rejected_reason"] is not None
    assert len(res["all_triples"]) == 2


@pytest.mark.asyncio
async def test_compute_hallucination_score_with_fake_cross_encoder(monkeypatch) -> None:
    monkeypatch.setattr(hallucination_detector, "_get_model", lambda: FakeCrossEncoder())
    chunks = ["SparseSciBERT achieves 74.2 F1 on SciFact using sliding window attention."]
    summary = (
        "SparseSciBERT achieves 74.2 F1 on SciFact. "
        "Completely unrelated astronomy observation about exoplanets."
    )
    res = await hallucination_detector.compute_hallucination_score(summary, chunks)
    assert res["total_sentences"] == 2
    assert res["supported_count"] == 1
    assert res["hallucinated_count"] == 1
    assert res["hallucination_score"] == 0.5
    assert res["faithfulness_score"] == 0.5


def test_fake_embeddings_are_deterministic_and_unit_normalized() -> None:
    emb = FakeEmbeddings(dim=384)
    v1 = emb.embed_query("SparseSciBERT")
    v2 = emb.embed_query("SparseSciBERT")
    v3 = emb.embed_query("GraphFormer")
    assert len(v1) == 384
    assert v1 == v2
    assert v1 != v3
    assert math.isclose(sum(x * x for x in v1), 1.0, rel_tol=1e-6)
