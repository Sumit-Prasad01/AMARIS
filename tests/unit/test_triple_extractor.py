"""Unit tests for triple validation, cleaning, and extraction."""

from __future__ import annotations

import json
import pytest

from src.research_intelligence_system.knowledge_graph import triple_extractor
from tests.fakes import FakeLLM


def test_clean_entity_name_strips_math_subscripts_only() -> None:
    assert triple_extractor._clean_entity_name("TurboQuantprod") == "TurboQuant"
    assert triple_extractor._clean_entity_name("VQmse") == "VQ"
    assert triple_extractor._clean_entity_name("ResNet50") == "ResNet50"
    assert triple_extractor._clean_entity_name("ViTBase") == "ViTBase"
    assert triple_extractor._clean_entity_name("BERT") == "BERT"


def test_clean_text_for_triples_keeps_result_rows_and_strips_formulas() -> None:
    raw = (
        "Transformer (big) | 41.0 | 27.3\n"
        "= = = = = = = = =\n"
        "$\\sum_{i=1}^n x_i$\n"
        "0.1 0.2 0.3 0.4 0.5 0.6 0.7\n"
        "BLEU scores on WMT 2014 EN-FR"
    )
    cleaned = triple_extractor._clean_text_for_triples(raw)
    assert "Transformer (big)" in cleaned
    assert "BLEU scores on WMT 2014 EN-FR" in cleaned
    assert "= = = =" not in cleaned
    assert "\\sum" not in cleaned


def test_validate_triples_node_filters_dedupes_and_orders_achieves() -> None:
    raw_triples = [
        {"subject": "BERT", "relation": "uses", "object": "self-attention", "confidence": 0.95},
        {"subject": "BERT", "relation": "INVALID_REL", "object": "SQuAD", "confidence": 1.0},
        {"subject": "123.45", "relation": "ACHIEVES", "object": "SQuAD", "confidence": 1.0},
        {"subject": "BERT", "relation": "USES", "object": "0.99", "confidence": 1.0},
        {"subject": "BERT", "relation": "USES", "object": "+ - * / =", "confidence": 1.0},
        {"subject": "BERT", "relation": "USES", "object": "bert", "confidence": 1.0},
        {"subject": "A", "relation": "USES", "object": "Attention", "confidence": 1.0},
        # Duplicate (case-insensitive)
        {"subject": "bert", "relation": "USES", "object": "Self-Attention", "confidence": 0.8},
        {
            "subject": "BERT-large",
            "relation": "ACHIEVES",
            "object": "93.2 F1 on SQuAD",
            "confidence": 0.9,
        },
        {
            "subject": "BERT-base",
            "relation": "ACHIEVES",
            "object": "88.5 F1 on SQuAD",
            "confidence": 0.85,
        },
    ]
    state = {
        "paper_id": "p1",
        "llm_id": "fake",
        "sections": {},
        "entities": {},
        "triples": raw_triples,
        "retry_count": 0,
        "error": "",
    }
    out = triple_extractor._validate_triples_node(state)["triples"]
    # Invalid relation, numeric/formula, short, self-loop, and duplicate dropped -> 3 left
    assert len(out) == 3
    # ACHIEVES sorted first, ordered by confidence descending, then USES
    assert out[0]["relation"] == "ACHIEVES" and out[0]["subject"] == "BERT-large"
    assert out[1]["relation"] == "ACHIEVES" and out[1]["subject"] == "BERT-base"
    assert out[2]["relation"] == "USES" and out[2]["subject"] == "BERT"


@pytest.mark.asyncio
async def test_triple_extractor_extract_with_fake_llm(monkeypatch) -> None:
    canned = json.dumps(
        [
            {
                "subject": "SparseSciBERT",
                "relation": "ACHIEVES",
                "object": "74.2 F1 on SciFact",
                "confidence": 1.0,
            }
        ]
    )
    fake_llm = FakeLLM(handler=lambda _: canned)

    async def _noop_wait(*_args, **_kwargs):
        return None

    monkeypatch.setattr(triple_extractor, "wait_for_groq", _noop_wait)
    monkeypatch.setattr(triple_extractor, "_get_llm", lambda _llm_id: fake_llm)

    triples = await triple_extractor.TripleExtractor().extract(
        "p1",
        {
            "results": (
                "On SciFact, SparseSciBERT achieves 74.2 F1 across all evaluation splits, "
                "outperforming SciBERT (69.8 F1) and BM25 (61.5 F1) while reducing memory."
            )
        },
        {"models": ["SparseSciBERT"], "datasets": ["SciFact"]},
    )
    assert len(triples) == 1
    assert triples[0]["relation"] == "ACHIEVES"
    assert len(fake_llm.calls) == 1
