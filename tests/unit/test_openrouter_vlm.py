"""Unit tests for unified OpenRouter LLM chat model and free VLM figure description."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.research_intelligence_system.rag import llm as llm_mod
from src.research_intelligence_system.tools import openrouter_vlm


class _MockResponse:
    def __init__(self, status_code: int, payload: dict, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self) -> dict:
        return self._payload


def test_openrouter_chat_model_fallback_and_usage(monkeypatch) -> None:
    calls = []

    def _fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json["model"])
        if len(calls) == 1:
            return _MockResponse(429, {}, text="rate limited")
        return _MockResponse(
            200,
            {
                "choices": [{"message": {"content": "Grounded answer from fallback model."}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            },
        )

    monkeypatch.setattr(llm_mod.requests, "post", _fake_post)
    monkeypatch.setattr(llm_mod.settings, "OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setattr(
        llm_mod.settings,
        "OPENROUTER_FALLBACK_MODELS",
        "nvidia/nemotron-3.5-super-vl:free,google/gemma-4-31b-it:free",
    )

    model = llm_mod.OpenRouterChatModel(model="openrouter/free", temperature=0.0)
    msg = model.invoke("Summarize SciFact results.")
    assert msg.content == "Grounded answer from fallback model."
    assert msg.usage_metadata == {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18}
    assert calls == ["openrouter/free", "nvidia/nemotron-3.5-super-vl:free"]


@pytest.mark.asyncio
async def test_openrouter_vlm_no_key_noop(monkeypatch) -> None:
    monkeypatch.setattr(openrouter_vlm.settings, "OPENROUTER_API_KEY", None)
    assert await openrouter_vlm.describe_figure(b"\x89PNGfake", caption="Figure 1") == ""
    fig = SimpleNamespace(image_bytes=b"\x89PNGfake", caption="Figure 1", ocr_text="")
    assert await openrouter_vlm.describe_figures_batch([fig]) == 0
    assert fig.ocr_text == ""


@pytest.mark.asyncio
async def test_openrouter_vlm_describes_batch_with_fallback_and_cap(monkeypatch) -> None:
    seen_payloads = []

    def _fake_post(url, headers=None, json=None, timeout=None):
        seen_payloads.append(json)
        if json["model"] == "openrouter/free":
            return _MockResponse(503, {}, text="overloaded")
        return _MockResponse(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": "Bar chart comparing BM25 (61.5 F1), SciBERT (69.8), and DualColNet (73.9)."
                        }
                    }
                ]
            },
        )

    monkeypatch.setattr(openrouter_vlm.requests, "post", _fake_post)
    monkeypatch.setattr(openrouter_vlm.settings, "OPENROUTER_API_KEY", "sk-or-test-key")
    monkeypatch.setattr(openrouter_vlm.settings, "OPENROUTER_VLM_MODEL", "openrouter/free")
    monkeypatch.setattr(
        openrouter_vlm.settings,
        "OPENROUTER_FALLBACK_MODELS",
        "nvidia/nemotron-3.5-super-vl:free",
    )

    figs = [
        SimpleNamespace(image_bytes=b"\x89PNG1", caption="Figure 1: F1 bars", ocr_text=""),
        SimpleNamespace(image_bytes=b"\x89PNG2", caption="Figure 2: Latency", ocr_text=""),
    ]
    count = await openrouter_vlm.describe_figures_batch(figs, max_figures=1)
    assert count == 1
    assert "Bar chart comparing BM25" in figs[0].ocr_text
    assert figs[1].ocr_text == ""
    content_parts = seen_payloads[0]["messages"][0]["content"]
    assert content_parts[1]["type"] == "image_url"
    assert content_parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
