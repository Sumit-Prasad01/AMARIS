"""OpenRouter free Vision-Language Model client for describing extracted PDF figures."""

from __future__ import annotations

import asyncio
import base64
from typing import Any, List, Optional

import requests

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.rag.llm import (
    candidate_openrouter_models,
    openrouter_base_url,
    openrouter_headers,
)
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.prompt_guard import sanitize_untrusted_text

logger = get_logger(__name__)

_REQUEST_TIMEOUT_S = 30
_MAX_CONCURRENCY = 2
_MAX_TOKENS = 300

_VLM_PROMPT = (
    "You are reading a figure extracted from a scientific research paper. "
    "Describe strictly what is visible in 2-4 concise sentences: figure type "
    "(bar chart, line plot, architecture diagram, table image, etc.), axis labels "
    "and legend items, key numeric values or comparisons, and main components. "
    "Do not speculate beyond the image."
)


def _candidate_models() -> List[str]:
    primary = (getattr(settings, "OPENROUTER_VLM_MODEL", "") or "openrouter/free").strip()
    return candidate_openrouter_models(primary)


def _call_openrouter_sync(
    image_bytes: bytes,
    caption: str,
    model: str,
    api_key: str,
    base_url: str,
    mime_type: str = "image/png",
) -> Optional[str]:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    prompt = f"{_VLM_PROMPT}\nPaper caption: {caption}" if caption else _VLM_PROMPT
    payload = {
        "model": model,
        "max_tokens": _MAX_TOKENS,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                    },
                ],
            }
        ],
    }
    resp = requests.post(
        base_url,
        headers=openrouter_headers(api_key),
        json=payload,
        timeout=_REQUEST_TIMEOUT_S,
    )
    if resp.status_code != 200:
        logger.warning(
            f"[OPENROUTER VLM] model={model} status={resp.status_code}: {resp.text[:160]}"
        )
        return None
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        return None
    content = (choices[0].get("message") or {}).get("content") or ""
    if isinstance(content, list):
        content = " ".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    cleaned = sanitize_untrusted_text(str(content).strip(), source="openrouter_vlm")
    return cleaned or None


async def describe_figure(
    image_bytes: bytes,
    caption: str = "",
    mime_type: str = "image/png",
) -> str:
    """Describe a single extracted figure using OpenRouter free VLM models with fallback."""
    if not getattr(settings, "ENABLE_FIGURE_VLM", True):
        return ""
    api_key = (getattr(settings, "OPENROUTER_API_KEY", None) or "").strip()
    if not api_key or not image_bytes:
        return ""

    base_url = openrouter_base_url()
    for model in _candidate_models():
        try:
            text = await asyncio.to_thread(
                _call_openrouter_sync,
                image_bytes,
                caption,
                model,
                api_key,
                base_url,
                mime_type,
            )
            if text:
                logger.info(f"[OPENROUTER VLM] described figure via {model} ({len(text)} chars)")
                return text
        except Exception as exc:
            logger.warning(f"[OPENROUTER VLM] model={model} failed: {exc}")
    return ""


async def describe_figures_batch(
    figures: List[Any],
    max_figures: Optional[int] = None,
) -> int:
    """Populate `fig.ocr_text` for up to `max_figures` extracted figures concurrently."""
    if not figures or not getattr(settings, "ENABLE_FIGURE_VLM", True):
        return 0
    api_key = (getattr(settings, "OPENROUTER_API_KEY", None) or "").strip()
    if not api_key:
        logger.debug("[OPENROUTER VLM] OPENROUTER_API_KEY unset; skipping figure VLM descriptions")
        return 0

    cap = int(
        max_figures
        if max_figures is not None
        else getattr(settings, "VLM_MAX_FIGURES_PER_PAPER", 8)
    )
    targets = [
        f for f in figures if getattr(f, "image_bytes", None) and not getattr(f, "ocr_text", "")
    ][:cap]
    if not targets:
        return 0

    sem = asyncio.Semaphore(_MAX_CONCURRENCY)
    described = 0

    async def _run_one(fig: Any) -> bool:
        async with sem:
            desc = await describe_figure(
                image_bytes=fig.image_bytes,
                caption=str(getattr(fig, "caption", "") or ""),
            )
            if desc:
                fig.ocr_text = desc
                return True
            return False

    results = await asyncio.gather(*[_run_one(f) for f in targets], return_exceptions=True)
    for r in results:
        if r is True:
            described += 1
    return described
