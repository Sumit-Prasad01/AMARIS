"""Unified OpenRouter chat LLM client (replacing Groq) with fallback and SSE streaming."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, AsyncIterator, Dict, List, Optional

import requests

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.utils.custom_exception import CustomException
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
_REQUEST_TIMEOUT_S = 60


@dataclass
class OpenRouterMessage:
    content: str
    usage_metadata: Optional[Dict[str, int]] = None


def openrouter_headers(api_key: str) -> Dict[str, str]:
    """Build standard OpenRouter HTTP authorization headers."""
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "X-Title": "AMARIS Research Intelligence System",
    }


def openrouter_base_url() -> str:
    return (getattr(settings, "OPENROUTER_BASE_URL", None) or _DEFAULT_BASE_URL).strip()


def candidate_openrouter_models(primary: Optional[str] = None) -> List[str]:
    """Return deduplicated `[primary, *fallbacks]` list of OpenRouter model IDs."""
    default_model = (getattr(settings, "OPENROUTER_DEFAULT_MODEL", "") or "openrouter/free").strip()
    first = (primary or default_model).strip() or default_model
    raw_fb = str(getattr(settings, "OPENROUTER_FALLBACK_MODELS", "") or "")
    fallbacks = [m.strip() for m in raw_fb.split(",") if m.strip()]
    ordered: List[str] = []
    for model in [first, *fallbacks]:
        if model and model not in ordered:
            ordered.append(model)
    return ordered


def _normalize_messages(prompt: Any) -> List[Dict[str, Any]]:
    if isinstance(prompt, list):
        return prompt
    return [{"role": "user", "content": str(prompt)}]


def _extract_content(raw_content: Any) -> str:
    if isinstance(raw_content, list):
        return " ".join(str(part.get("text", "")) for part in raw_content if isinstance(part, dict))
    return str(raw_content or "")


class OpenRouterChatModel:
    """Lightweight OpenRouter REST client compatible with `.invoke()` and `.astream()`."""

    def __init__(
        self,
        model: str = "openrouter/free",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        streaming: bool = True,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model or "openrouter/free"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.streaming = streaming
        self._api_key = api_key

    def _resolve_api_key(self) -> str:
        key = (self._api_key or getattr(settings, "OPENROUTER_API_KEY", None) or "").strip()
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured in environment/.env.")
        return key

    def _invoke_model_sync(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        api_key: str,
    ) -> OpenRouterMessage:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        resp = requests.post(
            openrouter_base_url(),
            headers=openrouter_headers(api_key),
            json=payload,
            timeout=_REQUEST_TIMEOUT_S,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"OpenRouter HTTP {resp.status_code} ({model}): {resp.text[:200]}")
        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenRouter returned no choices ({model}).")
        text = _extract_content((choices[0].get("message") or {}).get("content"))
        usage = data.get("usage") or {}
        usage_meta = {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
            "total_tokens": int(usage.get("total_tokens") or 0),
        }
        return OpenRouterMessage(content=text, usage_metadata=usage_meta)

    def invoke(self, prompt: Any) -> OpenRouterMessage:
        api_key = self._resolve_api_key()
        messages = _normalize_messages(prompt)
        last_err: Optional[Exception] = None
        for model in candidate_openrouter_models(self.model):
            try:
                return self._invoke_model_sync(model, messages, api_key)
            except Exception as exc:
                last_err = exc
                logger.warning(f"[OPENROUTER] model={model} failed, trying fallback: {exc}")
        raise RuntimeError(f"All OpenRouter models failed: {last_err}")

    def _stream_lines_sync(
        self, model: str, messages: List[Dict[str, Any]], api_key: str
    ) -> List[str]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        tokens: List[str] = []
        with requests.post(
            openrouter_base_url(),
            headers=openrouter_headers(api_key),
            json=payload,
            stream=True,
            timeout=_REQUEST_TIMEOUT_S,
        ) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"OpenRouter stream HTTP {resp.status_code} ({model})")
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or not raw_line.startswith("data: "):
                    continue
                data_str = raw_line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = (choices[0].get("delta") or {}).get("content")
                if delta:
                    tokens.append(str(delta))
        return tokens

    async def astream(self, prompt: Any) -> AsyncIterator[OpenRouterMessage]:
        api_key = self._resolve_api_key()
        messages = _normalize_messages(prompt)
        last_err: Optional[Exception] = None
        for model in candidate_openrouter_models(self.model):
            try:
                tokens = await asyncio.to_thread(self._stream_lines_sync, model, messages, api_key)
                if tokens:
                    for tok in tokens:
                        yield OpenRouterMessage(content=tok)
                    return
            except Exception as exc:
                last_err = exc
                logger.warning(f"[OPENROUTER STREAM] model={model} failed: {exc}")
        raise RuntimeError(f"All OpenRouter streaming models failed: {last_err}")


@lru_cache(maxsize=16)
def load_llm(
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    streaming: bool = True,
) -> OpenRouterChatModel:
    """Load and cache an OpenRouter chat/VLM model instance."""
    try:
        resolved = (
            model or getattr(settings, "OPENROUTER_DEFAULT_MODEL", None) or "openrouter/free"
        ).strip()
        logger.info(f"Loading OpenRouter LLM: {resolved}")
        return OpenRouterChatModel(
            model=resolved,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=streaming,
        )
    except Exception as e:
        logger.exception("Failed to load LLM.")
        raise CustomException("LLM loading failed.", e)
