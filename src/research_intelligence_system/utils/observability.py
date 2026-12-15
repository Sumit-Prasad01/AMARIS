"""Request/pipeline contextvars and LLM token-usage tracking."""

from __future__ import annotations

import asyncio
import contextvars
from contextvars import ContextVar, Token
from typing import Any, Callable, Dict, Optional, TypeVar

T = TypeVar("T")

request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
user_id_var: ContextVar[Optional[str]] = ContextVar("user_id", default=None)
chat_id_var: ContextVar[Optional[str]] = ContextVar("chat_id", default=None)
paper_id_var: ContextVar[Optional[str]] = ContextVar("paper_id", default=None)

_stage_usage_var: ContextVar[Optional[Dict[str, Any]]] = ContextVar("stage_usage", default=None)


def get_log_context() -> Dict[str, str]:
    """Return active non-empty correlation IDs (never PII/secrets)."""
    ctx: Dict[str, str] = {}
    for key, var in (
        ("request_id", request_id_var),
        ("user_id", user_id_var),
        ("chat_id", chat_id_var),
        ("paper_id", paper_id_var),
    ):
        val = var.get()
        if val:
            ctx[key] = val
    return ctx


def begin_stage_usage() -> Token[Optional[Dict[str, Any]]]:
    """Start accumulating LLM model + token usage for the current stage."""
    return _stage_usage_var.set(
        {
            "model_name": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "has_usage": False,
        }
    )


def end_stage_usage(token: Token[Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    """Read accumulated usage for the current stage and reset the contextvar."""
    data = _stage_usage_var.get() or {}
    _stage_usage_var.reset(token)
    if not data.get("has_usage") and not data.get("model_name"):
        return {
            "model_name": None,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }
    return {
        "model_name": data.get("model_name"),
        "input_tokens": data["input_tokens"] if data.get("has_usage") else None,
        "output_tokens": data["output_tokens"] if data.get("has_usage") else None,
        "total_tokens": data["total_tokens"] if data.get("has_usage") else None,
    }


def record_llm_usage(model_name: str, response: Any) -> None:
    """Extract model and token usage from an LLM response into active stage context."""
    bucket = _stage_usage_var.get()
    if bucket is None:
        return
    resp_meta = getattr(response, "response_metadata", None)
    resolved_model = (
        resp_meta.get("model_name")
        if isinstance(resp_meta, dict) and resp_meta.get("model_name")
        else model_name
    )
    if resolved_model:
        bucket["model_name"] = str(resolved_model)

    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        tot = int(usage.get("total_tokens") or (inp + out))
        bucket["input_tokens"] += inp
        bucket["output_tokens"] += out
        bucket["total_tokens"] += tot
        bucket["has_usage"] = True
        return

    if isinstance(resp_meta, dict):
        tok = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(tok, dict):
            inp = int(tok.get("prompt_tokens") or tok.get("input_tokens") or 0)
            out = int(tok.get("completion_tokens") or tok.get("output_tokens") or 0)
            tot = int(tok.get("total_tokens") or (inp + out))
            bucket["input_tokens"] += inp
            bucket["output_tokens"] += out
            bucket["total_tokens"] += tot
            bucket["has_usage"] = True


async def run_in_context(executor: Any, fn: Callable[[], T]) -> T:
    """Run a sync callable in an executor while preserving active contextvars."""
    ctx = contextvars.copy_context()
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(executor, ctx.run, fn)
