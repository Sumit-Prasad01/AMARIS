"""Unit tests for GroqRateLimiter rolling token window and inter-call gap."""

from __future__ import annotations

import asyncio
import pytest

from src.research_intelligence_system.core import groq_limiter


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_rate_limiter_token_window_and_gap(monkeypatch) -> None:
    clock = _FakeClock(start=1000.0)
    monkeypatch.setattr(groq_limiter.time, "monotonic", clock.monotonic)

    limiter = groq_limiter.GroqRateLimiter()
    model = "llama-3.1-8b-instant"  # budget = 5100

    assert limiter.wait_needed(model, 2000) == 0.0
    limiter.reserve(model, 4000)
    limiter.notify_complete()

    # Right after completion: gap wait is 4.0s, token wait is 0.0 (4000+1000 <= 5100)
    assert limiter.wait_needed(model, 1000) == pytest.approx(4.0, abs=1e-6)

    # Exceeding budget (4000 + 2000 > 5100): must wait for 60s window + 1s buffer = 61s
    assert limiter.wait_needed(model, 2000) == pytest.approx(61.0, abs=1e-6)

    # Advance 5s: inter-call gap satisfied, token wait is 56s
    clock.advance(5.0)
    assert limiter.wait_needed(model, 1000) == 0.0
    assert limiter.wait_needed(model, 2000) == pytest.approx(56.0, abs=1e-6)

    # Advance past 60s window: old reservation expired
    clock.advance(56.0)
    assert limiter.wait_needed(model, 2000) == 0.0


@pytest.mark.asyncio
async def test_wait_for_budget_sleeps_and_reserves(monkeypatch) -> None:
    clock = _FakeClock(start=100.0)
    slept = []

    async def _fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        clock.advance(seconds)

    monkeypatch.setattr(groq_limiter.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    limiter = groq_limiter.GroqRateLimiter()
    limiter.notify_complete()
    await limiter.wait_for_budget("llama-3.1-8b-instant", "qa", estimated_tokens=1000)

    assert slept == [pytest.approx(4.0, abs=1e-6)]
    assert limiter._used_tokens("llama-3.1-8b-instant") == 1000
