"""
deps.py — Shared FastAPI dependencies and security helpers
"""

from __future__ import annotations

import hashlib
from typing import Optional

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.research_intelligence_system.services.auth_service import decode_token
from src.research_intelligence_system.services.redis_service import check_rate_limit
from src.research_intelligence_system.utils.observability import user_id_var

security = HTTPBearer()


def get_client_ip(request: Request) -> str:
    """Resolve client IP for rate-limiting and brute-force protection."""
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip() or "unknown"
    return request.client.host if request.client else "unknown"


def get_ua_hash(request: Request) -> str:
    """Short non-PII SHA-256 fingerprint of the User-Agent header."""
    ua = request.headers.get("user-agent") or ""
    return hashlib.sha256(ua.encode("utf-8")).hexdigest()[:16]


async def enforce_rate_limit(
    request: Request,
    scope: str,
    limit: int,
    window_seconds: int = 60,
    subject: Optional[str] = None,
) -> None:
    """Raise HTTP 429 with Retry-After when the fixed-window Redis limit is exceeded."""
    ident = subject or get_client_ip(request)
    allowed, retry_after = await check_rate_limit(f"{scope}:{ident}", limit, window_seconds)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


async def get_current_user(
    creds: HTTPAuthorizationCredentials = Depends(security),
) -> dict:
    """Decode JWT and return payload. Raises 401 if invalid."""
    payload = await decode_token(creds.credentials)
    if not payload:
        raise HTTPException(401, "Invalid or expired token.")
    if payload.get("sub"):
        user_id_var.set(str(payload["sub"]))
    return payload
