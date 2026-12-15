"""
auth_router.py — Authentication, token refresh, and session endpoints
POST /auth/register
POST /auth/login
POST /auth/refresh
POST /auth/logout
GET  /auth/session/{session_id}
DELETE /auth/session/{session_id}
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import enforce_rate_limit, get_client_ip, get_ua_hash
from api.schemas import LoginRequest, LogoutRequest, RefreshRequest, RegisterRequest
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import ALGORITHM, LOGIN_FAIL_LIMIT
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.services.auth_service import (
    create_refresh_token,
    login_user,
    logout_user,
    register_user,
    rotate_refresh_token,
)
from src.research_intelligence_system.services.redis_service import (
    clear_login_failures,
    create_session,
    delete_session,
    get_login_failures,
    get_session,
    record_login_failure,
)

router = APIRouter(prefix="/auth", tags=["auth"])
security = HTTPBearer()


@router.post("/register", status_code=201)
async def register(
    req: RegisterRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    await enforce_rate_limit(request, "auth_register", limit=5, window_seconds=60)
    try:
        user = await register_user(db, req.email, req.username, req.password)
        return {"id": str(user.id), "email": user.email, "username": user.username}
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/login")
async def login(
    req: LoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    await enforce_rate_limit(request, "auth_login", limit=10, window_seconds=60)
    fail_key = hashlib.sha256(
        f"{req.email.lower()}:{get_client_ip(request)}".encode("utf-8")
    ).hexdigest()[:24]

    fails, retry_after = await get_login_failures(fail_key)
    if fails >= LOGIN_FAIL_LIMIT:
        raise HTTPException(
            status_code=429,
            detail="Too many failed login attempts. Try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    token = await login_user(db, req.email, req.password)
    if not token:
        fails, retry_after = await record_login_failure(fail_key)
        if fails >= LOGIN_FAIL_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Too many failed login attempts. Try again later.",
                headers={"Retry-After": str(retry_after)},
            )
        if fails > 0:
            await asyncio.sleep(min(0.5, 0.05 * (2 ** max(0, fails - 1))))
        raise HTTPException(401, "Invalid credentials.")

    await clear_login_failures(fail_key)

    refresh_token: Optional[str] = None
    try:
        claims = jwt.decode(token, settings.SECRET_KEY, algorithms=[ALGORITHM])
        if claims.get("sub"):
            refresh_token = await create_refresh_token(
                str(claims["sub"]),
                str(claims.get("email", req.email)),
                str(claims.get("username", "")),
            )
    except JWTError:
        refresh_token = None

    ua_hash = get_ua_hash(request)
    sig = inspect.signature(create_session)
    if "refresh_token" in sig.parameters or "ua_hash" in sig.parameters:
        session_id = await create_session(
            token, req.email, refresh_token=refresh_token, ua_hash=ua_hash
        )
    else:
        session_id = await create_session(token, req.email)

    resp = {"access_token": token, "token_type": "bearer", "session_id": session_id}
    if refresh_token:
        resp["refresh_token"] = refresh_token
    return resp


@router.post("/refresh")
async def refresh(req: RefreshRequest, request: Request):
    await enforce_rate_limit(request, "auth_refresh", limit=20, window_seconds=60)
    rotated = await rotate_refresh_token(req.refresh_token)
    if not rotated:
        raise HTTPException(401, "Invalid or expired refresh token.")
    new_access, new_refresh = rotated
    return {
        "access_token": new_access,
        "refresh_token": new_refresh,
        "token_type": "bearer",
    }


@router.post("/logout")
async def logout(
    creds: HTTPAuthorizationCredentials = Depends(security),
    req: Optional[LogoutRequest] = Body(default=None),
):
    refresh_tok = req.refresh_token if req else None
    sig = inspect.signature(logout_user)
    if "refresh_token" in sig.parameters and refresh_tok:
        await logout_user(creds.credentials, refresh_token=refresh_tok)
    else:
        await logout_user(creds.credentials)
    return {"message": "Logged out."}


@router.get("/session/{session_id}")
async def restore_session(session_id: str, request: Request):
    data = await get_session(session_id)
    if not data:
        raise HTTPException(401, "Session expired.")
    stored_ua = data.get("ua_hash")
    if stored_ua and stored_ua != get_ua_hash(request):
        raise HTTPException(401, "Session validation failed.")
    return {
        "token": data["token"],
        "user": data["user"],
        **({"refresh_token": data["refresh_token"]} if data.get("refresh_token") else {}),
    }


@router.delete("/session/{session_id}")
async def remove_session(session_id: str):
    await delete_session(session_id)
    return {"message": "Session deleted."}
