from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional, Tuple

from jose import JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import (
    ACCESS_TTL,
    ALGORITHM,
    MIN_PASSWORD_LEN,
    REFRESH_TTL,
)
from src.research_intelligence_system.database.models import User
from src.research_intelligence_system.services.redis_service import (
    blocklist_token,
    consume_refresh_token,
    is_token_blocked,
    revoke_refresh_token,
    store_refresh_token,
)
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

pwd_ctx = CryptContext(schemes=["bcrypt"], deprecated="auto")
_DUMMY_HASH: Optional[str] = None
_COMMON_PASSWORDS = frozenset(
    {
        "1234567890",
        "0123456789",
        "password123",
        "password1234",
        "qwerty12345",
        "admin12345",
        "admin123456",
        "letmein123",
        "letmein1234",
        "welcome1234",
        "iloveyou123",
        "research123",
    }
)


def _get_dummy_hash() -> str:
    global _DUMMY_HASH
    if _DUMMY_HASH is None:
        _DUMMY_HASH = pwd_ctx.hash("constant-time-dummy-password-verifier")
    return _DUMMY_HASH


# ── Password ──────────────────────────────────────────────────────────────────
def validate_password_strength(password: str) -> None:
    """Enforce minimum length and block trivially common passwords."""
    if not password or len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LEN} characters long.")
    lowered = password.strip().lower()
    if lowered in _COMMON_PASSWORDS or len(set(password)) < 4 or lowered.isdigit():
        raise ValueError("Password is too common or weak. Choose a stronger password.")


def hash_password(plain: str) -> str:
    return pwd_ctx.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    return pwd_ctx.verify(plain, hashed)


# ── JWT ───────────────────────────────────────────────────────────────────────
def create_token(user_id: str, email: str, username: str) -> str:
    jti = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "email": email,
        "username": username,
        "type": "access",
        "jti": jti,
        "iat": now,
        "exp": now + timedelta(minutes=ACCESS_TTL),
    }
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=ALGORITHM)


async def create_refresh_token(user_id: str, email: str, username: str) -> str:
    jti = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "email": email,
        "username": username,
        "type": "refresh",
        "jti": jti,
        "iat": now,
        "exp": now + timedelta(minutes=REFRESH_TTL),
    }
    token = jwt.encode(payload, settings.SECRET_KEY, algorithm=ALGORITHM)
    await store_refresh_token(jti, user_id, REFRESH_TTL * 60)
    return token


async def decode_token(token: str) -> Optional[dict]:
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("type") == "refresh":
            return None
        if await is_token_blocked(payload["jti"]):
            return None
        return payload
    except JWTError:
        return None


async def rotate_refresh_token(refresh_token: str) -> Optional[Tuple[str, str]]:
    """Verify and rotate a single-use refresh token, returning (new_access, new_refresh)."""
    try:
        payload = jwt.decode(refresh_token, settings.SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("type") != "refresh":
            return None
        jti = payload.get("jti")
        user_id = payload.get("sub")
        if not jti or not user_id:
            return None
        stored_uid = await consume_refresh_token(jti)
        if not stored_uid or stored_uid != str(user_id):
            return None
        email = payload.get("email", "")
        username = payload.get("username", "")
        new_access = create_token(str(user_id), email, username)
        new_refresh = await create_refresh_token(str(user_id), email, username)
        return new_access, new_refresh
    except JWTError:
        return None


# ── Register ──────────────────────────────────────────────────────────────────
async def register_user(db: AsyncSession, email: str, username: str, password: str) -> User:
    validate_password_strength(password)
    existing = await db.scalar(select(User).where(User.email == email))
    if existing:
        raise ValueError("Email already registered.")

    existing_username = await db.scalar(select(User).where(User.username == username))
    if existing_username:
        raise ValueError("Username already taken.")

    hashed_pw = await asyncio.to_thread(hash_password, password)
    user = User(email=email, username=username, password=hashed_pw)
    db.add(user)
    await db.commit()
    await db.refresh(user)
    logger.info("Registered new user.")
    return user


# ── Login ─────────────────────────────────────────────────────────────────────
async def login_user(db: AsyncSession, email: str, password: str) -> Optional[str]:
    user = await db.scalar(select(User).where(User.email == email, User.is_active.is_(True)))
    if not user:
        await asyncio.to_thread(verify_password, password, _get_dummy_hash())
        return None
    if not await asyncio.to_thread(verify_password, password, user.password):
        return None
    return create_token(str(user.id), user.email, user.username)


# ── Logout ────────────────────────────────────────────────────────────────────
async def logout_user(token: str, refresh_token: Optional[str] = None) -> None:
    try:
        payload = jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"verify_exp": False},
        )
        exp = payload.get("exp", 0)
        ttl = max(0, exp - int(datetime.now(timezone.utc).timestamp()))
        await blocklist_token(payload["jti"], ttl)
    except JWTError:
        pass
    if refresh_token:
        try:
            r_payload = jwt.decode(
                refresh_token,
                settings.SECRET_KEY,
                algorithms=[ALGORITHM],
                options={"verify_exp": False},
            )
            if r_payload.get("type") == "refresh" and r_payload.get("jti"):
                await revoke_refresh_token(r_payload["jti"])
        except JWTError:
            pass
