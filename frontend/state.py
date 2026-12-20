"""
state.py — Centralized Streamlit session_state keys and typed accessors.
Avoids scattered string literals across frontend modules.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st


class SessionKeys:
    TOKEN = "token"
    REFRESH_TOKEN = "refresh_token"
    USER = "user"
    SESSION_EXPIRED = "session_expired"
    CURRENT_CHAT_ID = "current_chat_id"
    CHATS = "chats"
    CHATS_LOADED = "chats_loaded"
    LLM_ID = "llm_id"
    ALLOW_SEARCH = "allow_search"
    ANALYSIS_CACHE = "analysis_cache"
    POLL_INGEST_CHAT_ID = "poll_ingest_chat_id"
    POLL_ANALYSIS_CHAT_ID = "poll_analysis_chat_id"
    LAST_ANALYSIS_ERROR = "last_analysis_error"
    CHAT_SEARCH = "chat_history_search"
    EXPORT_ZIP_CACHE = "_export_zip_cache"


def init_state(default_llm_id: str) -> None:
    """Ensure all session state keys exist with safe default values."""
    defaults: Dict[str, Any] = {
        SessionKeys.TOKEN: None,
        SessionKeys.REFRESH_TOKEN: None,
        SessionKeys.USER: None,
        SessionKeys.SESSION_EXPIRED: False,
        SessionKeys.CURRENT_CHAT_ID: None,
        SessionKeys.CHATS: {},
        SessionKeys.CHATS_LOADED: False,
        SessionKeys.LLM_ID: default_llm_id,
        SessionKeys.ALLOW_SEARCH: False,
        SessionKeys.ANALYSIS_CACHE: {},
        SessionKeys.POLL_INGEST_CHAT_ID: None,
        SessionKeys.POLL_ANALYSIS_CHAT_ID: None,
        SessionKeys.LAST_ANALYSIS_ERROR: "",
        SessionKeys.CHAT_SEARCH: "",
        SessionKeys.EXPORT_ZIP_CACHE: None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


# ── Auth accessors ────────────────────────────────────────────────────────────
def get_token() -> Optional[str]:
    return st.session_state.get(SessionKeys.TOKEN)


def get_refresh_token() -> Optional[str]:
    return st.session_state.get(SessionKeys.REFRESH_TOKEN)


def set_auth(token: str, refresh_token: Optional[str], user: Optional[str] = None) -> None:
    st.session_state[SessionKeys.TOKEN] = token
    st.session_state[SessionKeys.REFRESH_TOKEN] = refresh_token
    if user is not None:
        st.session_state[SessionKeys.USER] = user
    st.session_state[SessionKeys.SESSION_EXPIRED] = False


def clear_auth(expired: bool = False) -> None:
    st.session_state[SessionKeys.TOKEN] = None
    st.session_state[SessionKeys.REFRESH_TOKEN] = None
    st.session_state[SessionKeys.USER] = None
    st.session_state[SessionKeys.SESSION_EXPIRED] = expired
    st.session_state[SessionKeys.CHATS] = {}
    st.session_state[SessionKeys.CHATS_LOADED] = False
    st.session_state[SessionKeys.CURRENT_CHAT_ID] = None
    st.session_state[SessionKeys.ANALYSIS_CACHE] = {}
    st.session_state[SessionKeys.POLL_INGEST_CHAT_ID] = None
    st.session_state[SessionKeys.POLL_ANALYSIS_CHAT_ID] = None
    st.session_state[SessionKeys.EXPORT_ZIP_CACHE] = None


def is_session_expired() -> bool:
    return bool(st.session_state.get(SessionKeys.SESSION_EXPIRED, False))


def get_user() -> str:
    return str(st.session_state.get(SessionKeys.USER) or "")


# ── Chat accessors ────────────────────────────────────────────────────────────
def get_chats() -> Dict[str, Dict[str, Any]]:
    return st.session_state.setdefault(SessionKeys.CHATS, {})


def get_current_chat_id() -> Optional[str]:
    return st.session_state.get(SessionKeys.CURRENT_CHAT_ID)


def set_current_chat_id(cid: Optional[str]) -> None:
    st.session_state[SessionKeys.CURRENT_CHAT_ID] = cid


def get_chats_loaded() -> bool:
    return bool(st.session_state.get(SessionKeys.CHATS_LOADED, False))


def set_chats_loaded(loaded: bool) -> None:
    st.session_state[SessionKeys.CHATS_LOADED] = loaded


def get_llm_id(fallback: str = "openrouter/free") -> str:
    return str(st.session_state.get(SessionKeys.LLM_ID) or fallback)


def set_llm_id(llm_id: str) -> None:
    st.session_state[SessionKeys.LLM_ID] = llm_id


def get_allow_search() -> bool:
    return bool(st.session_state.get(SessionKeys.ALLOW_SEARCH, False))


def set_allow_search(allow: bool) -> None:
    st.session_state[SessionKeys.ALLOW_SEARCH] = bool(allow)


# ── Analysis & polling accessors ──────────────────────────────────────────────
def get_analysis_cache() -> Dict[str, Dict[str, Any]]:
    return st.session_state.setdefault(SessionKeys.ANALYSIS_CACHE, {})


def invalidate_chat_analysis(cid: str) -> None:
    get_analysis_cache().pop(cid, None)
    st.session_state[SessionKeys.EXPORT_ZIP_CACHE] = None


def get_poll_ingest_chat_id() -> Optional[str]:
    return st.session_state.get(SessionKeys.POLL_INGEST_CHAT_ID)


def set_poll_ingest_chat_id(cid: Optional[str]) -> None:
    st.session_state[SessionKeys.POLL_INGEST_CHAT_ID] = cid


def get_poll_analysis_chat_id() -> Optional[str]:
    return st.session_state.get(SessionKeys.POLL_ANALYSIS_CHAT_ID)


def set_poll_analysis_chat_id(cid: Optional[str]) -> None:
    st.session_state[SessionKeys.POLL_ANALYSIS_CHAT_ID] = cid


def get_last_analysis_error() -> str:
    return str(st.session_state.get(SessionKeys.LAST_ANALYSIS_ERROR) or "")


def set_last_analysis_error(err: str) -> None:
    st.session_state[SessionKeys.LAST_ANALYSIS_ERROR] = err or ""


def filter_chat_messages(messages: list, query: str) -> list:
    """Filter chat history messages by case-insensitive substring match."""
    q = (query or "").strip().lower()
    if not q:
        return list(messages)
    return [m for m in messages if q in str(m.get("content") or "").lower()]
