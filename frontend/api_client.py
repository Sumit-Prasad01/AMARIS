"""
api_client.py — Resilient Streamlit API client with timeouts, retries on
idempotent GETs, automatic JWT refresh, uniform error toasts, session-expiry
handling, and short-TTL Streamlit data caching.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

from frontend import state

_RETRYABLE_STATUS = frozenset({502, 503, 504})
_DEFAULT_GET_TIMEOUT = 15.0
_DEFAULT_MUTATION_TIMEOUT = 60.0
_GET_RETRIES = 2


@st.cache_resource
def get_http_session() -> requests.Session:
    return requests.Session()


def auth_headers() -> Dict[str, str]:
    tok = state.get_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _notify_error(message: str, icon: str = "⚠️") -> None:
    toast = getattr(st, "toast", None)
    if callable(toast):
        try:
            toast(message, icon=icon)
            return
        except Exception:
            pass
    st.error(message)


def refresh_access_token(backend_url: str, session: Optional[requests.Session] = None) -> bool:
    refresh_tok = state.get_refresh_token()
    if not refresh_tok:
        state.clear_auth(expired=True)
        return False
    sess = session or get_http_session()
    try:
        r = sess.post(
            f"{backend_url}/auth/refresh",
            json={"refresh_token": refresh_tok},
            timeout=10,
        )
        if r.status_code == 200:
            data = r.json()
            state.set_auth(
                token=data["access_token"],
                refresh_token=data.get("refresh_token", refresh_tok),
            )
            return True
    except Exception:
        pass
    state.clear_auth(expired=True)
    return False


def api_request(
    backend_url: str,
    method: str,
    path: str,
    show_error: bool = True,
    retries: Optional[int] = None,
    timeout: Optional[float] = None,
    session: Optional[requests.Session] = None,
    **kw: Any,
) -> Optional[requests.Response]:
    """Send an authenticated HTTP request with retry on GET and auto token refresh."""
    meth = method.lower()
    is_get = meth == "get"
    max_retries = _GET_RETRIES if (retries is None and is_get) else int(retries or 0)
    req_timeout = (
        timeout
        if timeout is not None
        else (_DEFAULT_GET_TIMEOUT if is_get else _DEFAULT_MUTATION_TIMEOUT)
    )
    sess = session or get_http_session()
    url = f"{backend_url}{path}"

    last_exc: Optional[Exception] = None
    refreshed = False
    for attempt in range(max_retries + 1):
        try:
            resp = getattr(sess, meth)(
                url,
                headers=auth_headers(),
                timeout=req_timeout,
                **kw,
            )
            if resp.status_code == 401 and not refreshed:
                refreshed = True
                if refresh_access_token(backend_url, session=sess):
                    continue
                if show_error:
                    _notify_error("Session expired — please sign in again.", icon="🔒")
                return resp

            if is_get and resp.status_code in _RETRYABLE_STATUS and attempt < max_retries:
                time.sleep(0.25 * (attempt + 1))
                continue

            if show_error and resp.status_code >= 500:
                detail = ""
                try:
                    detail = str(resp.json().get("detail") or "")
                except Exception:
                    detail = ""
                _notify_error(detail or f"Server error ({resp.status_code}) on {path}")
            return resp
        except Exception as exc:
            last_exc = exc
            if is_get and attempt < max_retries:
                time.sleep(0.25 * (attempt + 1))
                continue
            break

    if show_error and last_exc is not None:
        _notify_error(f"Connection error: {last_exc}")
    return None


# ── Short-TTL cached GET helpers ──────────────────────────────────────────────
@st.cache_data(ttl=30, max_entries=16, show_spinner=False)
def fetch_chats_cached(backend_url: str, _token: str) -> Optional[List[Dict[str, Any]]]:
    sess = get_http_session()
    try:
        r = sess.get(
            f"{backend_url}/chats",
            headers={"Authorization": f"Bearer {_token}"},
            timeout=_DEFAULT_GET_TIMEOUT,
        )
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


@st.cache_data(ttl=60, max_entries=32, show_spinner=False)
def fetch_analysis_cached(
    backend_url: str, _token: str, chat_id: str
) -> Optional[Dict[str, Any]]:
    sess = get_http_session()
    try:
        r = sess.get(
            f"{backend_url}/chats/{chat_id}/analysis",
            headers={"Authorization": f"Bearer {_token}"},
            timeout=_DEFAULT_GET_TIMEOUT,
        )
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


def invalidate_data_caches() -> None:
    """Invalidate short-TTL cached reads after mutations."""
    fetch_chats_cached.clear()
    fetch_analysis_cached.clear()
    try:
        from frontend.graph_ui import fetch_graph, fetch_graph_evolution, fetch_persistent_gaps

        fetch_graph.clear()
        fetch_graph_evolution.clear()
        fetch_persistent_gaps.clear()
    except Exception:
        pass
