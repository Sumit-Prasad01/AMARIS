"""Shared cached PDF page preview helper for Streamlit UI."""

from __future__ import annotations

from typing import Dict, Optional

import requests
import streamlit as st

_SESSION = requests.Session()


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def fetch_page_png(
    _backend_url: str,
    _headers: Dict[str, str],
    chat_id: str,
    paper_id: str,
    page_number: int,
    highlight: str = "",
) -> Optional[bytes]:
    """Fetch highlighted PDF page PNG from backend and cache across Streamlit reruns."""
    if not chat_id or not paper_id or page_number < 1:
        return None
    params = {"highlight": highlight[:300]} if highlight else {}
    try:
        resp = _SESSION.get(
            f"{_backend_url}/chats/{chat_id}/papers/{paper_id}/page/{page_number}.png",
            headers=_headers,
            params=params,
            timeout=15,
        )
        if resp.status_code == 200 and resp.content:
            return resp.content
    except Exception:
        return None
    return None


@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def fetch_figure_png(
    _backend_url: str,
    _headers: Dict[str, str],
    chat_id: str,
    paper_id: str,
    figure_id: str,
) -> Optional[bytes]:
    """Fetch an extracted paper figure PNG from backend and cache across reruns."""
    if not chat_id or not paper_id or not figure_id:
        return None
    try:
        resp = _SESSION.get(
            f"{_backend_url}/chats/{chat_id}/papers/{paper_id}/figures/{figure_id}.png",
            headers=_headers,
            timeout=15,
        )
        if resp.status_code == 200 and resp.content:
            return resp.content
    except Exception:
        return None
    return None


def render_view_page_button(
    backend_url: str,
    headers: Dict[str, str],
    chat_id: str,
    paper_id: str,
    page_number: int,
    highlight: str = "",
    key: str = "",
    label: Optional[str] = None,
) -> None:
    """Render a toggleable button that loads and displays the cited PDF page."""
    if not chat_id or not paper_id or not page_number:
        return
    state_key = f"_show_page_{key}"
    if st.button(label or f"View page {page_number}", key=f"btn_{key}"):
        st.session_state[state_key] = not st.session_state.get(state_key, False)
    if st.session_state.get(state_key, False):
        with st.spinner(f"Loading page {page_number} …"):
            png = fetch_page_png(
                backend_url,
                headers,
                chat_id,
                paper_id,
                int(page_number),
                highlight or "",
            )
        if png:
            st.image(png, caption=f"Page {page_number}", use_container_width=True)
        else:
            st.caption("Page preview unavailable.")
