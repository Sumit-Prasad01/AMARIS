"""sidebar_ui.py — Sidebar rendering"""

from __future__ import annotations
from typing import Optional

import streamlit as st


def render_sidebar(
    llm_options: list,
    api_fn,
) -> Optional[str]:
    """
    Render sidebar. Returns action string ("__new__", "__select__<cid>",
    "__delete__<cid>") if a sidebar action button was pressed, else None.
    """
    with st.sidebar:
        # ── Brand ─────────────────────────────────────────────────────────
        st.markdown(
            """
        <div style='padding:16px 0 8px'>
            <div style='font-family:Space Mono,monospace;font-size:1.1rem;
                        font-weight:700;letter-spacing:-0.03em;
                        color:#f0f0f8'>
                ⬡ Research AI
            </div>
            <div style='font-size:0.72rem;color:#55556a;
                        letter-spacing:0.06em;text-transform:uppercase;
                        margin-top:2px'>
                Multi-Agent Intelligence
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"<div style='font-size:0.8rem;color:#8888aa;padding:0 0 12px'>"
            f"Signed in as <b style='color:#a5b4fc'>"
            f"{st.session_state.user}</b></div>",
            unsafe_allow_html=True,
        )

        # ── Settings ───────────────────────────────────────────────────────
        _labels = {
            "openrouter/free": "OpenRouter Free (Auto VLM Router)",
            "nvidia/nemotron-3.5-super-vl:free": "Nemotron 3.5 Super VL (1M ctx, free)",
            "google/gemma-4-31b-it:free": "Gemma 4 31B VL (262K ctx, free)",
            "google/gemma-4-26b-a4b-it:free": "Gemma 4 26B A4B VL (262K ctx, free)",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free": (
                "Nemotron 3 Nano Omni 30B (256K ctx, free)"
            ),
        }
        st.selectbox(
            "Model",
            llm_options,
            key="llm_id",
            format_func=lambda mid: _labels.get(mid, mid),
            label_visibility="collapsed",
        )
        st.toggle("🌐 Web Search", key="allow_search")
        st.divider()

        # ── Actions ────────────────────────────────────────────────────────
        col1, col2 = st.columns(2)
        with col1:
            if st.button("＋ New Chat", use_container_width=True):
                return "__new__"
        with col2:
            if st.button("Sign Out", use_container_width=True):
                sid = st.query_params.get("sid")
                if sid:
                    api_fn("delete", f"/auth/session/{sid}", show_error=False)
                api_fn(
                    "post",
                    "/auth/logout",
                    json={"refresh_token": st.session_state.get("refresh_token")},
                    show_error=False,
                )
                st.session_state.update(
                    {
                        "token": None,
                        "refresh_token": None,
                        "user": None,
                        "chats": {},
                        "chats_loaded": False,
                        "current_chat_id": None,
                        "analysis_cache": {},
                        "_export_zip_cache": None,
                    }
                )
                st.query_params.clear()
                st.rerun()

        st.divider()

        # ── Chat list ──────────────────────────────────────────────────────
        st.markdown(
            "<div style='font-size:0.72rem;color:#55556a;"
            "letter-spacing:0.08em;text-transform:uppercase;"
            "margin-bottom:8px'>Your Chats</div>",
            unsafe_allow_html=True,
        )

        to_delete = None
        for cid, chat in list(st.session_state.chats.items()):
            is_active = cid == st.session_state.current_chat_id
            is_analyzed = chat.get("analyzed", False)
            is_ready = chat.get("ready", False)

            status_dot = "🟢" if is_active else "✅" if is_analyzed else "📄" if is_ready else "○"
            title = chat["title"][:30] + ("…" if len(chat["title"]) > 30 else "")

            cols = st.columns([0.82, 0.18])
            if cols[0].button(
                f"{status_dot} {title}",
                key=f"sel_{cid}",
                use_container_width=True,
            ):
                return f"__select__{cid}"
            if cols[1].button("✕", key=f"del_{cid}", help="Delete chat"):
                to_delete = cid

        if to_delete:
            return f"__delete__{to_delete}"

    return None
