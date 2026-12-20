"""sidebar_ui.py — Sidebar rendering"""

from __future__ import annotations
from typing import Optional

import streamlit as st

from frontend import state
from frontend.api_client import invalidate_data_caches


def render_sidebar(
    llm_options: list,
    api_fn,
    on_settings_change=None,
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
            f"{state.get_user()}</b></div>",
            unsafe_allow_html=True,
        )

        # ── Settings (synced per active chat when changed) ───────────────────
        _labels = {
            "openrouter/free": "OpenRouter Free (Auto VLM Router)",
            "nvidia/nemotron-3.5-super-vl:free": "Nemotron 3.5 Super VL (1M ctx, free)",
            "google/gemma-4-31b-it:free": "Gemma 4 31B VL (262K ctx, free)",
            "google/gemma-4-26b-a4b-it:free": "Gemma 4 26B A4B VL (262K ctx, free)",
            "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free": (
                "Nemotron 3 Nano Omni 30B (256K ctx, free)"
            ),
        }
        cur_cid = state.get_current_chat_id()
        chats = state.get_chats()
        active_chat = chats.get(cur_cid) if cur_cid else None
        prev_llm = state.get_llm_id(llm_options[0])
        prev_search = state.get_allow_search()

        def _persist_settings() -> None:
            if cur_cid and active_chat and callable(on_settings_change):
                on_settings_change(cur_cid, state.get_llm_id(llm_options[0]), state.get_allow_search())

        options = list(llm_options)
        if prev_llm not in options:
            options.insert(0, prev_llm)
        st.selectbox(
            "Model",
            options,
            key=state.SessionKeys.LLM_ID,
            format_func=lambda mid: _labels.get(mid, mid),
            label_visibility="collapsed",
            on_change=_persist_settings,
        )
        st.toggle(
            "🌐 Web Search",
            key=state.SessionKeys.ALLOW_SEARCH,
            on_change=_persist_settings,
        )
        if active_chat:
            active_chat["llm_id"] = prev_llm
            active_chat["allow_search"] = prev_search
            st.caption(f"Chat model: `{active_chat.get('llm_id', prev_llm)}`")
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
                    json={"refresh_token": state.get_refresh_token()},
                    show_error=False,
                )
                invalidate_data_caches()
                state.clear_auth(expired=False)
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

        chat_filter = st.text_input(
            "Filter chats",
            placeholder="Filter chats …",
            label_visibility="collapsed",
            key="sidebar_chat_filter",
        ).strip().lower()

        to_delete = None
        active_id = state.get_current_chat_id()
        for cid, chat in list(state.get_chats().items()):
            if chat_filter and chat_filter not in str(chat.get("title") or "").lower():
                continue
            is_active = cid == active_id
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
