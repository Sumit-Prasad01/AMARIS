"""
app.py — Main Streamlit entrypoint
Modular single-page UI: auth → sidebar → upload → non-blocking fragments → analysis → chat
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import sseclient  # noqa: E402
import streamlit as st  # noqa: E402

from src.research_intelligence_system.config.settings import settings  # noqa: E402
from src.research_intelligence_system.constants import LLM_OPTIONS  # noqa: E402

from frontend import state  # noqa: E402
from frontend.state import filter_chat_messages  # noqa: E402
from frontend.analysis_ui import render_analysis  # noqa: E402
from frontend.api_client import (  # noqa: E402
    api_request,
    auth_headers,
    fetch_analysis_cached,
    fetch_chats_cached,
    get_http_session,
    invalidate_data_caches,
    refresh_access_token,
)
from frontend.auth_ui import render_login_page  # noqa: E402
from frontend.export_ui import clean_paper_name  # noqa: E402
from frontend.page_viewer import render_view_page_button  # noqa: E402
from frontend.sidebar_ui import render_sidebar  # noqa: E402
from frontend.styles import GLOBAL_CSS, THINKING_HTML  # noqa: E402

BACKEND = settings.BACKEND_ORIGIN_URL

st.set_page_config(
    page_title="Research AI",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


# ── Session init ──────────────────────────────────────────────────────────────
def _restore_session(sid: str) -> bool:
    try:
        r = get_http_session().get(f"{BACKEND}/auth/session/{sid}", timeout=5)
        if r.status_code == 200:
            data = r.json()
            state.set_auth(
                token=data["token"],
                refresh_token=data.get("refresh_token"),
                user=data["user"],
            )
            st.query_params.pop("sid", None)
            return True
    except Exception:
        pass
    st.query_params.pop("sid", None)
    return False


def _init() -> None:
    state.init_state(LLM_OPTIONS[0])
    if not state.get_token():
        sid = st.query_params.get("sid")
        if sid:
            _restore_session(sid)


_init()


def _api(method: str, path: str, show_error: bool = True, **kw: Any):
    return api_request(BACKEND, method, path, show_error=show_error, **kw)


def _stage_badge(status: str) -> str:
    return {
        "succeeded": "✅",
        "complete": "✅",
        "skipped": "⏭️",
        "running": "⏳",
        "failed": "❌",
        "cancelled": "🛑",
    }.get(status, "○")


# ── Chat management ───────────────────────────────────────────────────────────
def _sync_chat_status(cid: str, chat: Dict[str, Any]) -> None:
    if chat.get("ready") and chat.get("analyzed"):
        return
    r2 = _api("get", f"/chats/{cid}/analysis-status", show_error=False)
    if r2 and r2.status_code == 200:
        data = r2.json()
        status = data.get("status", "")
        if status == "complete":
            chat["ready"] = chat["analyzed"] = True
            return
        if status in ("running", "pending"):
            chat["ready"] = True
            state.set_poll_analysis_chat_id(cid)
            return
        if status == "failed":
            chat["ready"] = True
            if data.get("error"):
                chat["analysis_error"] = data["error"]
            return
        if status == "ready":
            chat["ready"] = True
            return
    if not chat.get("ready"):
        r3 = _api("get", f"/chats/{cid}/status", show_error=False)
        if r3 and r3.status_code == 200:
            s = r3.json().get("status", "")
            if s == "ready":
                chat["ready"] = True
            elif s == "processing":
                state.set_poll_ingest_chat_id(cid)


def _load_chats() -> None:
    tok = state.get_token()
    if not tok:
        return
    items = fetch_chats_cached(BACKEND, tok)
    if items is None:
        return
    chats = state.get_chats()
    for c in items:
        cid = c["id"]
        if cid not in chats:
            chats[cid] = {
                "title": c["title"],
                "messages": [],
                "ready": False,
                "analyzed": False,
                "llm_id": c.get("llm_id", LLM_OPTIONS[0]),
                "allow_search": bool(c.get("allow_search", False)),
            }
        else:
            if c["title"] != "New Chat":
                chats[cid]["title"] = c["title"]
            chats[cid]["llm_id"] = c.get("llm_id", chats[cid].get("llm_id", LLM_OPTIONS[0]))
            chats[cid]["allow_search"] = bool(
                c.get("allow_search", chats[cid].get("allow_search", False))
            )
        _sync_chat_status(cid, chats[cid])
    state.set_chats_loaded(True)


def _new_chat() -> None:
    r = _api(
        "post",
        "/chats",
        json={
            "title": "New Chat",
            "llm_id": state.get_llm_id(LLM_OPTIONS[0]),
            "allow_search": state.get_allow_search(),
        },
    )
    if r and r.status_code == 201:
        data = r.json()
        cid = data["id"]
        state.get_chats()[cid] = {
            "title": data["title"],
            "messages": [],
            "ready": False,
            "analyzed": False,
            "llm_id": data["llm_id"],
            "allow_search": bool(data.get("allow_search", False)),
        }
        state.set_current_chat_id(cid)
        invalidate_data_caches()
        st.rerun()


def _delete_chat(cid: str) -> None:
    _api("delete", f"/chats/{cid}")
    state.get_chats().pop(cid, None)
    state.invalidate_chat_analysis(cid)
    if state.get_current_chat_id() == cid:
        state.set_current_chat_id(None)
    if state.get_poll_analysis_chat_id() == cid:
        state.set_poll_analysis_chat_id(None)
    if state.get_poll_ingest_chat_id() == cid:
        state.set_poll_ingest_chat_id(None)
    invalidate_data_caches()
    st.rerun()


def _switch_chat(cid: str) -> None:
    state.set_current_chat_id(cid)
    chat = state.get_chats()[cid]
    state.set_llm_id(chat.get("llm_id", LLM_OPTIONS[0]))
    state.set_allow_search(bool(chat.get("allow_search", False)))
    if not chat["messages"]:
        r = _api("get", f"/chats/{cid}/history")
        if r and r.status_code == 200:
            chat["messages"] = r.json()
    _sync_chat_status(cid, chat)
    st.rerun()


def _update_chat_settings(cid: str, llm_id: str, allow_search: bool) -> None:
    chat = state.get_chats().get(cid)
    if chat is not None:
        chat["llm_id"] = llm_id
        chat["allow_search"] = allow_search
    r = _api(
        "patch",
        f"/chats/{cid}",
        json={"llm_id": llm_id, "allow_search": allow_search},
        show_error=False,
    )
    if r and r.status_code == 200:
        invalidate_data_caches()


def _remove_paper(cid: str, paper_id: str) -> None:
    r = _api("delete", f"/chats/{cid}/papers/{paper_id}")
    if r and r.status_code == 200:
        state.invalidate_chat_analysis(cid)
        invalidate_data_caches()
        refreshed = _fetch_analysis(cid, force_refresh=True)
        chat = state.get_chats().get(cid)
        if refreshed and refreshed.get("papers"):
            state.get_analysis_cache()[cid] = refreshed
        elif chat is not None:
            chat["analyzed"] = False
            _sync_chat_status(cid, chat)
        st.rerun()


# ── Upload & analysis ─────────────────────────────────────────────────────────
def _upload(cid: str, file) -> Tuple[str, str]:
    r = _api(
        "post",
        f"/chats/{cid}/upload",
        files={"file": (file.name, file.getvalue(), "application/pdf")},
    )
    if r is None:
        return "error", "Connection failed."
    if r.status_code == 200:
        return "ok", ""
    try:
        detail = r.json().get("detail", r.text)
    except Exception:
        detail = r.text
    if r.status_code == 409:
        return "duplicate", detail
    return "error", detail


def _start_analysis(cid: str, resume: bool = True, force: bool = False) -> bool:
    r = _api(
        "post",
        f"/chats/{cid}/analyze",
        params={"resume": str(resume).lower(), "force": str(force).lower()},
        show_error=True,
    )
    if r and r.status_code == 200:
        state.set_poll_analysis_chat_id(cid)
        state.set_last_analysis_error("")
        chat = state.get_chats().get(cid)
        if chat is not None:
            chat.pop("analysis_error", None)
        return True
    if r is not None:
        try:
            detail = r.json().get("detail", f"HTTP {r.status_code}")
        except Exception:
            detail = f"HTTP {r.status_code}"
        st.error(f"Failed to start analysis: {detail}")
    return False


def _cancel_analysis(cid: str) -> None:
    r = _api("post", f"/chats/{cid}/analysis/cancel", show_error=True)
    if r and r.status_code == 200:
        st.info("Cancellation requested — stopping after the current stage.")


def _fetch_analysis(cid: str, force_refresh: bool = False) -> Optional[Dict[str, Any]]:
    tok = state.get_token()
    if not tok:
        return None
    if force_refresh:
        fetch_analysis_cached.clear()
    return fetch_analysis_cached(BACKEND, tok, cid)


# ── Non-blocking polling fragments ────────────────────────────────────────────
@st.fragment(run_every="2s")
def _ingest_status_fragment(cid: str) -> None:
    r = _api("get", f"/chats/{cid}/status", show_error=False)
    if not r or r.status_code != 200:
        st.caption("⏳ Checking PDF processing status …")
        return
    data = r.json()
    s = data.get("status", "unknown")
    if s == "ready":
        chat = state.get_chats().get(cid)
        if chat is not None:
            chat["ready"] = True
        state.set_poll_ingest_chat_id(None)
        invalidate_data_caches()
        st.success("✅ PDF indexed and ready!")
        st.rerun()
    elif s == "failed":
        state.set_poll_ingest_chat_id(None)
        st.error(f"❌ Indexing failed: {data.get('error') or 'unknown error'}")
        st.rerun()
    else:
        st.info("⏳ Indexing PDF in background — you can browse other chats while waiting.")


@st.fragment(run_every="3s")
def _analysis_status_fragment(cid: str) -> None:
    r = _api("get", f"/chats/{cid}/analysis-status", show_error=False)
    if not r or r.status_code != 200:
        st.caption("🤖 Checking analysis progress …")
        return
    data = r.json()
    status = data.get("status", "unknown")
    stages = data.get("stages") or []

    done_n = sum(1 for stg in stages if stg.get("status") in ("succeeded", "complete", "skipped"))
    total_n = max(len(stages), 1)
    if status == "running":
        st.progress(min(int(done_n / total_n * 100), 95), text=f"🤖 Running analysis ({done_n}/{len(stages)} stages finished)")
        if stages:
            with st.expander("Stage progress", expanded=True):
                for stg in stages[-12:]:
                    dur = stg.get("duration_ms")
                    dur_txt = f" ({dur / 1000:.1f}s)" if isinstance(dur, (int, float)) else ""
                    st.caption(
                        f"{_stage_badge(str(stg.get('status') or ''))} "
                        f"`{stg.get('stage', '')}`{dur_txt}"
                    )
        if st.button("🛑 Cancel Analysis", key=f"cancel_btn_{cid}"):
            _cancel_analysis(cid)
        return

    if status == "complete":
        chat = state.get_chats().get(cid)
        if chat is not None:
            chat["analyzed"] = True
            chat.pop("analysis_error", None)
        state.set_poll_analysis_chat_id(None)
        invalidate_data_caches()
        data_payload = _fetch_analysis(cid, force_refresh=True)
        if data_payload:
            state.get_analysis_cache()[cid] = data_payload
        st.success("✅ Analysis complete!")
        st.rerun()

    if status == "failed":
        err_msg = str(data.get("error") or "Analysis did not complete.")
        chat = state.get_chats().get(cid)
        if chat is not None:
            chat["analysis_error"] = err_msg
        state.set_poll_analysis_chat_id(None)
        state.set_last_analysis_error(err_msg)
        st.error(f"❌ Analysis stopped: {err_msg}")
        st.rerun()


# ── Streaming ─────────────────────────────────────────────────────────────────
_RE_LIST_ITEM = re.compile(r"(\S)\s{0,2}(\d+\.\s+\*\*)")
_RE_SUMMARY_HDR = re.compile(r"(\S)\s{0,2}(\*\*Summary)")
_RE_MULTI_NL = re.compile(r"\n{3,}")


def _fix_format(text: str) -> str:
    text = _RE_LIST_ITEM.sub(r"\1\n\n\2", text)
    text = _RE_SUMMARY_HDR.sub(r"\1\n\n\2", text)
    text = _RE_MULTI_NL.sub("\n\n", text)
    return text.strip()


def _read_sse_stream(resp, placeholder) -> Tuple[str, List[Dict]]:
    full = ""
    sources: List[Dict] = []
    final_answer = ""
    for event in sseclient.SSEClient(resp).events():
        if event.data == "[DONE]":
            break
        if event.event == "sources":
            try:
                payload = json.loads(event.data)
                if isinstance(payload, dict):
                    sources = list(payload.get("sources") or [])
                    final_answer = str(payload.get("answer") or "")
            except Exception:
                pass
            continue
        if event.event and event.event != "message":
            continue
        if event.data.startswith("[ERROR]"):
            return event.data, []
        full += event.data.replace(chr(160), " ")
        placeholder.markdown(full + "▌", unsafe_allow_html=True)
    return final_answer or full, sources


def _stream_answer(
    cid: str, message: str, llm_id: str, allow_search: bool
) -> Tuple[str, List[Dict]]:
    placeholder = st.empty()
    placeholder.markdown(THINKING_HTML, unsafe_allow_html=True)
    full = ""
    sources: List[Dict] = []
    try:

        def _open_stream():
            return get_http_session().post(
                f"{BACKEND}/chats/{cid}/stream",
                headers=auth_headers(),
                json={"message": message, "llm_id": llm_id, "allow_search": allow_search},
                stream=True,
                timeout=120,
            )

        with _open_stream() as resp:
            if resp.status_code == 401 and refresh_access_token(BACKEND):
                with _open_stream() as retried:
                    full, sources = _read_sse_stream(retried, placeholder)
            else:
                full, sources = _read_sse_stream(resp, placeholder)
            full = _fix_format(full)
        placeholder.markdown(full, unsafe_allow_html=True)
        return full, sources
    except Exception:
        r = _api(
            "post",
            f"/chats/{cid}/message",
            json={"message": message, "llm_id": llm_id, "allow_search": allow_search},
        )
        data = r.json() if r else {}
        answer = data.get("answer", "Error.")
        sources = list(data.get("sources") or [])
        placeholder.markdown(answer, unsafe_allow_html=True)
        return answer, sources


def _render_sources_expander(chat_id: str, sources: List[Dict], msg_idx: int) -> None:
    if not sources:
        return
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s_idx, src in enumerate(sources, 1):
            cite_num = src.get("index", s_idx)
            fname = html.escape(clean_paper_name(str(src.get("filename") or "Paper")))
            page_num = src.get("page", 1)
            snippet = str(src.get("snippet") or "").strip()
            score = src.get("score")
            score_txt = f" · score {score:.2f}" if isinstance(score, (int, float)) else ""
            st.markdown(f"**[{cite_num}] {fname}** · p. {page_num}{score_txt}")
            if snippet:
                st.caption(snippet)
            paper_id = str(src.get("paper_id") or "")
            if paper_id and page_num:
                render_view_page_button(
                    BACKEND,
                    auth_headers(),
                    chat_id,
                    paper_id,
                    int(page_num),
                    highlight=snippet,
                    key=f"chat_{msg_idx}_{cite_num}_{s_idx}",
                )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if not state.get_token():
    if state.is_session_expired():
        st.warning("🔒 Your session expired — please sign in again.")
    render_login_page(BACKEND)
    st.stop()

if not state.get_chats_loaded():
    _load_chats()

# ── Sidebar ───────────────────────────────────────────────────────────────────
action = render_sidebar(LLM_OPTIONS, _api, on_settings_change=_update_chat_settings)
if action == "__new__":
    _new_chat()
elif action and action.startswith("__select__"):
    _switch_chat(action.replace("__select__", ""))
elif action and action.startswith("__delete__"):
    _delete_chat(action.replace("__delete__", ""))

# ── Landing ───────────────────────────────────────────────────────────────────
cid = state.get_current_chat_id()
if not cid or cid not in state.get_chats():
    st.markdown(
        """
    <div style='display:flex;flex-direction:column;align-items:center;
                justify-content:center;min-height:60vh;text-align:center'>
        <div style='font-family:Space Mono,monospace;font-size:3rem;
                    font-weight:700;letter-spacing:-0.04em;
                    background:linear-gradient(135deg,#6366f1,#a5b4fc,#10b981);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                    margin-bottom:16px'>
            Research AI
        </div>
        <div style='color:#8888aa;font-size:1rem;max-width:480px;line-height:1.7;
                    margin-bottom:32px'>
            Upload scientific papers and get instant AI-powered analysis —
            summaries, entities, research gaps, knowledge graphs, and more.
        </div>
        <div style='color:#55556a;font-size:0.82rem'>
            ← Create a new chat to get started
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.stop()

chat = state.get_chats()[cid]

# ── Chat title ────────────────────────────────────────────────────────────────
st.markdown(
    f"<h1 style='font-family:Space Mono,monospace;font-size:1.4rem;"
    f"font-weight:700;letter-spacing:-0.03em;margin-bottom:4px'>"
    f"{html.escape(str(chat['title']))}</h1>",
    unsafe_allow_html=True,
)

# ── PDF Upload ────────────────────────────────────────────────────────────────
with st.expander("📎 Upload PDF(s)", expanded=not chat["ready"]):
    files = st.file_uploader(
        "Drop research papers here",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"up_{cid}",
        label_visibility="collapsed",
    )
    if files and st.button("Upload & Process", type="primary"):
        any_queued = False
        for f in files:
            with st.spinner(f"Uploading {f.name} …"):
                outcome, detail = _upload(cid, f)
            if outcome == "duplicate":
                chat["ready"] = True
                st.warning(f"ℹ️ Duplicate skipped: {f.name} is already uploaded in this chat.")
                continue
            if outcome != "ok":
                st.error(f"Upload failed ({f.name}): {detail}")
                continue
            any_queued = True
            st.toast(f"Queued {f.name} for indexing.", icon="📄")
        if any_queued:
            state.set_poll_ingest_chat_id(cid)
            invalidate_data_caches()
            st.rerun()

if state.get_poll_ingest_chat_id() == cid:
    _ingest_status_fragment(cid)

if not chat["ready"]:
    st.markdown(
        "<div style='text-align:center;padding:40px;color:#55556a;"
        "font-size:0.9rem'>Upload at least one PDF to begin.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# ── Run / Resume / Cancel Analysis ────────────────────────────────────────────
if state.get_poll_analysis_chat_id() == cid:
    _analysis_status_fragment(cid)
elif not chat.get("analyzed"):
    st.markdown(
        '<div class="analysis-banner">'
        "✅ Paper ready — run the full multi-agent analysis pipeline to extract "
        "entities, summaries, references, research gaps, knowledge graph, comparison, "
        "and literature review."
        "</div>",
        unsafe_allow_html=True,
    )
    prev_err = chat.get("analysis_error") or state.get_last_analysis_error()
    if prev_err:
        st.warning(f"Previous run stopped: {prev_err}")
        a1, a2 = st.columns(2)
        with a1:
            if st.button("↻ Resume Failed Analysis", type="primary", use_container_width=True):
                if _start_analysis(cid, resume=True, force=False):
                    st.rerun()
        with a2:
            if st.button("⬡ Rerun From Scratch", use_container_width=True):
                if _start_analysis(cid, resume=False, force=True):
                    st.rerun()
    elif st.button("⬡ Run Analysis", type="primary", use_container_width=True):
        if _start_analysis(cid, resume=True, force=False):
            st.rerun()

# ── Analysis results ──────────────────────────────────────────────────────────
if chat.get("analyzed"):
    analysis = state.get_analysis_cache().get(cid)
    if not analysis:
        analysis = _fetch_analysis(cid)
        if analysis:
            state.get_analysis_cache()[cid] = analysis
    if analysis:
        render_analysis(
            analysis,
            backend_url=BACKEND,
            headers=auth_headers(),
            chat_id=cid,
            on_remove_paper=_remove_paper,
        )

# ── Chat history with search ──────────────────────────────────────────────────
st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
history_query = ""
if chat["messages"]:
    history_query = st.text_input(
        "Search chat history",
        placeholder="Search messages in this chat …",
        key=f"{state.SessionKeys.CHAT_SEARCH}_{cid}",
    )

visible_messages = filter_chat_messages(chat["messages"], history_query)
if history_query.strip() and not visible_messages:
    st.caption(f"No messages matching `{history_query.strip()}`.")

for msg_idx, msg in enumerate(visible_messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)
        if msg["role"] == "assistant":
            if msg.get("sources"):
                _render_sources_expander(cid, msg["sources"], msg_idx)
            if msg.get("source"):
                st.caption(f"📌 {msg['source']} · 🎯 confidence {msg.get('confidence', '')}")

# ── Chat input ────────────────────────────────────────────────────────────────
user_input = st.chat_input("Ask anything about your research paper …")

if user_input:
    chat["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        answer, sources = _stream_answer(
            cid,
            user_input,
            state.get_llm_id(LLM_OPTIONS[0]),
            state.get_allow_search(),
        )

    chat["messages"].append(
        {"role": "assistant", "content": answer, "source": "stream", "sources": sources}
    )
    st.rerun()
