"""
app.py — Main Streamlit entrypoint
Modular single-page UI: auth → sidebar → upload → analysis → chat
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import requests  # noqa: E402
import sseclient  # noqa: E402
import streamlit as st  # noqa: E402

from src.research_intelligence_system.config.settings import settings  # noqa: E402
from src.research_intelligence_system.constants import (  # noqa: E402
    LLM_OPTIONS,
    MAX_POLLS,
    POLL_INTERVAL,
)

from frontend.styles import GLOBAL_CSS, THINKING_HTML  # noqa: E402
from frontend.analysis_ui import render_analysis  # noqa: E402
from frontend.auth_ui import render_login_page  # noqa: E402
from frontend.export_ui import clean_paper_name  # noqa: E402
from frontend.page_viewer import render_view_page_button  # noqa: E402
from frontend.sidebar_ui import render_sidebar  # noqa: E402

BACKEND = settings.BACKEND_ORIGIN_URL

st.set_page_config(
    page_title="Research AI",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


@st.cache_resource
def _http_session() -> requests.Session:
    return requests.Session()


# ── Session init ──────────────────────────────────────────────────────────────
def _restore_session(sid: str) -> bool:
    try:
        r = _http_session().get(f"{BACKEND}/auth/session/{sid}", timeout=5)
        if r.status_code == 200:
            data = r.json()
            st.session_state.token = data["token"]
            st.session_state.refresh_token = data.get("refresh_token")
            st.session_state.user = data["user"]
            st.query_params.pop("sid", None)
            return True
    except Exception:
        pass
    st.query_params.pop("sid", None)
    return False


def _init() -> None:
    defaults = {
        "token": None,
        "refresh_token": None,
        "user": None,
        "current_chat_id": None,
        "chats": {},
        "chats_loaded": False,
        "llm_id": LLM_OPTIONS[0],
        "allow_search": False,
        "analysis_cache": {},
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)

    if not st.session_state.token:
        sid = st.query_params.get("sid")
        if sid:
            _restore_session(sid)


_init()


# ── API helper ────────────────────────────────────────────────────────────────
def _headers() -> Dict:
    return {"Authorization": f"Bearer {st.session_state.token}"}


def _refresh_access_token() -> bool:
    refresh_tok = st.session_state.get("refresh_token")
    if not refresh_tok:
        return False
    try:
        r = _http_session().post(
            f"{BACKEND}/auth/refresh",
            json={"refresh_token": refresh_tok},
            timeout=10,
        )
        if r.status_code == 200:
            data = r.json()
            st.session_state.token = data["access_token"]
            st.session_state.refresh_token = data.get("refresh_token", refresh_tok)
            return True
    except Exception:
        pass
    st.session_state.token = None
    st.session_state.refresh_token = None
    return False


def _api(method: str, path: str, show_error: bool = True, **kw):
    session = _http_session()
    try:
        r = getattr(session, method)(f"{BACKEND}{path}", headers=_headers(), timeout=60, **kw)
        if r.status_code == 401 and _refresh_access_token():
            r = getattr(session, method)(f"{BACKEND}{path}", headers=_headers(), timeout=60, **kw)
        return r
    except Exception as e:
        if show_error:
            st.error(f"Connection error: {e}")
        return None


# ── Chat management ───────────────────────────────────────────────────────────
def _sync_chat_status(cid: str, chat: Dict) -> None:
    if chat.get("ready") and chat.get("analyzed"):
        return
    r2 = _api("get", f"/chats/{cid}/analysis-status", show_error=False)
    if r2 and r2.status_code == 200:
        status = r2.json().get("status", "")
        if status == "complete":
            chat["ready"] = chat["analyzed"] = True
            return
        if status in ("running", "pending", "ready"):
            chat["ready"] = True
            return
    if not chat.get("ready"):
        r3 = _api("get", f"/chats/{cid}/status", show_error=False)
        if r3 and r3.status_code == 200 and r3.json().get("status") == "ready":
            chat["ready"] = True


def _load_chats() -> None:
    r = _api("get", "/chats", show_error=False)
    if not r or r.status_code != 200:
        return
    for c in r.json():
        cid = c["id"]
        if cid not in st.session_state.chats:
            st.session_state.chats[cid] = {
                "title": c["title"],
                "messages": [],
                "ready": False,
                "analyzed": False,
                "llm_id": c["llm_id"],
            }
        elif c["title"] != "New Chat":
            st.session_state.chats[cid]["title"] = c["title"]

        _sync_chat_status(cid, st.session_state.chats[cid])
    st.session_state.chats_loaded = True


def _new_chat() -> None:
    r = _api(
        "post",
        "/chats",
        json={
            "title": "New Chat",
            "llm_id": st.session_state.llm_id,
            "allow_search": st.session_state.allow_search,
        },
    )
    if r and r.status_code == 201:
        data = r.json()
        cid = data["id"]
        st.session_state.chats[cid] = {
            "title": data["title"],
            "messages": [],
            "ready": False,
            "analyzed": False,
            "llm_id": data["llm_id"],
        }
        st.session_state.current_chat_id = cid
        st.rerun()


def _delete_chat(cid: str) -> None:
    _api("delete", f"/chats/{cid}")
    st.session_state.chats.pop(cid, None)
    st.session_state.analysis_cache.pop(cid, None)
    if st.session_state.current_chat_id == cid:
        st.session_state.current_chat_id = None
    st.rerun()


def _switch_chat(cid: str) -> None:
    st.session_state.current_chat_id = cid
    chat = st.session_state.chats[cid]
    if not chat["messages"]:
        r = _api("get", f"/chats/{cid}/history")
        if r and r.status_code == 200:
            chat["messages"] = r.json()
    _sync_chat_status(cid, chat)
    st.rerun()


# ── Upload & analysis ─────────────────────────────────────────────────────────
def _upload(cid: str, file) -> tuple[str, str]:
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


def _poll_ingest(cid: str) -> str:
    bar = st.progress(0, text="Processing PDF …")
    i = 0
    while True:
        time.sleep(POLL_INTERVAL)
        try:
            r = _api("get", f"/chats/{cid}/status", show_error=False)
            s = r.json().get("status", "unknown") if r else "unknown"
        except Exception:
            s = "unknown"
        i += 1
        bar.progress(min(int(i / MAX_POLLS * 100), 95), text=f"⏳ {s} ({i * POLL_INTERVAL:.0f}s)")
        if s == "ready":
            bar.progress(100, text="✅ Indexed!")
            return "ready"
        if s == "failed":
            bar.empty()
            return "failed"
        if i > MAX_POLLS * 3:
            bar.empty()
            return "timeout"


def _trigger_analysis(cid: str) -> bool:
    r = _api("post", f"/chats/{cid}/analyze", show_error=True)
    if not r or r.status_code != 200:
        st.error("Failed to start analysis.")
        return False

    bar = st.progress(0, text="🤖 Running agents …")
    i = 0
    while True:
        time.sleep(3)
        try:
            r = _api("get", f"/chats/{cid}/analysis-status", show_error=False)
            s = r.json().get("status", "unknown") if r else "unknown"
        except Exception:
            s = "unknown"
        i += 1
        bar.progress(min(int(i / 30 * 100), 95), text=f"🤖 {s} ({i * 3}s)")
        if s == "complete":
            bar.progress(100, text="✅ Analysis complete!")
            return True
        if s == "failed":
            bar.empty()
            st.error("Analysis failed.")
            return False
        if i > 80:
            bar.empty()
            st.warning("Taking longer than expected — check back soon.")
            return False


def _fetch_analysis(cid: str) -> Optional[Dict]:
    r = _api("get", f"/chats/{cid}/analysis", show_error=False)
    if r and r.status_code == 200:
        return r.json()
    return None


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
            return _http_session().post(
                f"{BACKEND}/chats/{cid}/stream",
                headers=_headers(),
                json={"message": message, "llm_id": llm_id, "allow_search": allow_search},
                stream=True,
                timeout=120,
            )

        with _open_stream() as resp:
            if resp.status_code == 401 and _refresh_access_token():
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
                    _headers(),
                    chat_id,
                    paper_id,
                    int(page_num),
                    highlight=snippet,
                    key=f"chat_{msg_idx}_{cite_num}_{s_idx}",
                )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
if not st.session_state.token:
    render_login_page(BACKEND)
    st.stop()

if not st.session_state.chats_loaded:
    _load_chats()

# ── Sidebar ───────────────────────────────────────────────────────────────────
action = render_sidebar(LLM_OPTIONS, _api)
if action == "__new__":
    _new_chat()
elif action and action.startswith("__select__"):
    _switch_chat(action.replace("__select__", ""))
elif action and action.startswith("__delete__"):
    _delete_chat(action.replace("__delete__", ""))

# ── Landing ───────────────────────────────────────────────────────────────────
if not st.session_state.current_chat_id:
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

cid = st.session_state.current_chat_id
chat = st.session_state.chats[cid]

# ── Chat title ────────────────────────────────────────────────────────────────
st.markdown(
    f"<h1 style='font-family:Space Mono,monospace;font-size:1.4rem;"
    f"font-weight:700;letter-spacing:-0.03em;margin-bottom:4px'>"
    f"{chat['title']}</h1>",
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
        for f in files:
            with st.spinner(f"Uploading {f.name} …"):
                outcome, detail = _upload(cid, f)
            if outcome == "duplicate":
                chat["ready"] = True
                st.info(f"ℹ️ {f.name} is already uploaded in this chat.")
                continue
            if outcome != "ok":
                st.error(f"Upload failed ({f.name}): {detail}")
                continue
            status = _poll_ingest(cid)
            if status == "ready":
                chat["ready"] = True
                st.success(f"✅ {f.name} indexed successfully!")
            elif status == "failed":
                st.error(f"❌ Indexing failed: {f.name}")
            else:
                chat["ready"] = True
                st.warning("Still processing — you can continue.")
        st.rerun()

if not chat["ready"]:
    st.markdown(
        "<div style='text-align:center;padding:40px;color:#55556a;"
        "font-size:0.9rem'>Upload at least one PDF to begin.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

# ── Get Analysis ──────────────────────────────────────────────────────────────
if not chat.get("analyzed"):
    st.markdown(
        '<div class="analysis-banner">'
        "✅ Paper ready — run the full multi-agent analysis pipeline to extract "
        "entities, summaries, research gaps, knowledge graph, comparison, and literature review."
        "</div>",
        unsafe_allow_html=True,
    )
    if st.button("⬡ Run Analysis", type="primary", use_container_width=True):
        success = _trigger_analysis(cid)
        if success:
            chat["analyzed"] = True
            data = _fetch_analysis(cid)
            if data:
                st.session_state.analysis_cache[cid] = data
        st.rerun()

# ── Analysis results ──────────────────────────────────────────────────────────
if chat.get("analyzed"):
    analysis = st.session_state.analysis_cache.get(cid)
    if not analysis:
        analysis = _fetch_analysis(cid)
        if analysis:
            st.session_state.analysis_cache[cid] = analysis
    if analysis:
        render_analysis(analysis, backend_url=BACKEND, headers=_headers(), chat_id=cid)

# ── Chat history ──────────────────────────────────────────────────────────────
st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
for msg_idx, msg in enumerate(chat["messages"]):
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
            st.session_state.llm_id,
            st.session_state.allow_search,
        )

    chat["messages"].append(
        {"role": "assistant", "content": answer, "source": "stream", "sources": sources}
    )
    st.rerun()
