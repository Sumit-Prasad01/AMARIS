"""analysis_ui.py — Analysis results rendering"""

from __future__ import annotations

import html
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from frontend.export_ui import clean_paper_name, render_export_button
from frontend.graph_ui import render_gap_evolution_tab, render_knowledge_graph_tab
from frontend.page_viewer import fetch_figure_png, render_view_page_button

_RELATION_COLORS = {
    "TRAINED_ON": "#6366f1",
    "EVALUATED_ON": "#10b981",
    "ACHIEVES": "#f59e0b",
    "USES": "#8b5cf6",
    "IMPROVES_OVER": "#ef4444",
    "PROPOSED_BY": "#f97316",
    "APPLIED_TO": "#06b6d4",
    "COMPARED_WITH": "#ec4899",
    "BASED_ON": "#84cc16",
    "REPLACES": "#f43f5e",
}


@st.cache_data(max_entries=32, show_spinner=False)
def _build_knowledge_graph_html(
    triples: Tuple[Tuple[str, str, str], ...],
) -> Tuple[str, int, int]:
    from pyvis.network import Network

    net = Network(
        height="480px",
        width="100%",
        bgcolor="#0a0a0f",
        font_color="#f0f0f8",
        directed=True,
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=130)

    added = set()
    edge_count = 0
    for s, r, o in triples:
        if s not in added:
            net.add_node(
                s,
                label=s,
                color="#6366f1",
                size=22,
                title=s,
                font={"color": "#f0f0f8"},
            )
            added.add(s)
        if o not in added:
            net.add_node(
                o,
                label=o,
                color="#10b981",
                size=16,
                title=o,
                font={"color": "#f0f0f8"},
            )
            added.add(o)
        net.add_edge(
            s,
            o,
            label=r,
            color=_RELATION_COLORS.get(r, "#555566"),
            title=r,
            arrows="to",
        )
        edge_count += 1

    return net.generate_html(), len(added), edge_count


def _render_knowledge_graph(papers: List[Dict]) -> None:
    try:
        triples: List[Tuple[str, str, str]] = []
        for paper in papers:
            for t in paper.get("triples", []):
                s = str(t.get("subject", "")).strip()
                r = str(t.get("relation", "")).strip().upper()
                o = str(t.get("object", "")).strip()
                if s and o:
                    triples.append((s, r, o))
                    if len(triples) >= 60:
                        break
            if len(triples) >= 60:
                break

        if not triples:
            st.info("No knowledge graph — triples not extracted yet.")
            return

        html, node_count, edge_count = _build_knowledge_graph_html(tuple(triples))
        components.html(html, height=500, scrolling=False)
        st.caption(f"⬡ {node_count} nodes · {edge_count} edges · color-coded by relation type")

    except ImportError:
        st.warning("`uv pip install pyvis` to enable graph visualization.")
    except Exception as e:
        st.error(f"Graph render error: {e}")


def _normalize_ranking(ranking) -> str:
    """
    Normalize the ranking field to a plain string regardless of whether
    the backend returned a str (new prompt format) or a list (legacy format).

    New format:  "Ranked by Top-1 (%): 1. Paper A, 2. Paper B, ..."
    Legacy format: ["Paper A", "Paper B", ...]
    """
    if isinstance(ranking, list):
        return ", ".join(f"{i + 1}. {r}" for i, r in enumerate(ranking) if str(r).strip())
    if isinstance(ranking, str):
        return ranking.strip()
    return ""


def render_analysis(
    analysis: Dict,
    backend_url: str = "",
    headers: Optional[Dict[str, str]] = None,
    chat_id: str = "",
    on_remove_paper=None,
) -> None:
    papers = analysis.get("papers", [])
    if not papers:
        return

    tab_overview, tab_graph, tab_evolution = st.tabs(
        ["📄 Analysis & Synthesis", "🕸️ Knowledge Graph", "📈 Gap Evolution"]
    )

    with tab_graph:
        if backend_url and headers and chat_id:
            render_knowledge_graph_tab(backend_url, headers, chat_id, papers)
        else:
            _render_knowledge_graph(papers=papers)

    with tab_evolution:
        if backend_url and headers and chat_id:
            render_gap_evolution_tab(backend_url, headers, chat_id)
        else:
            st.info("Connect to the backend API to view graph evolution charts.")

    with tab_overview:
        # ── Per-paper sections ────────────────────────────────────────────────
        _render_overview_tab(
            analysis, papers, backend_url, headers, chat_id, on_remove_paper=on_remove_paper
        )


def _render_overview_tab(
    analysis: Dict,
    papers: List[Dict],
    backend_url: str,
    headers: Optional[Dict[str, str]],
    chat_id: str,
    on_remove_paper=None,
) -> None:
    # ── At-a-glance per-paper cards ───────────────────────────────────────────
    if len(papers) >= 1:
        card_cols = st.columns(min(len(papers), 3))
        for idx, p in enumerate(papers):
            cname = html.escape(clean_paper_name(p.get("filename", "Paper"), default="Paper"))
            q_val = float(p.get("quality_score") or 0.0)
            f_val = float(p.get("faithfulness_score") if p.get("faithfulness_score") is not None else 1.0)
            p_gaps = p.get("research_gaps") or []
            top_gap_raw = ""
            if p_gaps:
                first_g = p_gaps[0]
                top_gap_raw = str(first_g.get("gap") if isinstance(first_g, dict) else first_g)[:100]
            top_gap_txt = html.escape(top_gap_raw or "No major gaps flagged.")
            with card_cols[idx % len(card_cols)]:
                st.markdown(
                    "<div style='padding:10px 12px;border:1px solid rgba(165,180,252,0.2);"
                    "border-radius:10px;background:rgba(99,102,241,0.06);margin-bottom:10px'>"
                    f"<div style='font-weight:600;font-size:0.86rem;margin-bottom:4px'>{cname}</div>"
                    f"<div style='font-size:0.76rem;color:#a5b4fc;margin-bottom:4px'>"
                    f"Quality {q_val:.1f}/10 · Faithfulness {f_val:.0%} · {len(p_gaps)} gap(s)</div>"
                    f"<div style='font-size:0.74rem;color:#9ea0b8'>{top_gap_txt}</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )

    # ── Per-paper sections ────────────────────────────────────────────────────
    for p_idx, paper in enumerate(papers):
        fname = paper.get("filename", "Paper")
        paper_id = str(paper.get("paper_id") or "")
        entities = paper.get("entities", {})
        summary = paper.get("refined_summary", "")
        summaries = paper.get("summaries", {})
        gaps = paper.get("research_gaps", [])
        dirs = paper.get("future_directions", [])
        quality = paper.get("quality_score", 0)
        hall_score = paper.get("hallucination_score", 0.0)
        faith_score = paper.get("faithfulness_score", 1.0)
        hall_sents = paper.get("hallucinated_sentences", [])
        sent_support = paper.get("summary_sentence_support", [])
        similar = paper.get("similar_papers", [])
        clean_name = clean_paper_name(fname, default="Paper")

        # paper header + optional remove control
        hdr_cols = st.columns([0.88, 0.12])
        with hdr_cols[0]:
            st.markdown(
                f"<div class='paper-header'>"
                f"<span style='font-size:1.3rem'>📄</span>"
                f"<span class='paper-title'>{clean_name}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with hdr_cols[1]:
            if callable(on_remove_paper) and paper_id and chat_id:
                if st.button(
                    "🗑 Remove",
                    key=f"rm_paper_{chat_id}_{paper_id}",
                    help=f"Remove {clean_name} from this chat",
                ):
                    on_remove_paper(chat_id, paper_id)

        # metrics row
        c1, c2, c3 = st.columns(3)
        c1.metric("Quality Score", f"{quality:.1f} / 10")
        c2.metric("Faithfulness", f"{faith_score:.0%}")
        c3.metric(
            "Hallucination",
            f"{hall_score:.0%}",
            delta="⚠ High" if hall_score > 0.3 else None,
            delta_color="inverse" if hall_score > 0.3 else "off",
        )

        # ── Summary ───────────────────────────────────────────────────────────
        with st.expander("📋 Summary", expanded=True):
            if sent_support:
                for s_idx, item in enumerate(sent_support):
                    sent_txt = html.escape(str(item.get("sentence") or ""))
                    if not sent_txt:
                        continue
                    is_sup = bool(item.get("is_supported", True))
                    pg = item.get("best_page")
                    failed_checks = item.get("checks_failed") or []
                    ent_val = item.get("entailment")
                    ent_txt = (
                        f" · ent {float(ent_val):.2f}" if isinstance(ent_val, (int, float)) else ""
                    )
                    if is_sup and pg:
                        badge = (
                            "<span style='font-size:0.72rem;padding:1px 6px;border-radius:4px;"
                            "background:rgba(16,185,129,0.16);color:#10b981;margin-left:6px'>"
                            f"p. {int(pg)}{ent_txt}</span>"
                        )
                    elif not is_sup:
                        reason_lbl = (
                            f"⚠ {html.escape(str(failed_checks[0]))}"
                            if failed_checks
                            else "⚠ Unsupported"
                        )
                        badge = (
                            "<span style='font-size:0.72rem;padding:1px 6px;border-radius:4px;"
                            "background:rgba(245,158,11,0.18);color:#f59e0b;margin-left:6px'>"
                            f"{reason_lbl}</span>"
                        )
                    else:
                        badge = ""
                    st.markdown(f"{sent_txt}{badge}", unsafe_allow_html=True)
                    if is_sup and pg and chat_id and paper_id and backend_url and headers:
                        render_view_page_button(
                            backend_url,
                            headers,
                            chat_id,
                            paper_id,
                            int(pg),
                            highlight=str(item.get("best_evidence") or item.get("sentence") or ""),
                            key=f"sum_{p_idx}_{s_idx}",
                            label=f"View p. {int(pg)}",
                        )
            elif summary:
                st.markdown(summary)
            if summaries:
                st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
                for section, text in summaries.items():
                    if text and section not in ("overall", "comprehensive"):
                        st.markdown(
                            f"<div style='margin-bottom:10px'>"
                            f"<span style='font-size:0.72rem;color:#8888aa;"
                            f"text-transform:uppercase;letter-spacing:0.08em'>"
                            f"{section}</span><br>"
                            f"<span style='font-size:0.9rem;color:#d0d0e8'>{text}</span>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
            if hall_score > 0.3 and hall_sents:
                st.warning(
                    f"⚠️ {len(hall_sents)} sentence(s) may not be fully "
                    f"supported by the source paper."
                )
                for s in hall_sents[:3]:
                    st.markdown(
                        f'<div class="gap-item">❓ {s}</div>',
                        unsafe_allow_html=True,
                    )

        # ── Entities ──────────────────────────────────────────────────────────
        with st.expander("🔬 Entities"):
            cols = st.columns(3)
            for col, (label, key) in zip(
                cols,
                [("🤖 Models", "models"), ("📊 Datasets", "datasets"), ("📏 Metrics", "metrics")],
            ):
                with col:
                    st.markdown(
                        f"<div style='font-size:0.72rem;color:#8888aa;"
                        f"text-transform:uppercase;letter-spacing:0.08em;"
                        f"margin-bottom:8px'>{label}</div>",
                        unsafe_allow_html=True,
                    )
                    for e in entities.get(key, []):
                        st.markdown(
                            f'<span class="entity-tag">{e}</span>',
                            unsafe_allow_html=True,
                        )

            for label, key in [("🔧 Methods", "methods"), ("📋 Tasks", "tasks")]:
                items = entities.get(key, [])
                if items:
                    st.markdown(
                        f"<div style='margin-top:12px;font-size:0.72rem;"
                        f"color:#8888aa;text-transform:uppercase;"
                        f"letter-spacing:0.08em;margin-bottom:8px'>{label}</div>",
                        unsafe_allow_html=True,
                    )
                    for e in items:
                        st.markdown(
                            f'<span class="entity-tag">{e}</span>',
                            unsafe_allow_html=True,
                        )

        # ── Research Gaps ─────────────────────────────────────────────────────
        with st.expander("🔍 Research Gaps & Future Directions"):
            if gaps:
                st.markdown(
                    "<div style='font-size:0.72rem;color:#8888aa;"
                    "text-transform:uppercase;letter-spacing:0.08em;"
                    "margin-bottom:12px'>Ranked by novelty score</div>",
                    unsafe_allow_html=True,
                )
                for i, gap in enumerate(gaps, 1):
                    if isinstance(gap, dict):
                        gs = gap.get("novelty_score", 0)
                        color = "#ef4444" if gs >= 8 else "#f59e0b" if gs >= 6 else "#6366f1"
                        st.markdown(
                            f'<div class="gap-item">'
                            f'<div style="display:flex;justify-content:space-between;'
                            f'margin-bottom:4px">'
                            f'<span style="font-weight:600;font-size:0.88rem">#{i} {gap["gap"]}</span>'
                            f'<span style="font-family:Space Mono,monospace;font-size:0.8rem;'
                            f'color:{color}">{gs:.1f}</span>'
                            f"</div>"
                            f'<div style="font-size:0.78rem;color:#8888aa;margin-top:4px">'
                            f"📎 {gap.get('supporting_evidence', '')}</div>"
                            f'<div style="font-size:0.78rem;color:#6366f1;margin-top:2px">'
                            f"🧪 {gap.get('suggested_experiment', '')}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f'<div class="gap-item">{gap}</div>',
                            unsafe_allow_html=True,
                        )
            else:
                st.info("No research gaps detected.")

            if dirs:
                st.markdown(
                    "<div style='margin-top:16px;font-size:0.72rem;color:#8888aa;"
                    "text-transform:uppercase;letter-spacing:0.08em;"
                    "margin-bottom:8px'>Future Directions</div>",
                    unsafe_allow_html=True,
                )
                for d in dirs:
                    st.markdown(f"→ {d}")

        # ── Figures ───────────────────────────────────────────────────────────
        figures = paper.get("figures", [])
        if figures:
            with st.expander(f"🖼️ Figures ({len(figures)})"):
                for fig in figures:
                    f_id = str(fig.get("id") or "")
                    f_page = fig.get("page", 1)
                    f_cap = html.escape(str(fig.get("caption") or f"Figure on page {f_page}"))
                    st.markdown(f"**p. {f_page}** — {f_cap}", unsafe_allow_html=True)
                    if fig.get("has_image") and f_id and backend_url and headers and chat_id:
                        img_bytes = fetch_figure_png(backend_url, headers, chat_id, paper_id, f_id)
                        if img_bytes:
                            st.image(img_bytes, caption=f"Page {f_page}", use_container_width=True)
                    desc = str(fig.get("description") or "").strip()
                    if desc:
                        st.caption(desc)

        # ── References (Resolved vs. Unresolved) ──────────────────────────────
        refs = paper.get("references", [])
        if refs:
            ref_stats = paper.get("reference_stats") or {}
            res_n = int(ref_stats.get("resolved", sum(1 for r in refs if r.get("resolved"))))
            tot_n = int(ref_stats.get("total", len(refs)))
            rate = float(ref_stats.get("resolution_rate", res_n / max(1, tot_n)))
            with st.expander(f"📑 References ({res_n}/{tot_n} resolved — {rate:.0%})"):
                ref_tab_res, ref_tab_unres = st.tabs(
                    [f"Resolved ({res_n})", f"Unresolved ({tot_n - res_n})"]
                )
                with ref_tab_res:
                    resolved_items = [r for r in refs if r.get("resolved")]
                    if not resolved_items:
                        st.info("No resolved references yet.")
                    for r in resolved_items:
                        r_title = html.escape(str(r.get("title") or "Untitled"))
                        r_year = f" ({r['year']})" if r.get("year") else ""
                        r_src = html.escape(str(r.get("resolved_source") or "scholar"))
                        badges = (
                            "<span style='font-size:0.7rem;padding:1px 6px;border-radius:4px;"
                            "background:rgba(56,189,248,0.16);color:#38bdf8;margin-left:6px'>"
                            f"{r_src}</span>"
                        )
                        if r.get("linked_paper_id"):
                            badges += (
                                "<span style='font-size:0.7rem;padding:1px 6px;border-radius:4px;"
                                "background:rgba(16,185,129,0.16);color:#10b981;margin-left:6px'>"
                                "In this chat</span>"
                            )
                        meta_parts = []
                        if r.get("venue"):
                            meta_parts.append(html.escape(str(r["venue"])))
                        if r.get("doi"):
                            meta_parts.append(f"DOI: {html.escape(str(r['doi']))}")
                        elif r.get("arxiv_id"):
                            meta_parts.append(f"arXiv:{html.escape(str(r['arxiv_id']))}")
                        url = str(r.get("url") or "")
                        link_html = (
                            f" · <a href='{html.escape(url)}' target='_blank' "
                            "style='color:#6366f1;text-decoration:none'>Open →</a>"
                            if url
                            else ""
                        )
                        st.markdown(
                            f"<div style='padding:6px 0;border-bottom:1px solid #1e1e2a;"
                            f"font-size:0.84rem'><b>[{r.get('ref_index', '')}]</b> "
                            f"{r_title}{r_year}{badges}"
                            f"<div style='font-size:0.75rem;color:#8888aa'>"
                            f"{' · '.join(meta_parts)}{link_html}</div></div>",
                            unsafe_allow_html=True,
                        )
                with ref_tab_unres:
                    unresolved_items = [r for r in refs if not r.get("resolved")]
                    if not unresolved_items:
                        st.success("All parsed references resolved.")
                    for r in unresolved_items:
                        raw_txt = html.escape(
                            str(r.get("raw_text") or r.get("title") or "")[:240]
                        )
                        st.markdown(
                            f"<div style='padding:5px 0;border-bottom:1px solid #1e1e2a;"
                            f"font-size:0.8rem;color:#a0a0b8'>"
                            f"<b>[{r.get('ref_index', '')}]</b> {raw_txt}</div>",
                            unsafe_allow_html=True,
                        )

        # ── Related Papers (arXiv + OpenAlex + Semantic Scholar) ──────────────
        if similar:
            with st.expander(f"🔗 Related Papers ({len(similar)})"):
                for p in similar[:8]:
                    src_list = p.get("sources") or ([p["source"]] if p.get("source") else ["arxiv"])
                    src_badges = " ".join(
                        "<span style='font-size:0.7rem;padding:1px 6px;border-radius:4px;"
                        "background:rgba(99,102,241,0.16);color:#a5b4fc;margin-left:4px'>"
                        f"{html.escape(str(s))}</span>"
                        for s in src_list
                    )
                    why = html.escape(str(p.get("why_suggested") or ""))
                    why_html = (
                        f"<div style='font-size:0.75rem;color:#38bdf8;margin-bottom:4px'>"
                        f"Why suggested: {why}</div>"
                        if why
                        else ""
                    )
                    p_url = html.escape(str(p.get("url") or "#"))
                    p_title = html.escape(str(p.get("title") or "Unknown"))
                    p_abs = html.escape(str(p.get("abstract") or "")[:200])
                    st.markdown(
                        f"<div style='padding:12px 0;border-bottom:1px solid #1e1e2a'>"
                        f"<div style='font-weight:600;font-size:0.9rem;margin-bottom:4px'>"
                        f"{p_title}"
                        f"<span style='color:#55556a;font-weight:400;margin-left:8px'>"
                        f"({p.get('year', '')})</span>{src_badges}</div>"
                        f"{why_html}"
                        f"<div style='font-size:0.82rem;color:#8888aa;margin-bottom:6px'>"
                        f"{p_abs}…</div>"
                        f"<a href='{p_url}' target='_blank' "
                        f"style='font-size:0.8rem;color:#6366f1;text-decoration:none'>"
                        f"View paper →</a>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

    # Cross-paper gaps (only shown for multi-paper chats)
    cross = analysis.get("cross_paper_gaps", {})
    if cross and cross.get("gaps"):
        with st.expander("🔀 Cross-Paper Research Gaps"):
            if cross.get("field_insight"):
                st.markdown(
                    "<div style='margin-bottom:12px;padding:12px 16px;"
                    "background:rgba(99,102,241,0.06);border-radius:8px;"
                    f"font-size:0.88rem'>💡 {cross['field_insight']}</div>",
                    unsafe_allow_html=True,
                )
            for i, gap in enumerate(cross["gaps"], 1):
                st.markdown(
                    f'<div class="gap-item">'
                    f"<b>#{i} [{gap['novelty_score']:.1f}/10]</b> {gap['gap']}<br>"
                    f"<small>📄 {gap.get('paper_1', '')} × {gap.get('paper_2', '')}</small><br>"
                    f"<small>📎 {gap.get('supporting_evidence', '')}</small><br>"
                    f"<small>🧪 {gap.get('suggested_experiment', '')}</small>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ── Cross-paper: Comparison ───────────────────────────────────────────────
    comp = analysis.get("comparison", {})
    if comp:
        with st.expander("📊 Comparison"):
            if comp.get("positioning"):
                st.markdown(
                    f"<div style='margin-bottom:12px;padding:12px 16px;"
                    f"background:rgba(99,102,241,0.06);"
                    f"border-radius:8px;font-size:0.88rem'>"
                    f"<b style='color:#a5b4fc'>Positioning:</b> "
                    f"{comp['positioning']}</div>",
                    unsafe_allow_html=True,
                )
            if comp.get("evolution_trends"):
                st.markdown(
                    f"<div style='margin-bottom:16px;font-size:0.88rem;"
                    f"color:#8888aa'><b style='color:#d0d0e8'>Evolution:</b> "
                    f"{comp['evolution_trends']}</div>",
                    unsafe_allow_html=True,
                )

            # ── Comparison table ──────────────────────────────────────────────
            table = comp.get("comparison_table", {})
            if table and table.get("headers") and table.get("rows"):
                df = pd.DataFrame(table["rows"], columns=table["headers"])
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,  # ← Bug 2 fix: remove row index column
                )

            ranking_str = _normalize_ranking(comp.get("ranking", ""))
            if ranking_str:
                st.markdown(
                    f"<div style='margin-top:12px;padding:10px 14px;"
                    f"background:rgba(99,102,241,0.04);border-radius:8px;"
                    f"font-size:0.85rem;color:#d0d0e8'>"
                    f"<span style='font-size:0.7rem;color:#55556a;"
                    f"text-transform:uppercase;letter-spacing:0.08em;"
                    f"display:block;margin-bottom:6px'>Ranking</span>"
                    f"{ranking_str}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ── Cross-paper: Literature Review ────────────────────────────────────────
    lit = analysis.get("literature_review", {})
    if lit and lit.get("review_text"):
        with st.expander("📚 Literature Review"):
            themes = lit.get("themes", [])
            if themes:
                theme_html = " <span style='color:#55556a'>·</span> ".join(
                    [
                        f"<span style='color:#a5b4fc'>"
                        f"{t if isinstance(t, str) else t.get('gap', str(t))}"
                        f"</span>"
                        for t in themes
                    ]
                )
                st.markdown(
                    f"<div style='margin-bottom:14px;font-size:0.82rem'>"
                    f"<span style='color:#55556a;text-transform:uppercase;"
                    f"font-size:0.7rem;letter-spacing:0.08em'>Themes</span><br>"
                    f"{theme_html}</div>",
                    unsafe_allow_html=True,
                )
            st.markdown(lit["review_text"])
            if lit.get("research_gaps_summary"):
                st.markdown(
                    f"<div style='margin-top:14px;padding:12px 16px;"
                    f"background:rgba(99,102,241,0.06);border-radius:8px;"
                    f"font-size:0.85rem'><b style='color:#a5b4fc'>Gaps:</b> "
                    f"{lit['research_gaps_summary']}</div>",
                    unsafe_allow_html=True,
                )
            if lit.get("future_directions"):
                st.markdown(
                    f"<div style='margin-top:10px;font-size:0.85rem;"
                    f"color:#8888aa'><b style='color:#d0d0e8'>Future:</b> "
                    f"{lit['future_directions']}</div>",
                    unsafe_allow_html=True,
                )
            bibliography = lit.get("bibliography") or []
            if bibliography:
                st.markdown(
                    "<div style='margin-top:14px;font-size:0.72rem;color:#8888aa;"
                    "text-transform:uppercase;letter-spacing:0.08em;"
                    "margin-bottom:6px'>Bibliography</div>",
                    unsafe_allow_html=True,
                )
                for b in bibliography:
                    line = html.escape(str(b.get("formatted") or b.get("title") or ""))
                    st.markdown(
                        f"<div style='font-size:0.8rem;color:#b8b8cc;margin-bottom:3px'>"
                        f"{line}</div>",
                        unsafe_allow_html=True,
                    )

    # ── Export ────────────────────────────────────────────────────────────────
    render_export_button(analysis)
