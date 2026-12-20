"""export_ui.py — Upgraded Phase 12 exports (ZIP, BibTeX, RIS, MD, DOCX, LaTeX)
and optional Zotero CSV/BibTeX import."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape as xml_escape

import streamlit as st

from src.research_intelligence_system.utils.exporters import (
    build_bibtex,
    build_lit_review_docx,
    build_lit_review_latex,
    build_lit_review_markdown,
    build_ris,
    parse_zotero_bibtex,
    parse_zotero_csv,
)

_HASH_PREFIX_RE = re.compile(r"^[a-f0-9]{32}_")
_PDF_EXT_RE = re.compile(r"\.pdf$", flags=re.IGNORECASE)
_EXPORT_FORMAT_VERSION = "2.0"


def clean_paper_name(filename: str, default: str = "paper") -> str:
    name = _HASH_PREFIX_RE.sub("", filename or default)
    name = _PDF_EXT_RE.sub("", name)
    return name.replace("_", " ").strip() or default


def _xml_escape(value: str) -> str:
    return xml_escape(value, {'"': "&quot;"})


def _build_summary_txt(paper: Dict) -> str:
    name = clean_paper_name(paper.get("filename", ""))
    quality = paper.get("quality_score", 0)
    faith = paper.get("faithfulness_score", 1.0)
    hall = paper.get("hallucination_score", 0.0)
    summary = paper.get("refined_summary", "No summary available.")

    lines = [
        "RESEARCH PAPER ANALYSIS",
        f"{'=' * 60}",
        f"Paper:              {name}",
        f"Quality Score:      {quality:.1f}/10",
        f"Faithfulness:       {faith:.0%}",
        f"Hallucination Rate: {hall:.0%}",
        f"Generated:          {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"{'=' * 60}",
        "",
        "COMPREHENSIVE SUMMARY",
        f"{'-' * 40}",
        summary,
        "",
        "SECTION SUMMARIES",
        f"{'-' * 40}",
    ]
    summaries = paper.get("summaries", {})
    for section, text in summaries.items():
        if text and section not in ("overall", "comprehensive"):
            lines.append(f"\n{section.upper()}:\n{text}")

    return "\n".join(lines)


def _build_entities_csv(paper: Dict) -> str:
    entities = paper.get("entities", {})
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Type", "Entity"])
    for etype in ("models", "datasets", "metrics", "methods", "tasks"):
        for e in entities.get(etype, []):
            writer.writerow([etype.rstrip("s").title(), e])
    return buf.getvalue()


def _build_gaps_csv(paper: Dict) -> str:
    gaps = paper.get("research_gaps", [])
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Rank", "Novelty Score", "Gap", "Supporting Evidence", "Suggested Experiment"])
    for i, g in enumerate(gaps, 1):
        if isinstance(g, dict):
            writer.writerow(
                [
                    i,
                    f"{float(g.get('novelty_score', 0)):.1f}",
                    g.get("gap", ""),
                    g.get("supporting_evidence", ""),
                    g.get("suggested_experiment", ""),
                ]
            )
        else:
            writer.writerow([i, "5.0", str(g), "", ""])
    return buf.getvalue()


def _build_table_csv(table: Dict[str, Any]) -> str:
    rows = table.get("rows") or []
    buf = io.StringIO()
    writer = csv.writer(buf)
    for r in rows:
        if isinstance(r, list):
            writer.writerow([str(c) for c in r])
    return buf.getvalue()


def _build_comparison_csv(comp: Dict) -> str:
    table = comp.get("comparison_table", {})
    headers = table.get("headers", [])
    rows_ = table.get("rows", [])
    if not headers or not rows_:
        return "No comparison data available."
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    for row in rows_:
        writer.writerow([str(c) for c in row])
    return buf.getvalue()


def _build_evolution_csv(curve: List[Dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "order",
            "paper_id",
            "year",
            "nodes",
            "edges",
            "gaps",
            "node_delta",
            "edge_delta",
            "gaps_closed",
            "gaps_opened",
            "closure_rate",
            "velocity",
        ]
    )
    for pt in curve:
        writer.writerow(
            [
                pt.get("order", 0),
                pt.get("paper_id", ""),
                pt.get("year", 0),
                pt.get("nodes", 0),
                pt.get("edges", 0),
                pt.get("gaps", 0),
                pt.get("node_delta", 0),
                pt.get("edge_delta", 0),
                pt.get("gaps_closed", 0),
                pt.get("gaps_opened", 0),
                pt.get("closure_rate", 0.0),
                pt.get("velocity", 0.0),
            ]
        )
    return buf.getvalue()


def _build_lit_review_txt(lit: Dict) -> str:
    themes = lit.get("themes", [])
    review = lit.get("review_text", "")
    gaps = lit.get("research_gaps_summary", "")
    future = lit.get("future_directions", "")
    quality = lit.get("overall_quality", 0)
    themes_text = " · ".join([t if isinstance(t, str) else t.get("gap", str(t)) for t in themes])
    return "\n".join(
        [
            "LITERATURE REVIEW",
            "=" * 60,
            f"Overall Quality: {quality:.1f}/10",
            f"Themes: {themes_text}",
            "-" * 40,
            review,
            "",
            "RESEARCH GAPS SUMMARY",
            "-" * 40,
            gaps,
            "",
            "FUTURE DIRECTIONS",
            "-" * 40,
            future,
        ]
    )


def _build_graph_json(papers: List[Dict]) -> Dict[str, Any]:
    nodes_map: Dict[str, Dict[str, Any]] = {}
    edges: List[Dict[str, Any]] = []
    for paper in papers:
        pid = str(paper.get("paper_id") or "")
        for t in paper.get("triples", []):
            s = str(t.get("subject", "")).strip()
            o = str(t.get("object", "")).strip()
            r = str(t.get("relation", "")).strip()
            c = float(t.get("confidence", 1.0))
            if s and s not in nodes_map:
                nodes_map[s] = {"id": s, "label": s}
            if o and o not in nodes_map:
                nodes_map[o] = {"id": o, "label": o}
            if s and o and r:
                edges.append({"source": s, "target": o, "relation": r, "confidence": c, "paper_id": pid})
    return {"nodes": list(nodes_map.values()), "edges": edges}


def _build_graphml(papers: List[Dict]) -> str:
    graph = _build_graph_json(papers)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/graphml">',
        '  <key id="relation"   for="edge" attr.name="relation"   attr.type="string"/>',
        '  <key id="confidence" for="edge" attr.name="confidence" attr.type="double"/>',
        '  <graph id="G" edgedefault="directed">',
    ]
    for node in graph["nodes"]:
        lines.append(f'    <node id="{_xml_escape(node["id"])}"/>')
    for i, e in enumerate(graph["edges"]):
        lines.append(
            f'    <edge id="e{i}" source="{_xml_escape(e["source"])}" '
            f'target="{_xml_escape(e["target"])}">'
        )
        lines.append(f'      <data key="relation">{_xml_escape(e["relation"])}</data>')
        lines.append(f'      <data key="confidence">{e["confidence"]}</data>')
        lines.append("    </edge>")
    lines += ["  </graph>", "</graphml>"]
    return "\n".join(lines)


def _build_metadata_json(analysis: Dict) -> str:
    papers = analysis.get("papers", [])
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "export_version": _EXPORT_FORMAT_VERSION,
        "papers": [
            {
                "filename": p.get("filename", ""),
                "quality_score": p.get("quality_score", 0),
                "faithfulness": p.get("faithfulness_score", 1.0),
                "hallucination": p.get("hallucination_score", 0.0),
                "entity_count": sum(
                    len(p.get("entities", {}).get(k, []))
                    for k in ("models", "datasets", "metrics", "methods")
                ),
                "triple_count": len(p.get("triples", [])),
                "table_count": len(p.get("tables", [])),
                "reference_count": len(p.get("references", [])),
                "gap_count": len(p.get("research_gaps", [])),
                "novelty_score": p.get("novelty_score", 0.0),
                "analysis_status": p.get("status", ""),
            }
            for p in papers
        ],
        "has_comparison": bool(analysis.get("comparison")),
        "has_literature_review": bool(analysis.get("literature_review", {}).get("review_text")),
    }
    return json.dumps(meta, indent=2)


def build_export_zip(
    analysis: Dict,
    extra_bib_entries: Optional[List[Dict[str, Any]]] = None,
) -> bytes:
    """Build upgraded Phase 12 ZIP archive containing JSON, CSV, BibTeX, RIS, MD, DOCX, LaTeX, GraphML, and manifest."""
    papers = analysis.get("papers", [])
    comp = analysis.get("comparison", {})
    lit = analysis.get("literature_review", {})
    evolution_curve = (analysis.get("evolution") or {}).get("curve") or []
    files_written: List[str] = []

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:

        def _write(path: str, data: str | bytes) -> None:
            zf.writestr(path, data)
            files_written.append(path)

        # per-paper outputs
        for paper in papers:
            name = clean_paper_name(paper.get("filename", "paper")).replace(" ", "_")
            prefix = f"papers/{name}/"
            _write(f"{prefix}paper.json", json.dumps(paper, indent=2, default=str))
            _write(f"{prefix}summary.txt", _build_summary_txt(paper))
            _write(f"{prefix}entities.csv", _build_entities_csv(paper))
            _write(f"{prefix}gaps.csv", _build_gaps_csv(paper))

            citations_payload = {
                "summary_sentence_support": paper.get("summary_sentence_support") or [],
                "references": paper.get("references") or [],
            }
            _write(f"{prefix}citations.json", json.dumps(citations_payload, indent=2, default=str))

            for t_idx, tbl in enumerate(paper.get("tables") or [], 1):
                if tbl.get("rows"):
                    _write(f"{prefix}tables/table_{t_idx}.csv", _build_table_csv(tbl))

        # bibliography (BibTeX + RIS)
        bib_str = build_bibtex(papers, extra_entries=extra_bib_entries)
        ris_str = build_ris(papers, extra_entries=extra_bib_entries)
        if bib_str:
            _write("references.bib", bib_str)
        if ris_str:
            _write("references.ris", ris_str)

        # cross-paper comparison
        if comp:
            _write("comparison.csv", _build_comparison_csv(comp))

        # literature review in TXT, MD, DOCX, LaTeX
        if lit and lit.get("review_text"):
            _write("literature_review.txt", _build_lit_review_txt(lit))
            _write("literature_review.md", build_lit_review_markdown(lit))
            _write("literature_review.tex", build_lit_review_latex(lit, bib_stem="references"))
            try:
                _write("literature_review.docx", build_lit_review_docx(lit))
            except Exception:
                pass

        # knowledge graph (GraphML + JSON)
        if any(p.get("triples") for p in papers):
            _write("knowledge_graph.graphml", _build_graphml(papers))
            _write("knowledge_graph.json", json.dumps(_build_graph_json(papers), indent=2))

        # graph evolution CSV
        if evolution_curve:
            _write("evolution.csv", _build_evolution_csv(evolution_curve))

        # legacy metadata + upgraded manifest
        _write("metadata.json", _build_metadata_json(analysis))
        manifest = {
            "format_version": _EXPORT_FORMAT_VERSION,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "paper_count": len(papers),
            "files": sorted(files_written) + ["manifest.json"],
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    buf.seek(0)
    return buf.read()


def render_export_button(analysis: Dict) -> None:
    """Render upgraded Export Results panel + optional Zotero import."""
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    try:
        papers = analysis.get("papers", [])
        lit = analysis.get("literature_review", {})
        zotero_key = f"zotero_seeded_{st.session_state.get('current_chat_id', 'default')}"
        extra_entries: List[Dict[str, Any]] = st.session_state.get(zotero_key, [])

        name = clean_paper_name(
            papers[0].get("filename", "analysis") if papers else "analysis",
            default="analysis",
        ).replace(" ", "_")
        stamp = datetime.now().strftime("%Y%m%d")

        with st.expander("📦 Export Results & Zotero Import"):
            st.markdown(
                "<div style='color:#8888aa;font-size:0.85rem;margin-bottom:10px'>"
                "Download the full ZIP bundle (JSON, CSV tables, citations, GraphML/JSON, "
                "evolution CSV, manifest) or individual bibliography/review formats.</div>",
                unsafe_allow_html=True,
            )

            cache_key = (
                st.session_state.get("current_chat_id"),
                id(analysis),
                len(papers),
                len(extra_entries),
            )
            cached = st.session_state.get("_export_zip_cache")
            if cached and cached[0] == cache_key:
                zip_bytes = cached[1]
            else:
                zip_bytes = build_export_zip(analysis, extra_bib_entries=extra_entries)
                st.session_state["_export_zip_cache"] = (cache_key, zip_bytes)

            c1, c2, c3 = st.columns(3)
            with c1:
                st.download_button(
                    "⬇ Full ZIP Bundle",
                    data=zip_bytes,
                    file_name=f"research_analysis_{name}_{stamp}.zip",
                    mime="application/zip",
                    type="primary",
                    use_container_width=True,
                )
            with c2:
                bib_data = build_bibtex(papers, extra_entries=extra_entries)
                st.download_button(
                    "⬇ BibTeX (.bib)",
                    data=bib_data,
                    file_name=f"references_{name}.bib",
                    mime="application/x-bibtex",
                    disabled=not bool(bib_data),
                    use_container_width=True,
                )
            with c3:
                ris_data = build_ris(papers, extra_entries=extra_entries)
                st.download_button(
                    "⬇ RIS (.ris)",
                    data=ris_data,
                    file_name=f"references_{name}.ris",
                    mime="application/x-research-info-systems",
                    disabled=not bool(ris_data),
                    use_container_width=True,
                )

            if lit and lit.get("review_text"):
                r1, r2, r3 = st.columns(3)
                with r1:
                    st.download_button(
                        "⬇ Review (.md)",
                        data=build_lit_review_markdown(lit),
                        file_name=f"literature_review_{name}.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )
                with r2:
                    st.download_button(
                        "⬇ Review (.docx)",
                        data=build_lit_review_docx(lit),
                        file_name=f"literature_review_{name}.docx",
                        mime=(
                            "application/vnd.openxmlformats-officedocument."
                            "wordprocessingml.document"
                        ),
                        use_container_width=True,
                    )
                with r3:
                    st.download_button(
                        "⬇ Review (.tex)",
                        data=build_lit_review_latex(lit, bib_stem="references"),
                        file_name=f"literature_review_{name}.tex",
                        mime="application/x-tex",
                        use_container_width=True,
                    )

            st.divider()
            st.caption("Optional: Import a Zotero export (.bib or .csv) to seed related papers.")
            z_file = st.file_uploader(
                "Import Zotero BibTeX or CSV",
                type=["bib", "csv"],
                key=f"zotero_up_{st.session_state.get('current_chat_id', 'default')}",
                label_visibility="collapsed",
            )
            if z_file is not None:
                raw = z_file.getvalue().decode("utf-8", errors="replace")
                imported = (
                    parse_zotero_bibtex(raw)
                    if z_file.name.lower().endswith(".bib")
                    else parse_zotero_csv(raw)
                )
                st.session_state[zotero_key] = imported
                st.success(f"Imported {len(imported)} reference(s) from {z_file.name}.")
    except Exception as e:
        st.error(f"Export failed: {e}")
