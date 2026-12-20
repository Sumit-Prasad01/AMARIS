"""
exporters.py — BibTeX, RIS, Markdown, DOCX, LaTeX bibliography exporters and
pure-Python Zotero CSV/BibTeX import parsers.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any, Dict, List, Optional, Sequence, Set

_LATEX_SPECIAL = (
    ("\\", r"\textbackslash{}"),
    ("&", r"\&"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
)
_HASH_PREFIX_RE = re.compile(r"^[a-f0-9]{32}_")
_PDF_EXT_RE = re.compile(r"\.pdf$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_BIB_ENTRY_RE = re.compile(r"@\w+\s*\{\s*([^,]+),([\s\S]*?)\n\s*\}", re.MULTILINE)
_BIB_FIELD_RE = re.compile(r"(\w+)\s*=\s*(?:\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}|\"([^\"]*)\"|(\d+))")


def _clean_title(raw: str) -> str:
    txt = _HASH_PREFIX_RE.sub("", raw or "")
    txt = _PDF_EXT_RE.sub("", txt)
    return txt.replace("_", " ").strip() or "Untitled Paper"


def escape_latex(text: str) -> str:
    out = str(text or "")
    for ch, repl in _LATEX_SPECIAL:
        out = out.replace(ch, repl)
    return out


def _escape_bib(text: str) -> str:
    return str(text or "").replace("{", "").replace("}", "").replace("\n", " ").strip()


def _make_citekey(entry: Dict[str, Any], used: Set[str]) -> str:
    authors = entry.get("authors") or []
    first_author = str(authors[0]) if authors else "paper"
    surname = _NON_ALNUM_RE.sub("", first_author.split()[-1].lower()) or "paper"
    year = str(entry.get("year") or "nd")
    title = str(entry.get("title") or "work")
    first_word = next(
        (w for w in _NON_ALNUM_RE.sub(" ", title.lower()).split() if len(w) >= 3),
        "work",
    )
    base = f"{surname}{year}{first_word}"
    key = base
    n = 2
    while key in used:
        key = f"{base}{n}"
        n += 1
    used.add(key)
    return key


def collect_bibliographic_entries(
    papers: Sequence[Dict[str, Any]],
    include_related: bool = True,
    include_resolved_refs: bool = True,
) -> List[Dict[str, Any]]:
    """Collect deduplicated bibliographic records across uploaded, related, and resolved refs."""
    entries: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def _add(item: Dict[str, Any], default_source: str) -> None:
        title = str(item.get("title") or "").strip()
        if not title:
            return
        doi = str(item.get("doi") or "").strip().lower()
        arxiv_id = str(item.get("arxiv_id") or "").strip().lower()
        dedupe = (
            f"doi:{doi}"
            if doi
            else f"arxiv:{arxiv_id}"
            if arxiv_id
            else f"title:{_NON_ALNUM_RE.sub(' ', title.lower()).strip()}"
        )
        if dedupe in seen:
            return
        seen.add(dedupe)
        entries.append(
            {
                "title": title,
                "authors": [str(a) for a in (item.get("authors") or []) if str(a).strip()],
                "year": item.get("year") or "",
                "venue": str(item.get("venue") or "").strip(),
                "doi": doi,
                "arxiv_id": arxiv_id,
                "url": str(item.get("url") or "").strip(),
                "source": str(item.get("resolved_source") or item.get("source") or default_source),
            }
        )

    for p in papers or []:
        ents = p.get("entities") or {}
        _add(
            {
                "title": ents.get("title") or _clean_title(p.get("filename", "")),
                "authors": ents.get("authors") or [],
                "year": ents.get("year") or "",
                "doi": ents.get("doi") or "",
                "arxiv_id": ents.get("arxiv_id") or "",
                "source": "uploaded",
            },
            default_source="uploaded",
        )
        if include_related:
            for rel in p.get("similar_papers") or []:
                _add(rel, default_source="related")
        if include_resolved_refs:
            for ref in p.get("references") or []:
                if ref.get("resolved"):
                    _add(ref, default_source="reference")

    return entries


def build_bibtex(
    papers: Sequence[Dict[str, Any]],
    include_related: bool = True,
    include_resolved_refs: bool = True,
    extra_entries: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Render BibTeX (.bib) string for uploaded, related, and resolved reference papers."""
    entries = collect_bibliographic_entries(
        papers,
        include_related=include_related,
        include_resolved_refs=include_resolved_refs,
    )
    for ex in extra_entries or []:
        if ex.get("title"):
            entries.append(ex)

    used_keys: Set[str] = set()
    blocks: List[str] = []
    for entry in entries:
        key = _make_citekey(entry, used_keys)
        entry_type = "article" if entry.get("venue") else "misc"
        fields = [f"  title = {{{_escape_bib(entry['title'])}}}"]
        if entry.get("authors"):
            auth_str = " and ".join(_escape_bib(a) for a in entry["authors"])
            fields.append(f"  author = {{{auth_str}}}")
        if entry.get("year"):
            fields.append(f"  year = {{{_escape_bib(str(entry['year']))}}}")
        if entry.get("venue"):
            fields.append(f"  journal = {{{_escape_bib(entry['venue'])}}}")
        if entry.get("doi"):
            fields.append(f"  doi = {{{_escape_bib(entry['doi'])}}}")
        if entry.get("arxiv_id"):
            fields.append(f"  eprint = {{{_escape_bib(entry['arxiv_id'])}}}")
            fields.append("  archivePrefix = {arXiv}")
        if entry.get("url"):
            fields.append(f"  url = {{{_escape_bib(entry['url'])}}}")
        blocks.append(f"@{entry_type}{{{key},\n" + ",\n".join(fields) + "\n}")

    return "\n\n".join(blocks) + ("\n" if blocks else "")


def build_ris(
    papers: Sequence[Dict[str, Any]],
    include_related: bool = True,
    include_resolved_refs: bool = True,
    extra_entries: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Render RIS format string for Zotero/Mendeley/EndNote import."""
    entries = collect_bibliographic_entries(
        papers,
        include_related=include_related,
        include_resolved_refs=include_resolved_refs,
    )
    for ex in extra_entries or []:
        if ex.get("title"):
            entries.append(ex)

    blocks: List[str] = []
    for entry in entries:
        lines = ["TY  - JOUR", f"TI  - {entry['title']}"]
        for author in entry.get("authors") or []:
            lines.append(f"AU  - {author}")
        if entry.get("year"):
            lines.append(f"PY  - {entry['year']}")
        if entry.get("venue"):
            lines.append(f"JO  - {entry['venue']}")
        if entry.get("doi"):
            lines.append(f"DO  - {entry['doi']}")
        if entry.get("url"):
            lines.append(f"UR  - {entry['url']}")
        elif entry.get("arxiv_id"):
            lines.append(f"UR  - https://arxiv.org/abs/{entry['arxiv_id']}")
        lines.append("ER  - ")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks) + ("\n" if blocks else "")


def build_lit_review_markdown(lit: Dict[str, Any]) -> str:
    """Render literature review + bibliography as clean Markdown."""
    themes = [t if isinstance(t, str) else t.get("gap", str(t)) for t in (lit.get("themes") or [])]
    lines = [
        "# Literature Review",
        "",
        f"**Overall Quality:** {float(lit.get('overall_quality') or 0.0):.1f}/10",
        "",
    ]
    if themes:
        lines.append("## Themes")
        for t in themes:
            lines.append(f"- {t}")
        lines.append("")
    if lit.get("review_text"):
        lines.extend(["## Synthesis", "", str(lit["review_text"]).strip(), ""])
    if lit.get("research_gaps_summary"):
        lines.extend(["## Research Gaps Summary", "", str(lit["research_gaps_summary"]).strip(), ""])
    if lit.get("future_directions"):
        lines.extend(["## Future Directions", "", str(lit["future_directions"]).strip(), ""])
    bib = lit.get("bibliography") or []
    if bib:
        lines.extend(["## Bibliography", ""])
        for b in bib:
            lines.append(f"- {b.get('formatted') or b.get('title', '')}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def build_lit_review_docx(lit: Dict[str, Any]) -> bytes:
    """Render literature review + bibliography as a DOCX binary using python-docx."""
    from docx import Document

    doc = Document()
    doc.add_heading("Literature Review", level=0)
    doc.add_paragraph(f"Overall Quality: {float(lit.get('overall_quality') or 0.0):.1f}/10")

    themes = [t if isinstance(t, str) else t.get("gap", str(t)) for t in (lit.get("themes") or [])]
    if themes:
        doc.add_heading("Themes", level=1)
        for t in themes:
            doc.add_paragraph(str(t), style="List Bullet")

    if lit.get("review_text"):
        doc.add_heading("Synthesis", level=1)
        for para in str(lit["review_text"]).split("\n\n"):
            cleaned = para.strip()
            if cleaned:
                doc.add_paragraph(cleaned)

    if lit.get("research_gaps_summary"):
        doc.add_heading("Research Gaps Summary", level=1)
        doc.add_paragraph(str(lit["research_gaps_summary"]).strip())

    if lit.get("future_directions"):
        doc.add_heading("Future Directions", level=1)
        doc.add_paragraph(str(lit["future_directions"]).strip())

    bib = lit.get("bibliography") or []
    if bib:
        doc.add_heading("Bibliography", level=1)
        for b in bib:
            doc.add_paragraph(str(b.get("formatted") or b.get("title", "")))

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()


def build_lit_review_latex(lit: Dict[str, Any], bib_stem: str = "references") -> str:
    """Render literature review as a self-contained LaTeX document paired with a .bib file."""
    themes = [t if isinstance(t, str) else t.get("gap", str(t)) for t in (lit.get("themes") or [])]
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\title{AMARIS Literature Review}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        "",
        f"\\noindent\\textbf{{Overall Quality:}} {float(lit.get('overall_quality') or 0.0):.1f}/10",
        "",
    ]
    if themes:
        lines.extend([r"\section{Themes}", r"\begin{itemize}"])
        for t in themes:
            lines.append(rf"  \item {escape_latex(str(t))}")
        lines.extend([r"\end{itemize}", ""])

    if lit.get("review_text"):
        lines.append(r"\section{Synthesis}")
        for para in str(lit["review_text"]).split("\n\n"):
            cleaned = para.strip()
            if cleaned:
                lines.append(escape_latex(cleaned))
                lines.append("")

    if lit.get("research_gaps_summary"):
        lines.extend(
            [
                r"\section{Research Gaps Summary}",
                escape_latex(str(lit["research_gaps_summary"]).strip()),
                "",
            ]
        )

    if lit.get("future_directions"):
        lines.extend(
            [
                r"\section{Future Directions}",
                escape_latex(str(lit["future_directions"]).strip()),
                "",
            ]
        )

    bib = lit.get("bibliography") or []
    if bib:
        lines.extend([r"\section*{References}", r"\begin{enumerate}"])
        for b in bib:
            lines.append(rf"  \item {escape_latex(str(b.get('formatted') or b.get('title', '')))}")
        lines.extend([r"\end{enumerate}", ""])
    else:
        lines.extend(
            [
                r"\nocite{*}",
                r"\bibliographystyle{plain}",
                rf"\bibliography{{{escape_latex(bib_stem)}}}",
                "",
            ]
        )

    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"


# ── Zotero import parsers (CSV & BibTeX) ──────────────────────────────────────
def parse_zotero_bibtex(text: str) -> List[Dict[str, Any]]:
    """Parse Zotero-exported BibTeX entries into AMARIS related-paper dicts."""
    items: List[Dict[str, Any]] = []
    for _key, body in _BIB_ENTRY_RE.findall(text or ""):
        fields: Dict[str, str] = {}
        for m in _BIB_FIELD_RE.finditer(body):
            name = m.group(1).lower()
            val = m.group(2) or m.group(3) or m.group(4) or ""
            fields[name] = re.sub(r"\s+", " ", val).strip(" {}")
        title = fields.get("title", "").strip()
        if not title:
            continue
        authors = [a.strip() for a in fields.get("author", "").split(" and ") if a.strip()]
        year_raw = fields.get("year", "")
        year = int(year_raw) if year_raw.isdigit() else ""
        items.append(
            {
                "title": title,
                "authors": authors[:8],
                "year": year,
                "doi": fields.get("doi", "").lower(),
                "arxiv_id": fields.get("eprint", ""),
                "venue": fields.get("journal") or fields.get("booktitle") or "",
                "url": fields.get("url", ""),
                "abstract": fields.get("abstract", "")[:600],
                "source": "zotero",
                "sources": ["zotero"],
                "why_suggested": "imported from Zotero BibTeX",
            }
        )
    return items


def parse_zotero_csv(text: str) -> List[Dict[str, Any]]:
    """Parse Zotero-exported CSV rows into AMARIS related-paper dicts."""
    items: List[Dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text or ""))
    for row in reader:
        norm = {str(k).strip().lower(): str(v or "").strip() for k, v in row.items() if k}
        title = norm.get("title", "")
        if not title:
            continue
        raw_auth = norm.get("author") or norm.get("authors") or ""
        authors = [a.strip() for a in re.split(r";|\band\b", raw_auth) if a.strip()]
        year_raw = norm.get("publication year") or norm.get("year") or ""
        year = int(year_raw[:4]) if year_raw[:4].isdigit() else ""
        items.append(
            {
                "title": title,
                "authors": authors[:8],
                "year": year,
                "doi": norm.get("doi", "").lower(),
                "arxiv_id": "",
                "venue": norm.get("publication title") or norm.get("venue") or "",
                "url": norm.get("url", ""),
                "abstract": norm.get("abstract note", norm.get("abstract", ""))[:600],
                "source": "zotero",
                "sources": ["zotero"],
                "why_suggested": "imported from Zotero CSV",
            }
        )
    return items
