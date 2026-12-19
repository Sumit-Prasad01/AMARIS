"""Structured PDF parser protocol and backends (Legacy PyPDFLoader and PyMuPDF).

Design choice: PyMuPDF (`fitz`) is selected as the default enhanced backend over
Docling/GROBID/Marker because it is already installed, runs purely on CPU (0 MB
VRAM on the RTX 3050 4 GB target), requires no extra Docker container, supports
two-column reading-order sorting, font-size heading detection, and native table
extraction via `page.find_tables()`.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol, Tuple

from langchain_community.document_loaders import PyPDFLoader

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_REF_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s+)?(references|bibliography|works\s+cited)\s*$",
    re.IGNORECASE,
)
_REF_INLINE_SPLIT_RE = re.compile(
    r"\n?\s*(?:\d+\.?\s+)?(References|Bibliography|Works Cited)\s*\n(.*)",
    re.IGNORECASE | re.DOTALL,
)
_CAPTION_RE = re.compile(r"^\s*(fig(?:ure)?\.?|table)\s+\d+[:.\-]?\s*", re.IGNORECASE)
_TABLE_CAPTION_RE = re.compile(r"^\s*table\s+\d+[:.\-]?\s*", re.IGNORECASE)
_MATH_SYMBOL_RE = re.compile(r"[=∑∫∏√±×÷≤≥≠≈∈∉∀∃λμσθαβγδ∇∂]|\\[a-zA-Z]+")
_MULTI_WS_RE = re.compile(r"[ \t]+")

_SECTION_PATTERNS: Dict[str, re.Pattern] = {
    "abstract": re.compile(r"\babstract\b", re.I),
    "introduction": re.compile(r"\bintroduction\b", re.I),
    "methodology": re.compile(r"\b(method(ology)?|approach|framework)\b", re.I),
    "results": re.compile(r"\b(results?|experiments?|evaluation|findings?)\b", re.I),
    "discussion": re.compile(r"\bdiscussion\b", re.I),
    "conclusion": re.compile(r"\b(conclusion|future\s+work|limitations?)\b", re.I),
    "references": re.compile(r"\b(references|bibliography|works\s+cited)\b", re.I),
}


@dataclass
class ParsedBlock:
    block_type: str  # heading | paragraph | table | figure_caption | equation | reference
    text: str
    page: int  # 0-based page index
    section: str = "body"
    caption: str = ""
    rows: Optional[List[List[str]]] = None
    raw_text: str = ""


@dataclass
class ParsedTable:
    page: int  # 0-based page index
    caption: str
    rows: List[List[str]]
    markdown: str


@dataclass
class ParsedPage:
    page: int  # 0-based page index
    blocks: List[ParsedBlock] = field(default_factory=list)
    raw_text: str = ""


@dataclass
class ParsedDocument:
    pages: List[ParsedPage] = field(default_factory=list)
    tables: List[ParsedTable] = field(default_factory=list)
    references_raw: str = ""
    parser_name: str = "pymupdf"


class PdfParser(Protocol):
    """Protocol implemented by pluggable PDF parsing backends."""

    name: str

    def parse(self, pdf_path: str) -> ParsedDocument: ...


def table_to_markdown(rows: List[List[str]]) -> str:
    """Convert structured table rows into clean Markdown table text."""
    cleaned_rows = [
        [_MULTI_WS_RE.sub(" ", str(c or "").replace("\n", " ")).strip() for c in r] for r in rows
    ]
    cleaned_rows = [r for r in cleaned_rows if any(cell for cell in r)]
    if not cleaned_rows:
        return ""
    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(width)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def _detect_section_label(text: str, current: str) -> str:
    head = text[:200].lower()
    for label, pat in _SECTION_PATTERNS.items():
        if pat.search(head):
            return label
    return current


def _is_equation_text(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 4:
        return False
    hits = len(_MATH_SYMBOL_RE.findall(stripped))
    alpha = sum(1 for c in stripped if c.isalpha())
    return hits >= 2 and (alpha == 0 or hits / max(len(stripped.split()), 1) >= 0.35)


def _rect_overlaps(
    a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((ax1 - ax0) * (ay1 - ay0), 1.0)
    return inter / area_a >= 0.5


def _order_two_column_blocks(
    items: List[Dict],
    page_width: float,
) -> List[Dict]:
    """Order blocks top-to-bottom within detected left/right columns, keeping wide banners and trailing references in flow."""
    if len(items) < 2 or page_width <= 0:
        return sorted(items, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    # Keep a trailing References/Bibliography heading (and everything below it) after both columns
    ref_blocks = [
        b
        for b in items
        if b.get("kind") == "text"
        and _REF_HEADING_RE.match((b.get("text") or "").splitlines()[0].strip())
    ]
    trailing: List[Dict] = []
    main_items = items
    if ref_blocks:
        ref_y = min(b["bbox"][1] for b in ref_blocks)
        mid = page_width / 2.0
        # Only treat as full-width bottom section when blocks above span both columns
        has_above_right = any(
            b["bbox"][1] < ref_y and b["bbox"][0] >= mid - page_width * 0.06 for b in items
        )
        if has_above_right:
            trailing = sorted(
                [b for b in items if b["bbox"][1] >= ref_y - 2.0],
                key=lambda b: (b["bbox"][1], b["bbox"][0]),
            )
            main_items = [b for b in items if b["bbox"][1] < ref_y - 2.0]

    if len(main_items) < 2:
        return sorted(main_items, key=lambda b: (b["bbox"][1], b["bbox"][0])) + trailing

    mid = page_width / 2.0
    left = [b for b in main_items if b["bbox"][2] <= mid + page_width * 0.06]
    right = [b for b in main_items if b["bbox"][0] >= mid - page_width * 0.06]
    wide = [b for b in main_items if b not in left and b not in right]

    # Treat as two-column only when both sides carry meaningful content
    if len(left) >= 2 and len(right) >= 2:
        min_col_y = min(x["bbox"][1] for x in left + right)
        top_wide = sorted(
            [b for b in wide if b["bbox"][1] < min_col_y],
            key=lambda b: b["bbox"][1],
        )
        other_wide = sorted(
            [b for b in wide if b not in top_wide],
            key=lambda b: b["bbox"][1],
        )
        left_sorted = sorted(left, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        right_sorted = sorted(right, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        return top_wide + left_sorted + right_sorted + other_wide + trailing

    return sorted(main_items, key=lambda b: (b["bbox"][1], b["bbox"][0])) + trailing


class LegacyParser:
    """Backward-compatible wrapper around PyPDFLoader that preserves references_raw."""

    name = "legacy"

    def parse(self, pdf_path: str) -> ParsedDocument:
        raw_docs = PyPDFLoader(pdf_path).load()
        pages: List[ParsedPage] = []
        ref_parts: List[str] = []
        current_section = "body"
        in_refs = False

        for doc in raw_docs:
            page_idx = int((doc.metadata or {}).get("page", len(pages)))
            raw_text = doc.page_content or ""
            blocks: List[ParsedBlock] = []

            if in_refs:
                ref_parts.append(raw_text.strip())
                blocks.append(
                    ParsedBlock(
                        block_type="reference",
                        text=raw_text.strip(),
                        page=page_idx,
                        section="references",
                        raw_text=raw_text,
                    )
                )
            else:
                match = _REF_INLINE_SPLIT_RE.search(raw_text)
                if match:
                    body = raw_text[: match.start()].strip()
                    tail = match.group(2).strip()
                    if body:
                        current_section = _detect_section_label(body, current_section)
                        blocks.append(
                            ParsedBlock(
                                block_type="paragraph",
                                text=body,
                                page=page_idx,
                                section=current_section,
                                raw_text=body,
                            )
                        )
                    if tail:
                        ref_parts.append(tail)
                        blocks.append(
                            ParsedBlock(
                                block_type="reference",
                                text=tail,
                                page=page_idx,
                                section="references",
                                raw_text=tail,
                            )
                        )
                    in_refs = True
                elif raw_text.strip():
                    current_section = _detect_section_label(raw_text, current_section)
                    blocks.append(
                        ParsedBlock(
                            block_type="paragraph",
                            text=raw_text.strip(),
                            page=page_idx,
                            section=current_section,
                            raw_text=raw_text,
                        )
                    )

            pages.append(ParsedPage(page=page_idx, blocks=blocks, raw_text=raw_text))

        return ParsedDocument(
            pages=pages,
            tables=[],
            references_raw="\n\n".join(p for p in ref_parts if p),
            parser_name=self.name,
        )


class PyMuPDFParser:
    """CPU-only structured parser using PyMuPDF layout blocks and native table detection."""

    name = "pymupdf"

    def parse(self, pdf_path: str) -> ParsedDocument:
        import pymupdf

        pages: List[ParsedPage] = []
        tables: List[ParsedTable] = []
        ref_parts: List[str] = []
        current_section = "body"
        in_refs = False

        with pymupdf.open(pdf_path) as doc:
            for page_idx, page in enumerate(doc):
                page_width = float(page.rect.width or 612.0)
                page_raw = page.get_text("text") or ""

                # 1. Extract tables first so we can avoid double-indexing their cell text
                table_items: List[Dict] = []
                table_bboxes: List[Tuple[float, float, float, float]] = []
                try:
                    found = page.find_tables()
                    for tbl in getattr(found, "tables", []):
                        rows = tbl.extract() or []
                        md = table_to_markdown(rows)
                        if not md:
                            continue
                        bbox = tuple(float(v) for v in tbl.bbox)
                        table_bboxes.append(bbox)
                        table_items.append({"kind": "table", "bbox": bbox, "rows": rows, "md": md})
                except Exception as exc:
                    logger.debug(f"[PYMUPDF] table detection skipped p={page_idx}: {exc}")

                # 2. Extract text blocks with font sizes for heading detection
                text_dict = page.get_text("dict")
                raw_text_blocks: List[Dict] = []
                font_sizes: List[float] = []

                for blk in text_dict.get("blocks", []):
                    if blk.get("type") != 0:  # text blocks only
                        continue
                    bbox = tuple(float(v) for v in blk.get("bbox", (0, 0, 0, 0)))
                    if any(_rect_overlaps(bbox, tb) for tb in table_bboxes):
                        continue
                    lines_text: List[str] = []
                    blk_sizes: List[float] = []
                    is_bold = False
                    for line in blk.get("lines", []):
                        spans_text: List[str] = []
                        for span in line.get("spans", []):
                            stxt = str(span.get("text") or "")
                            if stxt.strip():
                                spans_text.append(stxt)
                                sz = float(span.get("size") or 0.0)
                                if sz > 0:
                                    blk_sizes.append(sz)
                                    font_sizes.append(sz)
                                if int(span.get("flags") or 0) & 16:
                                    is_bold = True
                        if spans_text:
                            lines_text.append("".join(spans_text).strip())
                    txt = "\n".join(lines_text).strip()
                    if not txt:
                        continue
                    raw_text_blocks.append(
                        {
                            "kind": "text",
                            "bbox": bbox,
                            "text": txt,
                            "max_size": max(blk_sizes) if blk_sizes else 0.0,
                            "is_bold": is_bold,
                        }
                    )

                body_font = statistics.median(font_sizes) if font_sizes else 10.0
                ordered = _order_two_column_blocks(raw_text_blocks + table_items, page_width)

                page_blocks: List[ParsedBlock] = []
                pending_table_caption = ""

                for item in ordered:
                    if item["kind"] == "table":
                        caption = pending_table_caption or f"Table on page {page_idx + 1}"
                        pending_table_caption = ""
                        tbl_obj = ParsedTable(
                            page=page_idx,
                            caption=caption,
                            rows=item["rows"],
                            markdown=item["md"],
                        )
                        tables.append(tbl_obj)
                        if not in_refs:
                            page_blocks.append(
                                ParsedBlock(
                                    block_type="table",
                                    text=f"{caption}\n{item['md']}",
                                    page=page_idx,
                                    section=current_section
                                    if current_section != "body"
                                    else "results",
                                    caption=caption,
                                    rows=item["rows"],
                                    raw_text=item["md"],
                                )
                            )
                        continue

                    txt = item["text"]
                    first_line = txt.splitlines()[0].strip()

                    if _REF_HEADING_RE.match(first_line):
                        in_refs = True
                        current_section = "references"
                        rest = "\n".join(txt.splitlines()[1:]).strip()
                        if rest:
                            ref_parts.append(rest)
                        continue

                    if in_refs:
                        ref_parts.append(txt)
                        page_blocks.append(
                            ParsedBlock(
                                block_type="reference",
                                text=txt,
                                page=page_idx,
                                section="references",
                                raw_text=txt,
                            )
                        )
                        continue

                    # Inline reference split inside a single block
                    ref_match = _REF_INLINE_SPLIT_RE.search(txt)
                    if ref_match:
                        body = txt[: ref_match.start()].strip()
                        tail = ref_match.group(2).strip()
                        if body:
                            page_blocks.append(
                                ParsedBlock(
                                    block_type="paragraph",
                                    text=body,
                                    page=page_idx,
                                    section=current_section,
                                    raw_text=body,
                                )
                            )
                        if tail:
                            ref_parts.append(tail)
                            page_blocks.append(
                                ParsedBlock(
                                    block_type="reference",
                                    text=tail,
                                    page=page_idx,
                                    section="references",
                                    raw_text=tail,
                                )
                            )
                        in_refs = True
                        current_section = "references"
                        continue

                    # Caption classification
                    if _CAPTION_RE.match(first_line):
                        if _TABLE_CAPTION_RE.match(first_line):
                            pending_table_caption = first_line
                        page_blocks.append(
                            ParsedBlock(
                                block_type="figure_caption",
                                text=txt,
                                page=page_idx,
                                section=current_section,
                                caption=first_line,
                                raw_text=txt,
                            )
                        )
                        continue

                    # Heading classification (larger font or short bold heading)
                    is_heading = len(txt) <= 120 and (
                        item["max_size"] >= body_font * 1.15
                        or (
                            item["is_bold"] and len(txt.splitlines()) <= 2 and not txt.endswith(".")
                        )
                    )
                    if is_heading:
                        current_section = _detect_section_label(txt, current_section)
                        page_blocks.append(
                            ParsedBlock(
                                block_type="heading",
                                text=txt,
                                page=page_idx,
                                section=current_section,
                                raw_text=txt,
                            )
                        )
                        continue

                    # Equation classification
                    if _is_equation_text(txt):
                        page_blocks.append(
                            ParsedBlock(
                                block_type="equation",
                                text=txt,
                                page=page_idx,
                                section=current_section,
                                raw_text=txt,
                            )
                        )
                        continue

                    # Regular paragraph
                    page_blocks.append(
                        ParsedBlock(
                            block_type="paragraph",
                            text=txt,
                            page=page_idx,
                            section=current_section,
                            raw_text=txt,
                        )
                    )

                pages.append(ParsedPage(page=page_idx, blocks=page_blocks, raw_text=page_raw))

        return ParsedDocument(
            pages=pages,
            tables=tables,
            references_raw="\n\n".join(p for p in ref_parts if p),
            parser_name=self.name,
        )


def get_pdf_parser(backend: Optional[str] = None) -> PdfParser:
    """Instantiate configured PDF parser backend (`legacy` or `pymupdf`)."""
    choice = (backend or getattr(settings, "PDF_PARSER", "pymupdf") or "pymupdf").strip().lower()
    if choice == "legacy":
        return LegacyParser()
    if choice == "pymupdf":
        return PyMuPDFParser()
    logger.warning(f"[PDF PARSER] Unknown backend {choice!r}; falling back to 'pymupdf'.")
    return PyMuPDFParser()
