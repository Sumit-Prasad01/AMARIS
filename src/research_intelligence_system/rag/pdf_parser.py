from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.research_intelligence_system.agents.parsing_agent import ParsingAgent
from src.research_intelligence_system.constants import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_PDF_PAGES,
    MIN_CHUNK_CHARS,
    MIN_PAGE_CHARS,
)
from src.research_intelligence_system.utils.custom_exception import CustomException
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.prompt_guard import sanitize_untrusted_text

logger = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="pdf")
_CACHE_TTL = 3600  # 1 hour
_MAX_PARSE_CACHE = 4

_SEPARATORS = ["\n\n\n", "\n\n", "\n", ". ", "! ", "? "]
_NON_ASCII_RE = re.compile(r"[^\x00-\x7F]+")
_MULTI_WS_RE = re.compile(r"\s+")

_SECTION_PATTERNS: Dict[str, re.Pattern] = {
    "abstract": re.compile(r"\babstract\b", re.I),
    "introduction": re.compile(r"\bintroduction\b", re.I),
    "methodology": re.compile(r"\b(method(ology)?|approach)\b", re.I),
    "results": re.compile(r"\b(results?|findings?)\b", re.I),
    "discussion": re.compile(r"\bdiscussion\b", re.I),
    "conclusion": re.compile(r"\bconclusion\b", re.I),
    "references": re.compile(r"\breferences\b", re.I),
}

_REF_STRIP = re.compile(r"\n?\s*(References|Bibliography|Works Cited)\s*\n.*", re.I | re.S)

# cache: hash → (docs, timestamp)
_parse_cache: Dict[str, Tuple[List[Document], float]] = {}


def _file_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(text: str) -> str:
    if not text:
        return ""
    text = _REF_STRIP.sub("", text)
    text = _NON_ASCII_RE.sub(" ", text)
    text = sanitize_untrusted_text(text, source="pdf_chunk")
    text = _MULTI_WS_RE.sub(" ", text)
    return text.strip()


def _tag_section(text: str) -> str:
    lower = text[:300].lower()
    for label, pat in _SECTION_PATTERNS.items():
        if pat.search(lower):
            return label
    return "body"


async def _load_pages(pdf_path: str) -> List[Document]:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_POOL, lambda: PyPDFLoader(pdf_path).load())


def _clean_page_sync(doc: Document) -> Optional[Document]:
    text = _clean(doc.page_content)
    if len(text) < MIN_PAGE_CHARS:
        return None
    return Document(
        page_content=text,
        metadata={**doc.metadata, "section": _tag_section(text)},
    )


def _clean_pages_batch(raw_pages: List[Document]) -> List[Document]:
    cleaned: List[Document] = []
    for doc in raw_pages:
        item = _clean_page_sync(doc)
        if item is not None:
            cleaned.append(item)
    return cleaned


async def _clean_page(doc: Document) -> Optional[Document]:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_POOL, _clean_page_sync, doc)


async def load_pdf_file(pdf_path: str) -> List[Document]:
    if not os.path.exists(pdf_path):
        raise CustomException(f"File not found: {pdf_path}")

    loop = asyncio.get_running_loop()
    f_hash = await loop.run_in_executor(_POOL, _file_hash, pdf_path)

    # TTL-based cache check
    now = time.time()
    entry = _parse_cache.get(f_hash)
    if entry and now - entry[1] < _CACHE_TTL:
        logger.info(f"[PDF CACHE HIT] {os.path.basename(pdf_path)}")
        return entry[0]

    logger.info(f"[PDF LOAD] {pdf_path}")
    raw_pages = await _load_pages(pdf_path)
    if not raw_pages:
        raise CustomException("No content extracted from PDF.")
    if len(raw_pages) > MAX_PDF_PAGES:
        raise CustomException(
            f"PDF has {len(raw_pages)} pages, exceeding limit of {MAX_PDF_PAGES}."
        )

    cleaned = await loop.run_in_executor(_POOL, _clean_pages_batch, raw_pages)

    if not cleaned:
        raise CustomException("All pages empty after cleaning.")

    logger.info(f"[PDF LOAD] {len(cleaned)}/{len(raw_pages)} pages kept")
    if len(_parse_cache) >= _MAX_PARSE_CACHE:
        expired = [k for k, (_, ts) in _parse_cache.items() if now - ts >= _CACHE_TTL]
        for k in expired:
            del _parse_cache[k]
        if len(_parse_cache) >= _MAX_PARSE_CACHE:
            oldest = min(_parse_cache, key=lambda k: _parse_cache[k][1])
            del _parse_cache[oldest]
    _parse_cache[f_hash] = (cleaned, now)
    return cleaned


async def create_text_chunks(
    documents: List[Document],
    chat_id: Optional[str] = None,
    paper_id: Optional[str] = None,
    source_filename: Optional[str] = None,
) -> List[Document]:
    if not documents:
        raise CustomException("No documents provided for chunking.")

    loop = asyncio.get_running_loop()
    parser = ParsingAgent()
    parsed = await loop.run_in_executor(_POOL, parser.parse_documents, documents)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=_SEPARATORS,
        add_start_index=True,
    )
    raw_chunks = await loop.run_in_executor(_POOL, splitter.split_documents, parsed)

    chunks = []
    page_counts: Dict[int, int] = {}
    pid_prefix = str(paper_id) if paper_id else "paper"
    for c in raw_chunks:
        text = c.page_content.strip()
        if len(text) < MIN_CHUNK_CHARS:
            continue
        meta = {
            **c.metadata,
            "section": c.metadata.get("section") or _tag_section(text),
            "char_count": len(text),
        }
        start_idx = c.metadata.get("start_index")
        if isinstance(start_idx, int) and start_idx >= 0:
            meta["start_char"] = start_idx
            meta["end_char"] = start_idx + len(text)
        if "page" in c.metadata and c.metadata["page"] is not None:
            page_idx = int(c.metadata["page"])
            page_num = page_idx + 1
            meta["page"] = page_idx
            meta["page_number"] = page_num
        else:
            page_num = 1
        seq = page_counts.get(page_num, 0)
        page_counts[page_num] = seq + 1
        meta["chunk_id"] = f"{pid_prefix}:p{page_num}:c{seq}"
        if chat_id:
            meta["chat_id"] = chat_id
        if paper_id:
            meta["paper_id"] = str(paper_id)
        if source_filename:
            meta["source_filename"] = source_filename
        chunks.append(Document(page_content=text, metadata=meta))

    logger.info(f"[CHUNKING] {len(chunks)} chunks generated")
    return chunks


async def parse_pdf(
    pdf_path: str,
    chat_id: Optional[str] = None,
    paper_id: Optional[str] = None,
    source_filename: Optional[str] = None,
) -> List[Document]:
    pages = await load_pdf_file(pdf_path)
    chunks = await create_text_chunks(
        pages,
        chat_id=chat_id,
        paper_id=paper_id,
        source_filename=source_filename,
    )
    return chunks
