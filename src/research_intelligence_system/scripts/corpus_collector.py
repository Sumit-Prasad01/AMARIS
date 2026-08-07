"""
corpus_collector.py — KGE Corpus Collector for Contribution 2 Experiment
=========================================================================
Collects 60 knowledge graph embedding papers from arXiv (2018-2024),
downloads their PDFs, and writes a manifest CSV.

HOW TO RUN:
    pip install arxiv requests
    python corpus_collector.py

Output:
    artifacts/corpus/
        manifest.csv          <- drives chronological_ingestion.py
        pdfs/
            2018/  2019/  2020/  2021/  2022/  2023/  2024/

429 HANDLING:
    - 15s warmup before first request
    - 8s delay between queries
    - 15s delay between query batches
    - On 429: waits 90s and retries up to 3 times per query
    - Uses raw HTTP (no arxiv library dependency) for reliability
"""
import csv
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set
from urllib.parse import quote as url_quote

import requests

# ── Paths ─────────────────────────────────────────────────────────────────────
CORPUS_DIR   = Path("artifacts") / "corpus"
PDF_DIR      = CORPUS_DIR / "pdfs"
MANIFEST_CSV = CORPUS_DIR / "manifest.csv"

# ── Targets ───────────────────────────────────────────────────────────────────
YEAR_TARGETS: Dict[int, int] = {
    2018: 8,
    2019: 9,
    2020: 9,
    2021: 9,
    2022: 9,
    2023: 9,
    2024: 7,
}
TOTAL_TARGET = sum(YEAR_TARGETS.values())   # 60

# ── ArXiv queries — broad coverage across KGE sub-areas ─────────────────────
# 12 queries x 50 results = 600 candidates before filtering.
# Domain filter keeps ~10-15% → ~60-90 papers, enough to fill all year buckets.
QUERIES: List[str] = [
    # Core embedding models — highest yield
    "knowledge graph embedding TransE RotatE link prediction",
    "knowledge graph completion embedding FB15k WN18",
    # Scoring functions and geometric models
    "knowledge graph embedding DistMult ComplEx TuckER QuatE",
    "knowledge graph embedding geometric relational rotation",
    # GNN-based approaches
    "knowledge graph embedding graph neural network RGCN CompGCN",
    "knowledge graph convolutional network relation entity",
    # Temporal and multi-relational
    "temporal knowledge graph embedding time-aware relation",
    "multi-relational knowledge graph embedding representation",
    # Contrastive and recent approaches
    "knowledge graph embedding contrastive learning SimKGC",
    "knowledge graph embedding transformer pre-trained language model",
    # Entity alignment sub-area
    "entity alignment knowledge graph embedding cross-lingual",
    # Few-shot and inductive
    "inductive knowledge graph embedding few-shot link prediction",
]

# ── Timing — conservative to avoid 429 ───────────────────────────────────────
RESULTS_PER_QUERY  = 50      # 50 per query x 12 queries = 600 candidates
INITIAL_DELAY      = 15.0    # warmup before first request (seconds)
QUERY_DELAY        = 15.0    # between query batches
RETRY_WAIT         = 90.0    # wait on 429 before retry
MAX_RETRIES        = 3       # per query
PDF_DELAY          = 4.0     # between PDF downloads

# ── Manifest columns ──────────────────────────────────────────────────────────
MANIFEST_COLS = [
    "arxiv_id", "title", "year", "authors",
    "abstract", "categories", "url", "pdf_path", "pdf_downloaded",
]

# ── ArXiv XML namespace ───────────────────────────────────────────────────────
_NS = {
    "atom":   "http://www.w3.org/2005/Atom",
    "arxiv":  "http://arxiv.org/schemas/atom",
}


# ── Domain filter ─────────────────────────────────────────────────────────────
def _is_kge_paper(title: str, abstract: str) -> bool:
    """
    Return True only for genuine KGE papers.
    Excludes: surveys, biomedical-only, KG construction from text.
    """
    text = (title + " " + abstract).lower()

    # Must contain at least one KGE-specific term
    kge_terms = [
        "knowledge graph embedding", "link prediction", "entity alignment",
        "relation prediction", "graph embedding", "knowledge base completion",
        "triple classification", "fb15k", "wn18", "hits@", "mrr",
        "transe", "rotate", "distmult", "complex", "tucker", "quate",
        "conve", "compgcn", "interacte", "rgcn", "analogy", "rescal",
        "hole", "pairre", "simkgc", "nodepiece",
    ]
    if not any(t in text for t in kge_terms):
        return False

    # Exclude surveys
    if any(t in text for t in ["survey", "systematic review", "literature review"]):
        return False

    # Exclude biomedical-heavy papers (3+ bio terms = biomedical focus)
    bio_terms = ["biomedical", "clinical", "drug", "disease", "gene",
                 "protein", "medical", "patient", "phenotype"]
    if sum(1 for t in bio_terms if t in text) >= 3:
        return False

    # Exclude KG construction from text (different task)
    construction_terms = ["information extraction", "open information extraction",
                          "relation extraction from text", "open ie"]
    if sum(1 for t in construction_terms if t in text) >= 2:
        return False

    return True


# ── Raw HTTP ArXiv search (no arxiv library needed) ───────────────────────────
def _arxiv_search(query: str, max_results: int = 25) -> List[Dict]:
    """
    Query arXiv export API via raw HTTP GET.
    Raises RuntimeError("HTTP 429") on rate limit.
    Returns list of paper dicts.
    """
    url = (
        "https://export.arxiv.org/api/query"
        f"?search_query={url_quote(query)}"
        f"&start=0"
        f"&max_results={max_results}"
        f"&sortBy=relevance"
        f"&sortOrder=descending"
    )
    headers = {
        "User-Agent": "ResearchCorpusCollector/1.0 (academic research project)"
    }

    resp = requests.get(url, headers=headers, timeout=30)

    if resp.status_code == 429:
        raise RuntimeError("HTTP 429")
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code}")

    root    = ET.fromstring(resp.text)
    entries = root.findall("atom:entry", _NS)
    papers  = []

    for entry in entries:
        try:
            # arXiv ID — strip version suffix (1902.10197v2 → 1902.10197)
            raw_id   = (entry.find("atom:id", _NS).text or "").strip()
            arxiv_id = raw_id.split("/abs/")[-1]
            arxiv_id = re.sub(r"v\d+$", "", arxiv_id).strip()
            if not arxiv_id:
                continue

            # Publication year
            pub_el   = entry.find("atom:published", _NS)
            year_str = (pub_el.text or "")[:4] if pub_el is not None else ""
            year     = int(year_str) if year_str.isdigit() else 0

            title    = (entry.find("atom:title",   _NS).text or "").strip().replace("\n", " ")
            abstract = (entry.find("atom:summary", _NS).text or "").strip().replace("\n", " ")

            authors = [
                (a.find("atom:name", _NS).text or "").strip()
                for a in entry.findall("atom:author", _NS)
            ]

            categories = [
                c.get("term", "")
                for c in entry.findall("atom:category", _NS)
            ]

            # PDF URL
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}"
            for link in entry.findall("atom:link", _NS):
                if link.get("title") == "pdf":
                    pdf_url = link.get("href", pdf_url)
                    break

            papers.append({
                "arxiv_id":   arxiv_id,
                "title":      title,
                "year":       year,
                "authors":    "; ".join(authors[:6]),
                "abstract":   abstract[:800],
                "categories": ", ".join(categories[:5]),
                "url":        f"https://arxiv.org/abs/{arxiv_id}",
                "_pdf_url":   pdf_url,
            })
        except Exception:
            continue

    return papers


# ── Collection ────────────────────────────────────────────────────────────────
def _collect(seen_ids: Set[str]) -> List[Dict]:
    """
    Run all QUERIES, filter, bucket by year.
    Handles 429 with exponential backoff.
    Returns collected paper dicts.
    """
    collected_per_year: Dict[int, int] = {y: 0 for y in YEAR_TARGETS}
    papers: List[Dict] = []

    def _bucket_full(year: int) -> bool:
        return collected_per_year.get(year, 0) >= YEAR_TARGETS.get(year, 0)

    def _all_full() -> bool:
        return all(_bucket_full(y) for y in YEAR_TARGETS)

    print(f"\n{'='*62}")
    print(f"  KGE Corpus Collector  —  target: {TOTAL_TARGET} papers  (2018-2024)")
    print(f"{'='*62}")
    print(f"\n  Saving to: {CORPUS_DIR.resolve()}")
    print(f"\n⏳ Warmup delay ({INITIAL_DELAY:.0f}s) — letting ArXiv recognise connection...")
    time.sleep(INITIAL_DELAY)

    for q_idx, query in enumerate(QUERIES, 1):
        if _all_full():
            print("\n✅ All year buckets full — stopping early")
            break

        print(f"\n[Query {q_idx}/{len(QUERIES)}] '{query[:62]}'")

        # Retry loop for 429
        raw_papers: List[Dict] = []
        for attempt in range(MAX_RETRIES):
            try:
                raw_papers = _arxiv_search(query, max_results=RESULTS_PER_QUERY)
                print(f"  arXiv returned {len(raw_papers)} results")
                break
            except RuntimeError as e:
                if "429" in str(e):
                    wait = RETRY_WAIT * (attempt + 1)   # 90s, 180s, 270s
                    print(f"  ⚠  429 on attempt {attempt + 1}/{MAX_RETRIES} "
                          f"— waiting {wait:.0f}s ...")
                    time.sleep(wait)
                    if attempt == MAX_RETRIES - 1:
                        print(f"  ❌ Query {q_idx} skipped after {MAX_RETRIES} retries")
                else:
                    print(f"  ❌ Query error: {e}")
                    break
            except Exception as e:
                print(f"  ❌ Unexpected error: {e}")
                break

        # Process results
        added = 0
        for paper in raw_papers:
            if _all_full():
                break

            arxiv_id = paper["arxiv_id"]
            year     = paper["year"]

            if not arxiv_id or arxiv_id in seen_ids:
                continue
            if year not in YEAR_TARGETS or _bucket_full(year):
                continue
            if not _is_kge_paper(paper["title"], paper["abstract"]):
                continue

            # Build PDF path
            safe = re.sub(r"[^\w\s-]", "", paper["title"])[:50].strip().replace(" ", "_")
            paper["pdf_path"]       = str(PDF_DIR / str(year) / f"{arxiv_id}_{safe}.pdf")
            paper["pdf_downloaded"] = False

            papers.append(paper)
            seen_ids.add(arxiv_id)
            collected_per_year[year] = collected_per_year.get(year, 0) + 1
            added += 1

            print(f"  [{year}] {arxiv_id}  {paper['title'][:55]}")

        # Bucket status
        buckets = " | ".join(
            f"{y}:{collected_per_year.get(y, 0)}/{YEAR_TARGETS[y]}"
            for y in sorted(YEAR_TARGETS)
        )
        print(f"  Buckets: {buckets}")
        print(f"  Added {added} this query — running total: {len(papers)}")

        if q_idx < len(QUERIES) and not _all_full():
            print(f"  ⏳ Waiting {QUERY_DELAY:.0f}s before next query...")
            time.sleep(QUERY_DELAY)

    return papers


# ── PDF download ──────────────────────────────────────────────────────────────
def _download_pdf(pdf_url: str, dest: Path) -> bool:
    """Download one PDF. Returns True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)

    # Already downloaded and valid
    if dest.exists() and dest.stat().st_size > 10_000:
        return True

    try:
        headers = {"User-Agent": "ResearchCorpusCollector/1.0 (academic research project)"}
        resp    = requests.get(pdf_url, headers=headers, timeout=90, stream=True)

        if resp.status_code == 429:
            print("    ⚠  PDF 429 — will retry on next run")
            return False

        resp.raise_for_status()

        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)

        # Validate file is a real PDF (not an error page)
        if dest.stat().st_size < 10_000:
            dest.unlink(missing_ok=True)
            return False

        return True

    except Exception as e:
        print(f"    ⚠  {e}")
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


# ── Manifest I/O ──────────────────────────────────────────────────────────────
def _write_manifest(papers: List[Dict]) -> None:
    """Write manifest.csv sorted by year asc (chronological for ingestion)."""
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    sorted_papers = sorted(papers, key=lambda p: (int(p.get("year", 0)), p.get("arxiv_id", "")))

    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
        writer.writeheader()
        for p in sorted_papers:
            writer.writerow({col: p.get(col, "") for col in MANIFEST_COLS})

    print(f"\n✅ Manifest saved: {MANIFEST_CSV}  ({len(papers)} papers)")


def _load_manifest() -> List[Dict]:
    """Load existing manifest.csv if it exists (for resume support)."""
    if not MANIFEST_CSV.exists():
        return []
    rows = []
    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["year"]           = int(row.get("year", 0) or 0)
            row["pdf_downloaded"] = str(row.get("pdf_downloaded", "")).lower() == "true"
            rows.append(row)
    return rows


# ── Summary ───────────────────────────────────────────────────────────────────
def _print_summary(papers: List[Dict]) -> None:
    year_counts = Counter(int(p["year"]) for p in papers)
    downloaded  = sum(1 for p in papers if p.get("pdf_downloaded"))

    print(f"\n{'='*62}")
    print(f"  COLLECTION SUMMARY")
    print(f"{'='*62}")
    for year in sorted(YEAR_TARGETS):
        count  = year_counts.get(year, 0)
        target = YEAR_TARGETS[year]
        bar    = "█" * count + "░" * max(0, target - count)
        status = "✅" if count >= target else f"⚠  ({target - count} short)"
        print(f"  {year}: [{bar}] {count}/{target}  {status}")
    print(f"{'='*62}")
    print(f"  Total papers : {len(papers)}/{TOTAL_TARGET}")
    print(f"  PDFs on disk : {downloaded}/{len(papers)}")
    print(f"  Manifest     : {MANIFEST_CSV}")
    print(f"  PDFs root    : {PDF_DIR}")
    print(f"{'='*62}\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    # ── Step 1: Resume from existing manifest ─────────────────────────────────
    existing = _load_manifest()
    seen_ids: Set[str] = {p["arxiv_id"] for p in existing}

    if existing:
        print(f"📋 Resuming — found {len(existing)} papers in existing manifest")
    else:
        print(f"📋 Starting fresh collection")
        print(f"   Output: {CORPUS_DIR.resolve()}")

    # ── Step 2: Collect metadata ───────────────────────────────────────────────
    new_papers  = _collect(seen_ids)
    all_papers  = existing + new_papers

    if not all_papers:
        print("\n❌ No papers collected.")
        print("   Check your internet connection and try again.")
        print("   ArXiv may be temporarily unavailable.")
        return

    # Write manifest BEFORE PDF download so metadata is safe even if download fails
    _write_manifest(all_papers)

    # ── Step 3: Download PDFs ──────────────────────────────────────────────────
    to_download = [
        p for p in all_papers
        if not p.get("pdf_downloaded") and p.get("_pdf_url")
    ]

    if not to_download:
        # Check for papers with pdf_path set but no _pdf_url (loaded from manifest)
        to_download = [
            p for p in all_papers
            if not p.get("pdf_downloaded") and p.get("arxiv_id")
        ]
        for p in to_download:
            if not p.get("_pdf_url"):
                p["_pdf_url"] = f"https://arxiv.org/pdf/{p['arxiv_id']}"

    if to_download:
        est_mins = len(to_download) * PDF_DELAY / 60
        print(f"📥 Downloading {len(to_download)} PDFs  "
              f"(estimated {est_mins:.1f} minutes)\n")

        failed = []
        for i, paper in enumerate(to_download, 1):
            dest    = Path(paper["pdf_path"])
            pdf_url = paper.get("_pdf_url", f"https://arxiv.org/pdf/{paper['arxiv_id']}")

            print(f"  [{i:02d}/{len(to_download):02d}] "
                  f"[{paper['year']}] {paper['title'][:52]}...")

            ok = _download_pdf(pdf_url, dest)
            paper["pdf_downloaded"] = ok

            if ok:
                size_kb = dest.stat().st_size // 1024
                print(f"           ✅  {size_kb} KB  →  {dest.name}")
            else:
                print(f"           ❌  FAILED  ({paper['arxiv_id']})")
                failed.append(paper["arxiv_id"])

            if i < len(to_download):
                time.sleep(PDF_DELAY)

        # Save manifest with updated pdf_downloaded flags
        _write_manifest(all_papers)

        if failed:
            print(f"\n⚠  {len(failed)} PDFs failed — manual download URLs:")
            for aid in failed:
                print(f"   https://arxiv.org/pdf/{aid}")
            print("\n   Re-run this script to retry, or download manually")
            print(f"   and set pdf_downloaded=True in {MANIFEST_CSV}")
    else:
        print("✅ All PDFs already downloaded")

    # ── Step 4: Summary ────────────────────────────────────────────────────────
    _print_summary(all_papers)

    print("Next step: run  chronological_ingestion.py")


if __name__ == "__main__":
    main()
