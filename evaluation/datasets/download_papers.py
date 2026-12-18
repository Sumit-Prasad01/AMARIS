"""Download open-access arXiv PDFs listed in evaluation/datasets/papers.jsonl."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List

import requests

DATASET_DIR = Path(__file__).resolve().parent
PAPERS_FILE = DATASET_DIR / "papers.jsonl"
PDF_DIR = DATASET_DIR / "pdfs"


def load_paper_records(path: Path = PAPERS_FILE) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def download_all(
    limit: int | None = None, delay_s: float = 3.0, out_dir: Path = PDF_DIR
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_paper_records()
    if limit is not None:
        records = records[:limit]

    saved: List[Path] = []
    for idx, rec in enumerate(records):
        arxiv_id = rec["arxiv_id"]
        dest = out_dir / f"{arxiv_id}.pdf"
        if dest.exists() and dest.stat().st_size > 1024:
            saved.append(dest)
            continue

        url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        resp = requests.get(url, timeout=30, headers={"User-Agent": "AMARIS-Eval/1.0"})
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF-"):
            raise ValueError(f"Unexpected non-PDF payload from {url}")
        dest.write_bytes(resp.content)
        saved.append(dest)
        if idx < len(records) - 1 and delay_s > 0:
            time.sleep(delay_s)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch benchmark arXiv PDFs locally.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on paper count.")
    parser.add_argument("--delay", type=float, default=3.0, help="Polite delay between requests.")
    args = parser.parse_args()
    files = download_all(limit=args.limit, delay_s=args.delay)
    print(f"Downloaded/verified {len(files)} PDF(s) in {PDF_DIR}")


if __name__ == "__main__":
    main()
