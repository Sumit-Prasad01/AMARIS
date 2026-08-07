"""
chronological_ingestion.py — KG Evolution Experiment for Contribution 2
========================================================================

Ingests the KGE corpus chronologically (2018→2024) through the research
intelligence system pipeline, collecting graph evolution snapshots after
each paper. Produces the data for Figure 7 and Table 5 in the paper.

HOW TO RUN (5 papers per run — run 11 times for all 54 papers):
    1. Start your FastAPI backend:  uvicorn main:app --port 8000
    2. Set credentials below (BASE_URL, EMAIL, PASSWORD)
    3. Run:  python chronological_ingestion.py
    4. Wait ~12 minutes. Script processes the next 5 uningested papers.
    5. Wait 2 minutes for Groq rate limit window to reset.
    6. Run again — it auto-picks the next 5 papers. Never repeats.
    7. Repeat until all 54 papers done (~11 runs total).

Output:
    artifacts/corpus/evolution_results.json    <- Figure 7 + Table 5 data
    artifacts/corpus/ingestion_log.csv         <- per-paper timing log
    artifacts/corpus/persistent_gaps.json      <- Definition 6 output

DESIGN:
    All 54 papers are ingested into a SINGLE chat session so that the
    knowledge graph accumulates across papers. This is what makes gap
    closure measurable — gaps identified in paper N can be closed by
    paper N+1 if it adds the missing edge.

    Each paper goes through the full pipeline:
    ExtractionAgent → SummarizerAgent → CriticAgent → TripleExtractor
    → GraphBuilder → GapDetectionAgent → GraphEvolutionTracker.snapshot()

    The script polls /analysis-status until each paper completes,
    then reads the evolution snapshot before moving to the next paper.
"""
import csv
import json
import time
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import requests

# ── Configuration — EDIT THESE ────────────────────────────────────────────────
BASE_URL  = "http://localhost:8000"   # your FastAPI backend URL
EMAIL     = "testuser@gmail.com"          # your login email
PASSWORD  = "testuser123"            # your login password

# Paths
CORPUS_DIR     = Path("artifacts") / "corpus"
MANIFEST_CSV   = CORPUS_DIR / "manifest.csv"
RESULTS_JSON   = CORPUS_DIR / "evolution_results.json"
PERS_GAPS_JSON = CORPUS_DIR / "persistent_gaps.json"
INGESTION_LOG  = CORPUS_DIR / "ingestion_log.csv"

# Timing
ANALYSIS_POLL_INTERVAL = 5     # seconds between status polls
ANALYSIS_TIMEOUT       = 240   # max seconds per paper (4 min)
INTER_PAPER_DELAY      = 30    # seconds between papers (lets Groq 60s window clear)
BATCH_SIZE             = 5     # papers per run — run 11 times for 54 papers

# ── Log columns ───────────────────────────────────────────────────────────────
LOG_COLS = [
    "order", "arxiv_id", "title", "year",
    "status", "elapsed_s",
    "nodes", "edges", "gaps", "gaps_closed", "closure_rate", "velocity",
    "error",
]


# ── HTTP helpers ──────────────────────────────────────────────────────────────
class APIClient:
    """Thin wrapper around the research system REST API."""

    def __init__(self, base_url: str):
        self.base   = base_url.rstrip("/")
        self.token  = None
        self.session = requests.Session()

    def login(self, email: str, password: str) -> bool:
        resp = self.session.post(
            f"{self.base}/api/v1/auth/login",
            json={"email": email, "password": password},
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"❌ Login failed: {resp.status_code} {resp.text[:200]}")
            return False
        data = resp.json()
        self.token = data.get("access_token") or data.get("token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"
        print(f"✅ Logged in as {email}")
        return True

    def create_chat(self, title: str) -> Optional[str]:
        resp = self.session.post(
            f"{self.base}/api/v1/chats",
            json={"title": title},
            timeout=15,
        )
        if resp.status_code not in (200, 201):
            print(f"❌ Create chat failed: {resp.status_code}")
            return None
        return resp.json().get("id")

    def upload_pdf(self, chat_id: str, pdf_path: Path) -> Optional[str]:
        """Upload PDF and return paper_id."""
        with open(pdf_path, "rb") as f:
            resp = self.session.post(
                f"{self.base}/api/v1/chats/{chat_id}/upload",
                files={"file": (pdf_path.name, f, "application/pdf")},
                timeout=60,
            )
        if resp.status_code != 200:
            print(f"  ❌ Upload failed: {resp.status_code} {resp.text[:100]}")
            return None
        data = resp.json()
        # paper_id may be in different fields depending on your router
        return (data.get("paper_id") or
                data.get("id") or
                data.get("paper_analysis_id"))

    def trigger_analysis(self, chat_id: str) -> bool:
        resp = self.session.post(
            f"{self.base}/api/v1/chats/{chat_id}/analyze",
            timeout=30,
        )
        return resp.status_code in (200, 201, 202)

    def poll_analysis_status(
        self, chat_id: str, timeout: int = ANALYSIS_TIMEOUT
    ) -> str:
        """Poll until status is 'complete' or 'failed'. Returns final status."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                resp = self.session.get(
                    f"{self.base}/api/v1/chats/{chat_id}/analysis-status",
                    timeout=10,
                )
                if resp.status_code == 200:
                    data   = resp.json()
                    status = data.get("status", "")
                    if status in ("complete", "failed"):
                        return status
                    # show progress indicator
                    step = data.get("current_step", "")
                    print(f"    ⏳ {step or status} ...", end="\r", flush=True)
            except Exception:
                pass
            time.sleep(ANALYSIS_POLL_INTERVAL)
        return "timeout"

    def get_evolution(self, chat_id: str) -> Optional[Dict]:
        """Fetch graph evolution data for this chat."""
        resp = self.session.get(
            f"{self.base}/api/v1/chats/{chat_id}/graph-evolution",
            timeout=15,
        )
        if resp.status_code == 200:
            return resp.json()
        return None

    def get_latest_snapshot(self, chat_id: str) -> Optional[Dict]:
        """Get the most recent evolution snapshot."""
        data = self.get_evolution(chat_id)
        if not data:
            return None
        snapshots = data.get("snapshots", [])
        return snapshots[-1] if snapshots else None


# ── Manifest loader ───────────────────────────────────────────────────────────
def load_manifest() -> List[Dict]:
    """Load and sort manifest by year ascending (chronological order)."""
    if not MANIFEST_CSV.exists():
        print(f"❌ Manifest not found: {MANIFEST_CSV}")
        sys.exit(1)

    rows = []
    with open(MANIFEST_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row["year"]           = int(row.get("year", 0) or 0)
            row["pdf_downloaded"] = str(row.get("pdf_downloaded", "")).lower() == "true"
            rows.append(row)

    # Chronological sort — primary: year, secondary: arxiv_id (submission date proxy)
    rows.sort(key=lambda r: (r["year"], r["arxiv_id"]))

    downloaded = [r for r in rows if r["pdf_downloaded"]]
    print(f"📋 Manifest: {len(rows)} papers total, {len(downloaded)} with PDFs")
    return downloaded


# ── Progress tracker ──────────────────────────────────────────────────────────
def load_ingestion_log() -> Dict[str, Dict]:
    """Load existing ingestion log to support resuming."""
    completed = {}
    if INGESTION_LOG.exists():
        with open(INGESTION_LOG, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("status") == "complete":
                    completed[row["arxiv_id"]] = row
    return completed


def append_log_row(row: Dict) -> None:
    """Append one row to the ingestion log CSV."""
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    write_header = not INGESTION_LOG.exists()
    with open(INGESTION_LOG, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLS)
        if write_header:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in LOG_COLS})


# ── Summary printer ───────────────────────────────────────────────────────────
def print_summary(snapshots: List[Dict]) -> None:
    if not snapshots:
        print("No snapshots to summarize.")
        return

    print(f"\n{'='*64}")
    print(f"  KG EVOLUTION SUMMARY  —  {len(snapshots)} papers ingested")
    print(f"{'='*64}")
    print(f"  {'#':>3}  {'Year':>4}  {'Nodes':>5}  {'Edges':>5}  "
          f"{'Gaps':>5}  {'Closed':>6}  {'Rate':>6}  {'Velocity':>8}")
    print(f"  {'-'*60}")

    for s in snapshots:
        print(
            f"  {s.get('order', 0):>3}  "
            f"{s.get('year', 0):>4}  "
            f"{s.get('nodes', 0):>5}  "
            f"{s.get('edges', 0):>5}  "
            f"{s.get('gaps', 0):>5}  "
            f"{s.get('gaps_closed', 0):>6}  "
            f"{s.get('closure_rate', 0.0):>6.3f}  "
            f"{s.get('velocity', 0.0):>8.4f}"
        )

    rates = [s.get("closure_rate", 0.0) for s in snapshots if s.get("closure_rate", 0) > 0]
    if rates:
        avg_rate = sum(rates) / len(rates)
        peak     = max(rates)
        peak_ord = next(s.get("order", 0) for s in snapshots
                        if s.get("closure_rate", 0) == peak)
        total_closed = sum(s.get("gaps_closed", 0) for s in snapshots)
        total_opened = sum(s.get("gaps_opened", 0) for s in snapshots)
        print(f"\n  Avg closure rate : {avg_rate:.4f}")
        print(f"  Peak closure rate: {peak:.4f}  (paper #{peak_ord})")
        print(f"  Total gaps closed: {total_closed}")
        print(f"  Total gaps opened: {total_opened}")
        print(f"  Net gap change   : {total_opened - total_closed:+d}")
    print(f"{'='*64}\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    print(f"\n{'='*64}")
    print(f"  KG Evolution Experiment  —  Contribution 2")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*64}\n")

    # ── Step 0: Load manifest ─────────────────────────────────────────────────
    papers = load_manifest()
    if not papers:
        print("❌ No downloaded papers in manifest. Run corpus_collector.py first.")
        return

    # ── Step 1: Login ─────────────────────────────────────────────────────────
    client = APIClient(BASE_URL)
    if not client.login(EMAIL, PASSWORD):
        print("❌ Cannot proceed without authentication.")
        return

    # ── Step 2: Load existing progress ────────────────────────────────────────
    completed = load_ingestion_log()
    if completed:
        print(f"📋 Resuming — {len(completed)} papers already ingested")

    # ── Step 3: Create or reuse the experiment chat ───────────────────────────
    # All papers go into ONE chat so the graph accumulates.
    # If resuming, we need the same chat_id — store it in a state file.
    state_file = CORPUS_DIR / "experiment_state.json"
    chat_id    = None

    if state_file.exists():
        with open(state_file) as f:
            state = json.load(f)
        chat_id = state.get("chat_id")
        print(f"📋 Reusing experiment chat: {chat_id}")
    else:
        chat_id = client.create_chat("KGE Evolution Experiment 2018-2024")
        if not chat_id:
            print("❌ Failed to create experiment chat.")
            return
        state_file.parent.mkdir(parents=True, exist_ok=True)
        with open(state_file, "w") as f:
            json.dump({"chat_id": chat_id, "started_at": datetime.now().isoformat()}, f)
        print(f"✅ Created experiment chat: {chat_id}")

    # ── Step 4: Select next batch ─────────────────────────────────────────────
    # Filter out already-completed papers, then take next BATCH_SIZE.
    # This makes the script safe to run multiple times without repeating.
    pending    = [p for p in papers if p["arxiv_id"] not in completed]
    batch      = pending[:BATCH_SIZE]
    total_done = len(completed)
    total_all  = len(papers)

    if not batch:
        print(f"\n✅ All {total_all} papers already ingested.")
        evolution_data = client.get_evolution(chat_id)
        if evolution_data:
            print_summary(evolution_data.get("snapshots", []))
        print("Next step: python generate_figure7.py")
        return

    print(f"\n📦 Batch: papers {total_done+1}–{total_done+len(batch)} of {total_all}")
    print(f"   {total_done} done  |  {len(batch)} this run  |  {len(pending)-len(batch)} after this")

    # ── Step 5: Ingest batch ──────────────────────────────────────────────────
    snapshots_collected: List[Dict] = []
    failed = []

    for batch_idx, paper in enumerate(batch, 1):
        order = total_done + batch_idx   # global position across all runs
        arxiv_id = paper["arxiv_id"]
        title    = paper["title"]
        year     = paper["year"]
        pdf_path = Path(paper["pdf_path"])

        if not pdf_path.exists():
            print(f"  [{batch_idx}/{len(batch)}] (#{order}/{total_all}) [{year}] SKIP — no PDF  {title[:38]}")
            append_log_row({
                "order": order, "arxiv_id": arxiv_id, "title": title[:60],
                "year": year, "status": "skipped_no_pdf", "elapsed_s": 0,
            })
            continue

        print(f"\n  [{batch_idx}/{len(batch)}] (#{order}/{total_all}) [{year}] {title[:50]}")
        t_start = time.monotonic()

        # Upload PDF
        print(f"    📤 Uploading...")
        paper_id = client.upload_pdf(chat_id, pdf_path)
        if not paper_id:
            print(f"    ❌ Upload failed")
            failed.append(arxiv_id)
            append_log_row({
                "order": order, "arxiv_id": arxiv_id, "title": title[:60],
                "year": year, "status": "upload_failed", "elapsed_s": 0,
                "error": "upload failed",
            })
            continue

        # Trigger analysis
        print(f"    🔬 Analyzing (paper_id={paper_id[:8]}...)...")
        ok = client.trigger_analysis(chat_id)
        if not ok:
            print(f"    ❌ Analysis trigger failed")
            failed.append(arxiv_id)
            continue

        # Poll until complete
        status = client.poll_analysis_status(chat_id, timeout=ANALYSIS_TIMEOUT)
        elapsed = time.monotonic() - t_start
        print(f"    {'✅' if status == 'complete' else '❌'} {status} ({elapsed:.0f}s)")

        # Read latest evolution snapshot
        snapshot = client.get_latest_snapshot(chat_id)
        snap_data = {}
        if snapshot:
            snap_data = snapshot
            snapshots_collected.append({
                **snapshot,
                "arxiv_id": arxiv_id,
                "title":    title,
            })
            print(
                f"    📊 nodes={snapshot.get('nodes',0)} "
                f"edges={snapshot.get('edges',0)} "
                f"gaps={snapshot.get('gaps',0)} "
                f"closed={snapshot.get('gaps_closed',0)} "
                f"rate={snapshot.get('closure_rate',0.0):.3f} "
                f"vel={snapshot.get('velocity',0.0):.4f}"
            )

        # Log this paper
        append_log_row({
            "order":        order,
            "arxiv_id":     arxiv_id,
            "title":        title[:60],
            "year":         year,
            "status":       status,
            "elapsed_s":    round(elapsed, 1),
            "nodes":        snap_data.get("nodes", ""),
            "edges":        snap_data.get("edges", ""),
            "gaps":         snap_data.get("gaps", ""),
            "gaps_closed":  snap_data.get("gaps_closed", ""),
            "closure_rate": snap_data.get("closure_rate", ""),
            "velocity":     snap_data.get("velocity", ""),
            "error":        "" if status == "complete" else status,
        })

        if status == "failed":
            failed.append(arxiv_id)

        if batch_idx < len(batch) and arxiv_id not in failed:
            print(f"    ⏳ Waiting {INTER_PAPER_DELAY}s — Groq rate limit window...")
            time.sleep(INTER_PAPER_DELAY)

    # ── Step 6: Progress report + evolution fetch ────────────────────────────
    total_ingested = total_done + len(batch) - len(failed)
    remaining      = total_all - total_ingested
    runs_left      = max(0, (remaining + BATCH_SIZE - 1) // BATCH_SIZE)

    print(f"\n{'─'*64}")
    print(f"  Batch done: {len(batch)-len(failed)}/{len(batch)} papers ingested")
    print(f"  Progress  : {total_ingested}/{total_all} papers total")
    if remaining > 0:
        print(f"  Remaining : {remaining} papers (~{runs_left} more run(s))")
        print(f"  ⏳ Wait ~2 min for Groq window to reset, then run again.")
    else:
        print(f"  ✅ ALL {total_all} PAPERS COMPLETE — run generate_figure7.py")
    print(f"{'─'*64}\n")

    print("📈 Fetching current evolution data...")
    evolution_data = client.get_evolution(chat_id)

    if evolution_data:
        # Save raw evolution data
        with open(RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump({
                "experiment_chat_id": chat_id,
                "papers_ingested":    total_ingested,
                "papers_failed":      len(failed),
                "generated_at":       datetime.now().isoformat(),
                "snapshots":          evolution_data.get("snapshots", []),
                "velocity_stats":     evolution_data.get("velocity_stats", {}),
            }, f, indent=2)
        print(f"✅ Evolution data saved: {RESULTS_JSON}")

        # Save persistent gaps
        persistent = evolution_data.get("persistent_gaps", [])
        with open(PERS_GAPS_JSON, "w", encoding="utf-8") as f:
            json.dump(persistent, f, indent=2, ensure_ascii=False)
        print(f"✅ Persistent gaps saved: {PERS_GAPS_JSON}  ({len(persistent)} gaps)")

        # Print summary
        print_summary(evolution_data.get("snapshots", []))

        # Print velocity stats (Table 5 data)
        vs = evolution_data.get("velocity_stats", {})
        if vs:
            print("Table 5 data (copy these numbers):")
            print(f"  Average closure rate : {vs.get('avg_velocity', 0):.4f}")
            print(f"  Peak closure rate    : {vs.get('peak_velocity', 0):.4f}")
            print(f"  Peak at paper #      : {vs.get('peak_at_order', 0)}")
            print(f"  Field trend          : {vs.get('trend', 'N/A')}")
            print(f"  Total gaps closed    : {vs.get('total_closed', 0)}")
            print(f"  Total gaps opened    : {vs.get('total_opened', 0)}")
    else:
        print("⚠  Could not fetch evolution data from API")
        print(f"   Check: GET {BASE_URL}/api/v1/chats/{chat_id}/graph-evolution")

    # ── Step 7: Final status ──────────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  Batch summary")
    print(f"  Chat ID      : {chat_id}")
    print(f"  This batch   : {len(batch)-len(failed)}/{len(batch)} papers")
    print(f"  Total done   : {total_ingested}/{total_all}")
    if failed:
        print(f"  Failed IDs   : {', '.join(failed)}")
    print(f"  Results      : {RESULTS_JSON}")
    print(f"  Log          : {INGESTION_LOG}")
    print(f"{'='*64}")
    if remaining > 0:
        print(f"  Run again for next {min(BATCH_SIZE, remaining)} papers.")
    else:
        print(f"  Next step: python generate_figure7.py")


if __name__ == "__main__":
    main()
