"""End-to-end smoke test for AMARIS API.

Flow:
1. Check /health
2. Register (or reuse) smoke-test user and log in
3. Create chat
4. Upload sample PDF and wait for ingestion ready
5. Trigger analysis and wait for completion
6. Fetch analysis output
7. Ask one QA question
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

import requests


def _fail(msg: str) -> None:
    print(f"[SMOKE FAIL] {msg}", file=sys.stderr)
    sys.exit(1)


def _poll_until(
    session: requests.Session,
    url: str,
    done_values: set[str],
    fail_values: set[str],
    timeout_s: int,
    interval_s: float,
    label: str,
) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_payload: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = session.get(url, timeout=15)
        if resp.status_code != 200:
            _fail(f"{label}: HTTP {resp.status_code} from {url}: {resp.text}")
        last_payload = resp.json()
        status = str(last_payload.get("status", "unknown"))
        if status in done_values:
            return last_payload
        if status in fail_values:
            _fail(f"{label}: status={status} error={last_payload.get('error')}")
        time.sleep(interval_s)
    _fail(f"{label}: timed out after {timeout_s}s (last={last_payload})")
    return {}


def run_smoke(
    base_url: str,
    pdf_paths: list[Path],
    email: str,
    username: str,
    password: str,
    llm_id: str,
    timeout_s: int,
    cleanup: bool,
) -> None:
    base_url = base_url.rstrip("/")
    for p in pdf_paths:
        if not p.is_file():
            _fail(f"Sample PDF not found: {p}")

    session = requests.Session()
    chat_id: str | None = None

    try:
        print(f"[1/8] Checking health at {base_url}/health ...")
        r = session.get(f"{base_url}/health", timeout=15)
        if r.status_code != 200:
            _fail(f"Health check failed: HTTP {r.status_code} {r.text}")
        health = r.json()
        if health.get("database") != "ok" or health.get("redis") != "ok":
            _fail(f"Health degraded: {health}")

        print(f"[2/8] Registering/signing in user {email} ...")
        reg = session.post(
            f"{base_url}/auth/register",
            json={"email": email, "username": username, "password": password},
            timeout=15,
        )
        if reg.status_code not in (201, 400):
            _fail(f"Register failed: HTTP {reg.status_code} {reg.text}")

        login = session.post(
            f"{base_url}/auth/login",
            json={"email": email, "password": password},
            timeout=15,
        )
        if login.status_code != 200:
            _fail(f"Login failed: HTTP {login.status_code} {login.text}")
        token = login.json().get("access_token")
        if not token:
            _fail(f"Login response missing access_token: {login.json()}")
        session.headers.update({"Authorization": f"Bearer {token}"})

        print("[3/8] Creating chat ...")
        chat_resp = session.post(
            f"{base_url}/chats",
            json={"title": "Smoke Test Chat", "llm_id": llm_id, "allow_search": False},
            timeout=15,
        )
        if chat_resp.status_code != 201:
            _fail(f"Create chat failed: HTTP {chat_resp.status_code} {chat_resp.text}")
        chat_id = chat_resp.json()["id"]

        print(f"[4/8] Uploading {len(pdf_paths)} PDF(s) to chat {chat_id} ...")
        for idx, pdf_path in enumerate(pdf_paths, 1):
            with pdf_path.open("rb") as f:
                up = session.post(
                    f"{base_url}/chats/{chat_id}/upload",
                    files={"file": (pdf_path.name, f, "application/pdf")},
                    timeout=30,
                )
            if up.status_code != 200:
                _fail(f"Upload #{idx} failed: HTTP {up.status_code} {up.text}")

            print(f"[5/8] Waiting for PDF #{idx} ingestion ...")
            _poll_until(
                session,
                f"{base_url}/chats/{chat_id}/status",
                done_values={"ready"},
                fail_values={"failed"},
                timeout_s=min(timeout_s, 180),
                interval_s=2.0,
                label=f"ingest-{idx}",
            )

        # Verify duplicate upload detection returns 409
        with pdf_paths[0].open("rb") as f:
            dup = session.post(
                f"{base_url}/chats/{chat_id}/upload",
                files={"file": (pdf_paths[0].name, f, "application/pdf")},
                timeout=30,
            )
        if dup.status_code != 409:
            _fail(f"Expected 409 on duplicate upload, got HTTP {dup.status_code}: {dup.text}")

        print("[6/8] Starting analysis pipeline ...")
        an = session.post(f"{base_url}/chats/{chat_id}/analyze", timeout=15)
        if an.status_code != 200:
            _fail(f"Analyze trigger failed: HTTP {an.status_code} {an.text}")

        print("[7/8] Waiting for analysis completion ...")
        _poll_until(
            session,
            f"{base_url}/chats/{chat_id}/analysis-status",
            done_values={"complete"},
            fail_values={"failed"},
            timeout_s=timeout_s,
            interval_s=3.0,
            label="analysis",
        )

        res = session.get(f"{base_url}/chats/{chat_id}/analysis", timeout=15)
        if res.status_code != 200:
            _fail(f"Get analysis failed: HTTP {res.status_code} {res.text}")
        papers = res.json().get("papers", [])
        if len(papers) != len(pdf_paths):
            _fail(f"Expected {len(pdf_paths)} papers in analysis, got {len(papers)}: {res.json()}")

        print("[8/8] Asking one QA question ...")
        qa = session.post(
            f"{base_url}/chats/{chat_id}/message",
            json={
                "message": "What model and dataset are evaluated in this paper?",
                "llm_id": llm_id,
                "allow_search": False,
            },
            timeout=60,
        )
        if qa.status_code != 200:
            _fail(f"QA failed: HTTP {qa.status_code} {qa.text}")
        answer = qa.json().get("answer", "").strip()
        if not answer:
            _fail(f"QA returned empty answer: {qa.json()}")

        print(f"[SMOKE PASS] papers={len(papers)} answer_chars={len(answer)}")
    finally:
        if cleanup and chat_id:
            try:
                session.delete(f"{base_url}/chats/{chat_id}", timeout=10)
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="AMARIS end-to-end smoke test")
    parser.add_argument(
        "--base-url",
        default=os.getenv("BACKEND_ORIGIN_URL", "http://127.0.0.1:8000/api/v1"),
        help="API base URL including /api/v1",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("tests/fixtures/sample_paper.pdf"),
        help="Path to primary sample PDF fixture",
    )
    parser.add_argument(
        "--second-pdf",
        type=Path,
        default=None,
        help="Optional second PDF fixture for multi-paper smoke testing",
    )
    parser.add_argument("--email", default="smoke_test@example.com")
    parser.add_argument("--username", default="smoke_tester")
    parser.add_argument("--password", default="SmokeTestPass123!")
    parser.add_argument("--llm-id", default="llama-3.1-8b-instant")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()

    pdfs = [args.pdf] + ([args.second_pdf] if args.second_pdf else [])
    run_smoke(
        base_url=args.base_url,
        pdf_paths=pdfs,
        email=args.email,
        username=args.username,
        password=args.password,
        llm_id=args.llm_id,
        timeout_s=args.timeout,
        cleanup=args.cleanup,
    )


if __name__ == "__main__":
    main()
