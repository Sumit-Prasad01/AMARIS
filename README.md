# AMARIS: Autonomous Multi-Agent Research Intelligence System

AMARIS is a full-stack research-paper workspace. A signed-in user creates a chat, uploads one or more PDFs, indexes their text for retrieval, then starts a separate multi-agent analysis job. The system produces structured entities, section and comprehensive summaries, a refined summary with quality score, source-faithfulness signals, knowledge-graph triples, research gaps, related arXiv papers, comparisons, and a literature review. The same chat supports grounded question answering over its indexed papers, with optional web search.

> **Current status:** active development. This README documents the repository as implemented, including operational constraints in [Known limitations](#known-limitations). It does not claim benchmark results or deployment status that are not present in the codebase.

## Architecture

```mermaid
flowchart TB
  U[Researcher] --> S[Streamlit UI :8501]
  S -->|JWT Bearer / HTTP + SSE| F[FastAPI :8000 /api/v1]
  F --> A[Auth and chat services]
  F --> I[Upload and background job controller]
  A --> PG[(PostgreSQL)]
  A --> R[(Redis)]
  I --> P[PDF parsing and chunking]
  P --> Q[(Qdrant)]
  I --> O[OrchestratorAgent]
  O --> G[Specialized analysis agents]
  G --> N[(Neo4j)]
  G --> PG
  G --> AR[arXiv API]
  S -->|Ask question| F
  F --> QA[Hybrid GraphRAG QA]
  QA --> Q
  QA --> N
  QA --> R
  QA --> W[Tavily, optional]
  QA --> L[OpenRouter LLM]
```

### Processing architecture

```mermaid
flowchart LR
  PDF[PDF] --> LDR[PyPDFLoader]
  LDR --> CLEAN[Clean pages; remove reference tail]
  CLEAN --> SEC[Section tagging]
  SEC --> CHUNK[1000-char chunks / 200 overlap]
  CHUNK --> EMB[all-MiniLM-L6-v2 embeddings]
  EMB --> Q[(Qdrant research_papers)]
  Q --> ORCH[Orchestrator]
  ORCH --> EX[Entity extraction]
  EX --> SUM[BART section summaries + OpenRouter synthesis]
  SUM --> CRITIC[Critic / optional refinement]
  CRITIC --> FAITH[Cross-encoder summary faithfulness]
  FAITH --> TRIP[LLM triple extraction]
  TRIP --> TF[Triple faithfulness filter]
  TF --> KG[Neo4j graph build]
  KG --> GAP[Gap detection + evidence scoring]
  GAP --> SNAP[Graph evolution snapshot]
  SNAP --> X[Comparison, cross-paper gaps, literature review]
```

## Features

- PDF ingestion with background indexing, file-size validation (50 MB), and per-chat artifact storage.
- Session-scoped dense retrieval with `sentence-transformers/all-MiniLM-L6-v2` and Qdrant.
- Hybrid QA: dense Qdrant search, BM25, Neo4j subgraph context, reciprocal-rank fusion, BGE cross-encoder reranking, optional Tavily context, and OpenRouter synthesis.
- Configurable chat LLM options: `llama-3.1-8b-instant`, `llama-3.3-70b-versatile`, `llama3-70b-8192`, `openai/gpt-oss-20b`, and `openai/gpt-oss-120b`.
- Structured extraction of title/year, models, datasets, metrics, methods, tasks, findings, limitations, and contributions.
- Two-stage summarization: local `facebook/bart-large-cnn` section summaries followed by OpenRouter comprehensive synthesis.
- Critic reflection/refinement, BGE-based sentence support scoring, and triple/gap evidence scoring.
- Neo4j knowledge graph with paper, model, dataset, task, metric, and method entities plus typed triples.
- Research-gap detection, related-paper discovery through arXiv, comparison, multi-paper gap detection, and literature-review generation.
- JWT authentication, Redis-backed chat memory/session/blocklist state, PostgreSQL persistence, SSE chat streaming, and ZIP export.

## Repository map

| Path | Responsibility |
| --- | --- |
| `api/` | FastAPI application, versioned routers, dependencies, request schemas. |
| `frontend/` | Streamlit single-page application, auth, sidebar, analysis rendering, export, CSS. |
| `src/research_intelligence_system/agents/` | Analysis agents and the orchestrator. |
| `src/research_intelligence_system/rag/` | PDF parsing, embeddings/Qdrant, hybrid retriever, reranker, OpenRouter LLM factory. |
| `src/research_intelligence_system/knowledge_graph/` | Triple extraction, Neo4j access/building, graph-evolution tracker. |
| `src/research_intelligence_system/database/` | Async SQLAlchemy models and repositories. |
| `src/research_intelligence_system/services/` | Auth, chat lifecycle, and Redis services. |
| `src/research_intelligence_system/tools/` | arXiv discovery and Tavily web-search integration. |
| `scripts/` | Verification and maintenance utilities (`smoke_test.py`, `backfill_paper_id.py`, `find_orphans.py`). |
| `tests/` | Unit (`tests/unit`), integration (`tests/integration`), fakes (`tests/fakes.py`), and sample PDFs (`tests/fixtures/`). |
| `System-Architecture.md` | Detailed implementation architecture. |

## Prerequisites

- Python 3.10+.
- Docker and Docker Compose for Qdrant, PostgreSQL, Redis, and Neo4j.
- An OpenRouter API key (free models available via openrouter/free). Tavily is optional and only used when chat web search is enabled.
- Local Hugging Face model availability. Embeddings and the reranker are loaded from local cache in parts of the runtime; the first cross-encoder load may download its model.
- GPU is optional. `torch.cuda.is_available()` selects CUDA for embeddings, BART, and cross-encoder models when available.

## Configuration

Copy `.env.example` to `.env` and fill in local values. Do not commit `.env` or real credentials.

```dotenv
OPENROUTER_API_KEY=
TAVILY_API_KEY=
HF_TOKEN=
HUGGINGFACEHUB_API_TOKEN=
FRONTEND_ORIGIN_URL=http://localhost:8501
BACKEND_ORIGIN_URL=http://127.0.0.1:8000/api/v1
POSTGRES_USER=change_me_pg_user
POSTGRES_PASSWORD=change_me_pg_password
POSTGRES_DB=research_db
DATABASE_URL=postgresql+asyncpg://change_me_pg_user:change_me_pg_password@127.0.0.1:5432/research_db
QDRANT_URL=http://127.0.0.1:6333
REDIS_URL=redis://127.0.0.1:6379/0
NEO4J_URI=bolt://127.0.0.1:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=
SECRET_KEY=use-a-long-random-production-secret
COOKIE_SECRET=use-a-separate-random-secret
```

`Settings` reads these values in `src/research_intelligence_system/config/settings.py`. Both `HUGGINGFACEHUB_API_TOKEN` (preferred) and the legacy spelling `HUGGINFACEHUB_API_TOKEN` are accepted. `FRONTEND_ORIGIN_URL` is the sole allowed CORS origin, so it must exactly match the Streamlit origin.

## Local setup and run

### 1. Environment and backing services

```powershell
cp .env.example .env
# Fill in OPENROUTER_API_KEY and local service credentials in .env
docker compose up -d
```

### 2. Local Python `.venv` (with GPU support)

```powershell
uv sync --frozen --group dev --inexact
# or: python -m venv .venv && .\.venv\Scripts\Activate.ps1 && pip install -r requirements.txt
```

Run the API, background worker, and Streamlit UI locally from `.venv` in separate terminals:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.research_intelligence_system.worker
```

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/app.py
```

When GNU `make` is available, `make up && make api` and `make ui` wrap the commands above. Run `python scripts/smoke_test.py --cleanup` against the running API to verify registration, PDF upload, analysis, and QA end to end.

### Tests

- **Unit & API tests (no GPU, network, or external DBs required):**
  ```powershell
  .\.venv\Scripts\pytest.exe -m "not integration"
  ```
- **Integration tests (requires `docker compose up -d`; uses in-memory LLM/HF fakes):**
  ```powershell
  .\.venv\Scripts\pytest.exe -m integration
  ```
- **Coverage & lint:** `.\.venv\Scripts\pytest.exe --cov`, `.\.venv\Scripts\ruff.exe check .`, and `.pre-commit-config.yaml` (`ruff` hooks).
- **Evaluation harness:** Run offline ablations and regenerate [docs/EVALUATION.md](docs/EVALUATION.md) with:
  ```powershell
  .\.venv\Scripts\python.exe -m evaluation.run --suite all --mode fake --update-docs
  ```
  Use `python -m evaluation.datasets.download_papers` to fetch the 16 open-access arXiv PDFs under `evaluation/datasets/pdfs/` (gitignored) before running `--mode live`.

Open `http://localhost:8501`; FastAPI OpenAPI documentation is at `http://localhost:8000/docs`.

The API lifespan calls `init_db()` (creating any missing tables for first-run convenience), connects Redis, and starts embedding-model prewarming. For schema migrations on existing databases, run `alembic upgrade head` (for legacy `init_db()` databases without an `alembic_version` row, stamp the baseline first with `alembic stamp 415b52f4986e && alembic upgrade head`). It connects to Neo4j when graph operations are first requested. `docker-compose.yml` publishes Qdrant `6333/6334`, PostgreSQL `5432`, Redis `6379`, and Neo4j `7474/7687`.

## User workflow

1. Register or sign in; the browser stores a short-lived Redis session id in the URL and uses a JWT bearer token for protected APIs.
2. Create a chat and upload PDF files. Each upload is written to `artifacts/data/<chat_id>/`, parsed, chunked, embedded, and inserted into Qdrant in a background task.
3. Polling reports the ingestion state. Once ready, select **Run Analysis**.
4. A second background task runs the orchestration pipeline and persists outputs. The UI polls `analysis-status`, then displays results and offers a ZIP download.
5. Ask questions in the chat. The frontend prefers the SSE endpoint and falls back to the non-streaming endpoint if streaming fails.

## Analysis pipeline

| Stage | Component | Output / persistence |
| --- | --- | --- |
| 1 | `parse_pdf_document` | Pluggable `PDF_PARSER` (`docling` default with CPU/OCR/TableFormer + automatic fallback to `pymupdf`, or `legacy` PyPDFLoader): layout ordering, font-size headings, separate `type=table` chunks (`paper_tables`), extracted figure PNGs + caption chunks (`paper_figures`), and `references_raw` excluded from embeddings. |
| 2 | `ExtractionAgent` | Structured entities and metadata in `PaperAnalysis.entities`. |
| 3 | `SummarizerAgent` | BART section summaries and OpenRouter comprehensive summary in `summaries`. |
| 4 | `CriticAgent` | Refined summary, quality score, missing entities, validation flag. |
| 5 | `hallucination_detector` | Sentence-level support, faithfulness/hallucination scores, plus best-supporting page/chunk provenance (`summary_sentence_support`). |
| 6 | `TripleExtractor` | Validated triples; filtered via `hallucination_detector` before saving supported and rejected rows to `knowledge_triples` and supported triples to `PaperAnalysis.triples`. |
| 7 | `GraphBuilder` | Paper/entity nodes and relationship edges, namespaced by `chat_id`. |
| 7b | `reference_parser` | Parses `references_raw`, resolves citations via OpenAlex -> Semantic Scholar -> arXiv (24h Redis cache), stores `paper_references`, cross-links uploaded papers, and writes Neo4j `CITES` edges (`ExternalPaper` or sibling `Paper`). |
| 8 | `discover_related_papers` | Merges arXiv, OpenAlex, and Semantic Scholar results; dedupes by DOI/arXiv ID/title; ranks by entity relevance and bibliographic coupling. |
| 9 | `GapDetectionAgent` | Missing edges, contextual research gaps, future directions, novelty score. |
| 10 | `GraphEvolutionTracker` | Per-paper PostgreSQL snapshot of graph/gap deltas. |
| 11 | `ComparisonAgent` | Direct or web-augmented comparison for the chat. |
| 12 | `detect_cross_paper_gaps` | Cross-paper gaps and field-level insight when more than one paper exists. |
| 13 | `LiteratureReviewAgent` | Themes, review text, gap summary, directions, quality score, and resolved bibliography. |

Detailed dependency and data-flow diagrams are in [System-Architecture.md](System-Architecture.md).

## API overview

All routes below are prefixed with `/api/v1`. Protected routes require `Authorization: Bearer <access_token>`.

| Method | Route | Purpose |
| --- | --- | --- |
| `POST` | `/auth/register` | Create a user (enforces password strength and IP rate limit). |
| `POST` | `/auth/login` | Return short-lived JWT access token, refresh token, and single-use session id. |
| `POST` | `/auth/refresh` | Rotate a single-use refresh token into a new access/refresh pair. |
| `POST` | `/auth/logout` | Blocklist the current access JWT and revoke optional refresh token. |
| `GET` / `DELETE` | `/auth/session/{session_id}` | Single-use UA-bound session restore or remove Redis session data. |
| `POST` / `GET` | `/chats` | Create or list the current user's chats. |
| `GET` | `/chats/{chat_id}/history` | Load persisted messages. |
| `PATCH` / `DELETE` | `/chats/{chat_id}` | Rename, update per-chat `llm_id`/`allow_search`, or remove a chat. |
| `POST` | `/chats/{chat_id}/upload` | Upload one PDF cleanly via streaming and enqueue a durable `ingest` job. |
| `GET` | `/chats/{chat_id}/status` | Read durable ingestion job status and uploaded paper IDs from PostgreSQL. |
| `POST` | `/chats/{chat_id}/analyze` | Enqueue durable multi-agent analysis (`?resume=true&force=false`). |
| `POST` | `/chats/{chat_id}/analysis/cancel` | Request cooperative cancellation between stages for an active analysis job. |
| `GET` | `/chats/{chat_id}/analysis-status` | Read durable analysis status plus persisted per-stage timings and LLM token usage (`stages`). |
| `GET` | `/chats/{chat_id}/analysis` | Return persisted per-paper (`summary_sentence_support` included) and cross-paper outputs. |
| `GET` | `/chats/{chat_id}/graph` | Return chat-scoped Neo4j nodes and edges with optional `paper_id`, `min_confidence`, `limit`, and `include_citations` filters. |
| `GET` | `/chats/{chat_id}/graph/evolution` | Return the `GraphSnapshot` evolution curve and aggregate velocity stats. |
| `GET` | `/chats/{chat_id}/graph/persistent-gaps` | Return gaps persisting across snapshots (`?min_appearances=2`) with evidence scores and supporting papers. |
| `GET` | `/chats/{chat_id}/papers/{paper_id}/references` | Return parsed and resolved bibliographic references (with cross-links to uploaded papers). |
| `DELETE` | `/chats/{chat_id}/papers/{paper_id}` | Remove an individual paper from PostgreSQL, Qdrant, Neo4j, retriever cache, and disk. |
| `GET` | `/chats/{chat_id}/papers/{paper_id}/page/{page_number}.png` | Render an authenticated 1-indexed PDF page PNG via PyMuPDF with optional `?highlight=` text highlighting. |
| `GET` | `/chats/{chat_id}/papers/{paper_id}/figures/{figure_id}.png` | Serve an authenticated extracted embedded figure PNG for the paper. |
| `POST` | `/chats/{chat_id}/message` | Get a complete QA answer with inline `[n]` citations and `sources`. |
| `POST` | `/chats/{chat_id}/stream` | Get a `text/event-stream` QA answer emitting a final `sources` JSON event before `[DONE]`. |
| `GET` | `/health/live` | Liveness probe (confirms the API process is up). |
| `GET` | `/health/ready` | Readiness probe checking PostgreSQL, Redis, Qdrant, Neo4j (`200` / `503`) and OpenRouter/Tavily config. |
| `GET` | `/health` | Aggregate health endpoint returning full readiness component status (`200`). |

## Storage and retention

- **PostgreSQL:** users, chats, messages, paper analyses, individual triples, comparisons, reviews, graph snapshots, analysis stage observability (`analysis_runs`, `analysis_stage_runs`), and durable job checkpoints (`jobs`, `job_stages`).
- **Qdrant:** chunk embeddings in the `research_papers` collection with payload indexes on `metadata.chat_id` and `metadata.paper_id`; per-paper analysis filters by `chat_id` + `paper_id`, and QA supports optional `paper_ids` filtering.
- **Neo4j:** graph entities and relationships scoped with `chat_id`; entities can be reused within a chat.
- **Redis:** last 10 chat messages for 24 hours, 15-minute single-use UI restore sessions (`ua_hash`-bound), single-use refresh token records (`7` days), rate-limit/login-lockout counters, JWT blocklist entries, durable worker queue (`amaris:jobs`), job cancel signals, and shared OpenRouter TPM/gap limiter (`llm:usage:*`, `llm:last_call`).
- **Filesystem:** uploaded PDFs under `artifacts/data/<chat_id>/` (sanitized names, `20` PDFs/chat cap, `250 MB`/user storage quota).
- **Caches:** PDF parse cache (1 hour), BM25 cache (5 minutes), vector-search cache (60 seconds), reranker cache (5 minutes), and QA-answer cache (5 minutes).

## Security notes

- **Authentication & sessions:** Passwords use bcrypt hashes and require at least 10 characters (rejecting common weak passwords). Access tokens are short-lived HS256 JWTs (`30` minutes); refresh tokens (`7` days) rotate single-use in Redis and are refreshed transparently on `401` by the Streamlit UI.
- **Session URL (`?sid=`) residual risk:** The `?sid=` bootstrap query parameter is short-lived (15 minutes), single-use, bound to a SHA-256 `User-Agent` hash, redacted from API access logs, and popped from `st.query_params` immediately after restore; however, while in transit in the browser URL before redirect/pop, a local browser history entry may still capture it.
- **Brute-force & rate limiting:** Redis-backed rate limits return HTTP `429` with `Retry-After` on `/auth/register`, `/auth/login`, `/auth/refresh`, `/chats/{id}/upload`, `/chats/{id}/message`, and `/chats/{id}/stream`. Repeated login failures trigger progressive backoff and temporary account+IP lockout (`429`), with constant-time-style password checking so email existence is not disclosed.
- **Upload & compute bounds:** `/chats/{id}/upload` validates `.pdf` extension, checks `%PDF-` magic bytes and the `50 MB` limit while streaming chunks (without loading huge uploads into RAM), sanitizes filenames, and enforces per-chat file count (`20`) and per-user storage (`250 MB`) quotas; PDF parsing caps documents at `300` pages.
- **Prompt injection & Cypher safety:** Untrusted PDF chunks, paper analysis context, and web results are sanitized via `prompt_guard` (stripping/logging known override patterns) and wrapped inside `<untrusted_...>` passive-data tags. Neo4j queries parameterize all values and allowlist node labels / Cypher relationship identifiers.
- **Startup & HTTP hardening:** `validate_startup_security()` rejects placeholder or short (`<32` char) `SECRET_KEY` values on startup (`ENVIRONMENT=production` also hides `/docs`, `/redoc`, `/openapi.json`, and internal error traces). Responses include `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `X-Frame-Options: DENY`. Compose requires credentials from `.env` with no default passwords.
- **Dependency audit:** Run `pip-audit` periodically against `.venv` before deploying.

## Observability and logging

- **Structured logs:** Application logs emit single-line JSON by default (`LOG_FORMAT=json`, `LOG_LEVEL=INFO`) to `stdout` and `logs/log_YYYY-MM-DD.log`; set `LOG_FORMAT=text` for human-readable output.
- **Request correlation:** FastAPI middleware accepts or generates `X-Request-ID`, echoes it in response headers, and propagates `request_id`, `user_id`, `chat_id`, and `paper_id` via `contextvars` without logging PII or secrets.
- **Pipeline stage telemetry:** `OrchestratorAgent` persists run and per-stage status, duration (`duration_ms`), model name, and LLM token counts in `analysis_runs` and `analysis_stage_runs`, surfaced in `GET /api/v1/chats/{chat_id}/analysis-status`.

## Known limitations

- The active development and GPU workflow runs FastAPI, the background worker (`python -m src.research_intelligence_system.worker`), and Streamlit locally in `.venv` against containerized backing services in `docker-compose.yml`.
- Note: the durable worker uses native `redis.asyncio` + PostgreSQL directly (preserving `worker.ingest_paper` / `worker.run_analysis` entrypoints) rather than adding `arq`, because `arq 0.28.0` pins `redis<6` while the environment uses `redis 8.x`.
- Process-local caches (BM25, vector-search, reranker, QA-answer cache) remain per API process.

## Documentation

- [System-Architecture.md](System-Architecture.md) is the complete implementation architecture, including the data model and operational behavior.

## License

No license file is included in the repository.
