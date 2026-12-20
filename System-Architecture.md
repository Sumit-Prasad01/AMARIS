# AMARIS System Architecture

## 1. Scope and implementation status

This document describes the code currently present in the repository. AMARIS is a local/full-stack research-paper analysis application: Streamlit is the browser-facing UI, FastAPI is the API boundary, PostgreSQL is durable application storage, Redis holds ephemeral state, Qdrant holds paper chunk vectors, Neo4j holds knowledge-graph data, OpenRouter supplies hosted generation, and arXiv/Tavily provide external research context.

The primary runtime entry points are `api/main.py`, `src/research_intelligence_system/worker.py`, and `frontend/app.py`.

## 2. Component architecture

```mermaid
flowchart TB
  subgraph Client[Presentation]
    UI[Streamlit frontend/app.py]
    ZIP[ZIP exporter]
  end
  subgraph API[FastAPI api/main.py]
    AUTH[auth_router]
    CHAT[chat_router]
    PAPER[paper_router]
    HEALTH[health_router]
  end
  subgraph Application[Application services]
    AS[AuthService]
    CS[ChatService]
    PP[Paper processing pipeline]
    OR[OrchestratorAgent]
    QA[QA system]
  end
  subgraph Models[Local and hosted inference]
    BART[facebook/bart-large-cnn]
    EMB[all-MiniLM-L6-v2]
    BGE[BAAI/bge-reranker-base]
    OROUTER[OpenRouter OpenRouterChatModel]
  end
  subgraph Data[Data services]
    PG[(PostgreSQL)]
    REDIS[(Redis)]
    QDRANT[(Qdrant)]
    NEO[(Neo4j)]
    FS[artifacts/data]
  end
  subgraph External[External services]
    ARXIV[arXiv]
    TAVILY[Tavily]
  end
  UI --> API
  UI --> ZIP
  API --> Application
  AS --> PG & REDIS
  CS --> PG & REDIS & QA
  PAPER --> FS & PP & OR
  PP --> QDRANT & EMB
  OR --> BART & BGE & OROUTER & ARXIV & PG & NEO
  QA --> QDRANT & NEO & BGE & OROUTER & TAVILY & PG
```

### Boundary responsibilities

| Layer | Modules | Responsibility |
| --- | --- | --- |
| Presentation | `frontend/` | Authentication UI, chat navigation, uploads, polling, SSE rendering, analysis cards, export. |
| HTTP/API | `api/` | Versioned routes under `/api/v1`, JWT dependencies, CORS, gzip, lifespan, timing/error middleware. |
| Application | `services/`, `pipeline/`, `core/` | Authentication, chat persistence/memory, ingestion, orchestration, QA synthesis. |
| Intelligence | `agents/`, `rag/`, `knowledge_graph/` | Extraction, summary/reflection, grounded triples/gaps, graph building, retrieval and reranking. |
| Persistence | `database/`, Redis/Qdrant/Neo4j adapters | Durable records, ephemeral state, vectors, graph. |
| Integration | `tools/` | arXiv related-paper discovery and Tavily search. |

## 3. Runtime lifecycle

At FastAPI startup, `lifespan()` creates SQLAlchemy tables with `init_db()`, opens the Redis singleton, and schedules embedding initialization in an executor. The application then serves one Uvicorn worker on port 8000. HTTP middleware gzip-compresses responses larger than 1 KB, restricts CORS to `FRONTEND_ORIGIN_URL`, adds `X-Response-Time-Ms`, and returns a JSON 500 for uncaught exceptions.

The Streamlit page loads global CSS, attempts to restore a Redis session when the URL has `?sid=...`, loads chats, and drives all backend work through `requests`. It uses synchronous polling for ingestion and analysis. For QA it posts to the SSE endpoint, appends streamed events until `[DONE]`, and uses a regular POST fallback when streaming errors.

## 4. Authentication and authorization

```mermaid
sequenceDiagram
  participant UI as Streamlit
  participant API as FastAPI
  participant DB as PostgreSQL
  participant R as Redis
  UI->>API: POST /auth/register
  API->>DB: bcrypt hash and insert User
  UI->>API: POST /auth/login
  API->>DB: verify bcrypt hash
  API->>API: create HS256 JWT, 1-day exp and jti
  API->>R: store session:{id}, TTL 24h
  API-->>UI: access_token + session_id
  UI->>API: protected request with Bearer JWT
  API->>R: reject if blocklist:{jti} exists
  API->>DB: verify chat belongs to user where applicable
```

`User`, `Chat`, `Message`, and all chat-associated analysis tables are durable. Chats use soft deletion (`is_deleted`). Redis retains the hot tail of chat history (10 messages, 24 hours), session restoration data (24 hours), and token blocklist entries for the token's remaining lifetime.

## 5. PDF ingestion

```mermaid
sequenceDiagram
  participant UI
  participant API
  participant Disk as artifacts/data/<chat_id>
  participant Parser
  participant Q as Qdrant
  participant DB as PostgreSQL
  UI->>API: POST /chats/{id}/upload (PDF)
  API->>API: validate owner, extension, %PDF- magic bytes, <= 50 MB, hash dedupe
  API->>DB: create pending PaperAnalysis + update title
  API->>Disk: UUID-prefixed file write
  API->>API: create background _run_ingest task
  API-->>UI: status=processing
  API->>Parser: PyPDFLoader, cleaning, section tagging, chunking (with paper_id & page)
  Parser->>Q: embed batches of 64 and upsert
  UI->>API: GET /chats/{id}/status until ready/failed
```

`pdf_parser.py` loads pages through a four-worker executor, removes the reference/bibliography tail, strips non-ASCII characters, normalizes whitespace, rejects pages shorter than 30 characters, and applies header-based heuristic section labels. It invokes `ParsingAgent` before `RecursiveCharacterTextSplitter` creates 1,000-character chunks with 200-character overlap. Chunks under 50 characters are discarded; retained chunks include `chat_id`, `paper_id`, `page`, `source_filename`, `section`, and `char_count` metadata.

`FastGPUEmbeddings` runs `sentence-transformers/all-MiniLM-L6-v2` on CUDA when available, otherwise CPU, and stores normalized 384-dimensional vectors in the Qdrant `research_papers` collection with payload indexes on `metadata.chat_id` and `metadata.paper_id`. Ingestion uses the pluggable `PdfParser` protocol (`src/research_intelligence_system/rag/pdf_backends.py`, configured via `PDF_PARSER=docling|pymupdf|legacy`), defaulting to **Docling** on CPU (`DOCLING_DEVICE=cpu`, `0 MB` VRAM, `TableFormerMode.ACCURATE`, RapidOCR enabled, picture VLM descriptions off) with automatic runtime fallback to **PyMuPDF**. Both backends extract structured tables (`type=table` chunks, persisted in `paper_tables`), embedded raster figures/images with nearest captions (`type=figure` chunks, PNGs saved under `artifacts/data/<chat_id>/figures/<paper_id>/`, persisted in `paper_figures`, served via `/chats/{chat_id}/papers/{paper_id}/figures/{figure_id}.png`), and separate `references_raw` storage excluded from embeddings. It creates the `PaperAnalysis` row with MD5 file hash and `pending` status before vector insertion, and rejects duplicate uploads in the same chat (`409 Conflict`).

## 6. Analysis orchestration

`OrchestratorAgent.run_full_analysis()` runs a per-paper workflow and then runs cross-paper stages. It marks each paper `running`, records errors/status in PostgreSQL, and treats several optional integrations as non-fatal. It coordinates OpenRouter use through a central rolling-window token budget and a minimum inter-completion gap.

```mermaid
flowchart TD
  START[Triggered analysis] --> LOAD[Load PaperAnalysis + sections from Qdrant]
  LOAD --> ENT[ExtractionAgent]
  ENT --> SUM[SummarizerAgent]
  SUM --> CRIT[CriticAgent]
  CRIT --> HALL[Summary faithfulness scoring]
  HALL --> TRI[TripleExtractor]
  TRI --> TF[Triple faithfulness filter]
  TF --> BUILD[GraphBuilder / Neo4j]
  BUILD --> REFS[Reference parsing + OpenAlex/S2/arXiv resolution + CITES edges]
  REFS --> ARX[Related papers: arXiv + OpenAlex + Semantic Scholar + coupling]
  ARX --> GAP[GapDetectionAgent]
  GAP --> GS[Gap evidence scoring]
  GS --> SNAP[Graph evolution snapshot]
  SNAP --> DONE[Mark paper complete]
  DONE --> CMP[ComparisonAgent]
  CMP --> CPG[Cross-paper gap detection if >1 paper]
  CPG --> LIT[LiteratureReviewAgent]
```

### Agents

| Component | Main behavior | Important output |
| --- | --- | --- |
| `ExtractionAgent` | OpenRouter JSON extraction with retry/validation. | Entity lists and paper metadata. |
| `SummarizerAgent` | Local BART summaries per section, then OpenRouter synthesis. | Section summaries plus `comprehensive` summary. |
| `CriticAgent` | Scores and may refine the summary through a LangGraph loop. | Refined summary, quality score, missing entities, validation. |
| `hallucination_detector` | BGE cross-encoder scores summary sentences against up to 10 chunks. | Hallucination/faithfulness rate and unsupported sentences. |
| `TripleExtractor` | Cleans math noise, asks OpenRouter for up to 25 typed triples, validates and deduplicates. | Triples with confidence. |
| Triple filter | Cross-encoder checks `subject relation object` claims against source chunks before persistence. | `knowledge_triples` (`is_supported` + `rejected_reason`) and `PaperAnalysis.triples` (supported only). |
| `GraphBuilder` | Writes paper/entity nodes, entity-to-paper edges, and triple edges. | Chat-scoped Neo4j graph. |
| `ArxivService` | Builds an entity/title query and returns related arXiv records. | `similar_papers`. |
| `GapDetectionAgent` | Uses graph-derived missing relations plus LLM interpretation. | Missing edges, gap records, directions, novelty. |
| Gap scorer | Scores supplied supporting evidence against chunks. | `evidence_score`, `evidence_grounded`. |
| `ComparisonAgent` | Builds comparison output from uploaded analyses and related papers. | Table, ranking, trends, positioning. |
| `detect_cross_paper_gaps` | Runs only for a multi-paper chat. | Cross-paper gaps, field insight, novelty. |
| `LiteratureReviewAgent` | Extracts themes and generates a review via a retrying LangGraph. | Review text, themes, quality, gaps and directions. |

### Rate limiting and concurrency

`LLMRateLimiter` maintains a per-model 60-second token reservation ledger and enforces a 4-second inter-stage completion gap. Agent methods that self-throttle call the synchronous limiter in graph nodes; other public methods are paired with `notify_llm_complete()` by the orchestrator. CPU/GPU blocking operations are dispatched through thread pools, including PDF work, embeddings, reranking, graph builds, and cross-encoder faithfulness checks.

## 7. Knowledge graph and research-gap architecture

```mermaid
flowchart LR
  E[Extracted entities] --> EN[Neo4j Model/Dataset/Task/Metric/Method nodes]
  T[Validated triples] --> RE[Typed relationship edges]
  P[PaperAnalysis] --> PN[Paper node]
  PN --> CM[CONTAINS_MODEL]
  PN --> UD[USES_DATASET]
  EN --> GAP[Read node sets and relationship sets]
  RE --> GAP
  GAP --> LLM[Contextualize graph gaps with OpenRouter]
  LLM --> SNAP[Persist evolution snapshot]
```

Neo4j node identity uses `chat_id` as a namespace. `Paper` is unique on `paper_id`; model, dataset, task, metric, and method nodes use `(name, chat_id)` node keys. Graph edges include direct triples and `CONTAINS_MODEL`/`USES_DATASET` links. Allowed triple relationships are:

`TRAINED_ON`, `EVALUATED_ON`, `ACHIEVES`, `USES`, `IMPROVES_OVER`, `PROPOSED_BY`, `APPLIED_TO`, `COMPARED_WITH`, `BASED_ON`, `REPLACES`, `OUTPERFORMS`, `BOUNDED_BY`, and `EXTENDS`.

The triple extractor prioritizes result, methodology, abstract, conclusion, and introduction text, strips common LaTeX/formula patterns, rejects invalid relations/pure numeric/math entities, sorts `ACHIEVES` triples first, and caps its requested output at 25. The gap agent combines graph queries with LLM contextualization, so the final gap prose remains generative even when its candidate missing relationships are graph-derived.

`GraphEvolutionTracker` saves a `GraphSnapshot` after each processed paper: node/edge counts and deltas, current gaps, gaps opened/closed, closure rate, velocity, and serialized gap keys (including `evidence_score` and `paper_id`). These snapshots and the Neo4j graph are exposed through `/api/v1/chats/{chat_id}/graph`, `/api/v1/chats/{chat_id}/graph/evolution`, and `/api/v1/chats/{chat_id}/graph/persistent-gaps` (`api/graph_router.py`), rendered in Streamlit via the **Knowledge Graph** (PyVis with type/paper/relation/confidence filters, node-neighbor search highlighting, and node cap pagination) and **Gap Evolution** (Plotly charts and persistent-gaps table) tabs.

## 8. Hybrid GraphRAG QA

```mermaid
flowchart TD
  Q[User question plus recent chat history] --> SEC[Infer section hint]
  SEC --> D[Qdrant dense retrieval, k=20]
  SEC --> B[Build/use per-chat BM25, k=20]
  SEC --> G[Extract query entities and ask Neo4j subgraph]
  D --> RRF[Reciprocal rank fusion, k=60]
  B --> RRF
  RRF --> RR[BGE cross-encoder rerank to 5]
  G --> CTX[Graph context]
  RR --> CTX
  CTX --> LLM[OpenRouter answer synthesis]
  WEB[Optional Tavily search] --> LLM
  PA[Structured paper analysis from PostgreSQL] --> LLM
  LLM --> SSE[SSE tokens or JSON answer]
```

`ChatService` takes the recent Redis memory, keeps the last six messages, truncates assistant answers in prompt history, stores both request and response (including resolved `sources` provenance) in Redis and PostgreSQL, and sends the resolved query to `qa_system`. `qa_system` runs retrieval (`retrieve_context_with_sources`), optional web search, and a compact structured-analysis lookup concurrently with timeouts of 30, 10, and 5 seconds. It instructs OpenRouter to cite retrieved chunks inline as `[1]`, `[2]`, strips any invalid markers with `sanitize_citations()`, returns a heuristic confidence score plus structured `sources`, and caches qualifying answers for five minutes. For PDF inspection, `GET /api/v1/chats/{chat_id}/papers/{paper_id}/page/{page_number}.png` renders authenticated pages with PyMuPDF and optional snippet highlighting for the Streamlit viewer.

The retriever filters Qdrant by `metadata.chat_id`, creates a per-chat BM25 index from current Qdrant chunks, applies a heuristic section filter for query terms such as method/results, performs reciprocal-rank fusion, and reranks textual candidates with `BAAI/bge-reranker-base`. Graph context is added separately as natural-language triples. Failure of BM25 or Neo4j context is non-fatal.

## 9. Data model

| Table | Core contents |
| --- | --- |
| `users` | UUID, unique email/username, bcrypt hash, activation state. |
| `chats` | User owner, title, LLM selection, web-search preference, soft-delete flag/timestamps. |
| `messages` | Chat role/content, source and confidence metadata. |
| `paper_analyses` | Filename/hash, entity and summary JSON, refined/critic outputs, faithfulness, triples, related papers, gaps, novelty, status/error. |
| `knowledge_triples` | Queryable per-paper/chat triple rows and confidence. |
| `paper_comparisons` | Paper ids, comparison type/table, ranking, trends, positioning, web-paper records. |
| `literature_reviews` | Themes, review, gap summary, directions, quality, cross-paper fields. |
| `graph_snapshots` | Ordered graph/gap evolution metrics and snapshot JSON. |
| `analysis_runs` | Per-run status, total duration (`duration_ms`), LLM ID, timestamps, and error summary. |
| `analysis_stage_runs` | Per-stage status, `duration_ms`, `model_name`, `input_tokens`, `output_tokens`, `total_tokens`, and error detail. |
| `jobs` | Durable `ingest`/`analyze` job records, worker heartbeat, cancellation flag, and partial unique index preventing concurrent analyses per chat. |
| `job_stages` | Idempotent per-stage checkpoint records (`succeeded`, `failed`, `skipped`, output pointer) used for resume. |

`PaperAnalysis` is the primary read model returned by the analysis endpoint. Qdrant and Neo4j do not replace this relational record; they serve semantic retrieval and relationship traversal respectively.

## 10. HTTP interface

All routes use `/api/v1`. Route groups are `/auth`, `/chats`, paper routes under `/chats`, and `/health`.

| Endpoint | Auth | Notes |
| --- | --- | --- |
| `POST /auth/register`, `POST /auth/login` | No | Rate-limited (`429`); login issues 30m access JWT, rotated refresh token, and single-use UA-bound session (`15m`), with account+IP lockout. |
| `POST /auth/refresh` | No | Rotates a single-use Redis-backed refresh token (`7d`) into a new access/refresh token pair. |
| `POST /auth/logout` | Bearer | Blocklists the presented access JWT and revokes optional refresh token. |
| `GET/DELETE /auth/session/{id}` | No | Single-use UA-bound restore (`id` redacted from access logs) or delete session data. |
| `POST/GET /chats` | Bearer | Creates/lists owned chats. |
| `GET/PATCH/DELETE /chats/{id}` variants | Bearer | History, rename, deletion routes validate chat owner. |
| `POST /chats/{id}/upload` | Bearer | Streams PDF safely and enqueues a durable `ingest` job. |
| `GET /chats/{id}/status` | Bearer + owner check | Durable ingestion job state from PostgreSQL. |
| `POST /chats/{id}/analyze` | Bearer | Enqueues durable analysis (`?resume=true&force=false`; `409` if already active). |
| `POST /chats/{id}/analysis/cancel` | Bearer | Cooperative cancellation signal between pipeline stages. |
| `GET /chats/{id}/analysis-status` | Bearer + owner check | Mapped durable job status plus persisted `stages` timings and LLM token usage. |
| `GET /chats/{id}/analysis` | Bearer | Consolidated persisted analysis. |
| `POST /chats/{id}/message` | Bearer | Complete QA JSON response. |
| `POST /chats/{id}/stream` | Bearer | `text/event-stream`, events end in `[DONE]`. |
| `GET /health/live` | No | Process liveness probe (`200`). |
| `GET /health/ready` | No | Readiness probe for PostgreSQL, Redis, Qdrant, Neo4j (`200` / `503`) plus OpenRouter/Tavily config state. |
| `GET /health` | No | Aggregate component readiness payload (`200`). |

## 11. Deployment topology

`docker-compose.yml` defines the four stateful backing services (Qdrant, PostgreSQL 17, Redis 8.4, and Neo4j 5.26 Community) with health checks and named volumes. The FastAPI API, durable async worker (`src/research_intelligence_system/worker.py`, built directly on `redis.asyncio` + PostgreSQL instead of `arq` to keep `redis 8.x` compatibility and minimal dependencies), and Streamlit UI run locally from `.venv` so GPU models only load in the worker/local runtime.

```text
Browser -> Streamlit :8501 -> FastAPI :8000 -> Redis Queue -> Local Worker (.venv GPU)
                                  |                                   |
                                  +-> PostgreSQL :5432 <--------------+
                                  +-> Redis :6379      <--------------+ (shared OpenRouter TPM limiter)
                                  +-> Qdrant :6333     <--------------+
                                  +-> Neo4j Bolt :7687 <--------------+
                                  +-> OpenRouter / Tavily / arXiv over HTTPS
```

For production, replace Compose credentials and volumes with managed or hardened equivalents; terminate TLS in front of both applications; ensure all services are observable; and run only dependencies verified in a locked environment.

## 12. Operational constraints and technical debt

1. Remaining in-memory caches (BM25, vector-search, reranker, QA-answer cache) are per-process caches; invalidation does not broadcast across multiple API workers.

## 13. Supporting modules

- `evaluation/`: reproducible evaluation harness (`datasets/` benchmark JSONL files and arXiv downloader, `runners/` for retrieval/answer/triple/summary/cost ablations, and `run.py` CLI generating dated reports and `docs/EVALUATION.md`), sharing metrics with `src/research_intelligence_system/evaluation/metrics.py`.
- `scripts/`: verification and maintenance utilities (`smoke_test.py`, `backfill_paper_id.py`, `find_orphans.py`).

## 14. Configuration reference

Required service/configuration keys are `OPENROUTER_API_KEY`, `FRONTEND_ORIGIN_URL`, `BACKEND_ORIGIN_URL`, `ENVIRONMENT` (`development` or `production`), `DATABASE_URL`, `QDRANT_URL`, `SECRET_KEY` (>= 32 chars, validated on startup), `REDIS_URL`, `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD`. `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB` configure the Compose PostgreSQL container (required via `.env`, no hardcoded defaults). `TAVILY_API_KEY` enables optional web search. `HF_TOKEN`, `HUGGINGFACEHUB_API_TOKEN` (or legacy `HUGGINFACEHUB_API_TOKEN`), and `COOKIE_SECRET` are also loaded by `Settings`. See `.env.example` and [README.md](README.md) for a safe template.

Do not record real keys, default credentials, or production secret material in project documentation. See [README.md](README.md) for a safe environment-variable template and local startup commands.
