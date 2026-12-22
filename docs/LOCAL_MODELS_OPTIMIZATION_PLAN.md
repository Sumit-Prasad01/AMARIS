# Local Models Upgrade & OpenRouter Quota Minimization Plan

## Goal Description

Upgrade AMARIS's local ML models inside the **4 GB RTX 3050 VRAM** budget (measured baseline: `583 MB` resident, `1.38 GB` peak with BART active in [GPU_BUDGET.md](GPU_BUDGET.md)) **and** minimize OpenRouter free-tier API calls and input tokens (~20 req/min, 50–1,000 req/day).

This plan covers:
1. **Embedding upgrade:** `sentence-transformers/all-MiniLM-L6-v2` (22M, 256-tok ctx) → **`BAAI/bge-small-en-v1.5`** (33M, 512-tok ctx, 384d drop-in) or optional **`nomic-ai/nomic-embed-text-v1.5`** (137M, 8,192-tok ctx, Matryoshka-sliced to 384d).
2. **Stage-1 local summarizer upgrade:** `facebook/bart-large-cnn` (406M, 1,024-tok ctx, news-trained, `798 MB` peak fp16) → **`allenai/led-base-16384`** (~162M, 16k-tok ctx, capped at `4,096` tokens on 4 GB VRAM, stage-loaded & released after stage).
3. **OpenRouter API-call & token reduction** (~12–20 calls/paper today → **~4–6 calls/paper**, or **0** on cached re-runs):
   - Tighten/filter `openrouter_vlm.py` calls (`VLM_MAX_FIGURES_PER_PAPER: 8 -> 2`, caption-relevance filter, optional default-off toggle).
   - Redis-backed LLM stage cache keyed by `(file_hash, stage, prompt_version, model)`.
   - Gate `CriticAgent` (currently up to 4–5 OpenRouter calls/paper!) behind local cross-encoder faithfulness + entity-coverage checks so passing summaries skip all critic LLM calls.
   - Feed local LED/BART section digests into `ExtractionAgent` instead of ~8.3k raw characters.
   - Tighten `max_tokens` across single-purpose stages (`triple_extractor.py`, `gap_detection_agent.py`, `literature_review_agent.py`).
4. **Re-indexing & measurement:** Qdrant re-index script (`scripts/reindex_embeddings.py`), updated `scripts/gpu_benchmark.py` entries, and Phase 6 retrieval/summary ablation verification before locking new defaults.

```mermaid
flowchart LR
    PDF[Uploaded PDF] --> DOC["Docling (CPU, 0 MB VRAM)"]
    DOC --> EMB["Local Embedder: bge-small-en-v1.5 / nomic-1.5 (384d, fp16)"]
    DOC --> VLM["OpenRouter VLM (max 2 relevant figs, optional)"]
    EMB --> QD[(Qdrant 384d)]
    QD --> RER["Local Reranker: bge-reranker-base (538 MB, fp16)"]
    QD --> LED["Local Stage-1 Summarizer: led-base-16384 (4k ctx, fp16, stage-loaded)"]
    LED --> CACHE{"Redis Stage Cache\n(file_hash, stage, v)"}
    CACHE -->|miss| OR["OpenRouter Free Tier\n(4-6 calls/paper max)"]
    CACHE -->|hit| OUT[Persisted Outputs — 0 API calls]
    OR --> CRIT{"Local Faithfulness >= 0.80\n& entity coverage >= 70%?"}
    CRIT -->|yes| OUT
    CRIT -->|no| REF["1 Critic Refine Call"]
```

---

## User Review Required

> [!IMPORTANT]
> **Re-indexing Qdrant is required when changing the embedding model.**
> Both recommended options keep `VECTOR_DIM = 384` so the Qdrant collection schema does **not** need to be recreated, **but** existing vector points from `all-MiniLM-L6-v2` are semantically incompatible with `bge-small-en-v1.5` / `nomic-embed-text-v1.5`. Run `scripts/reindex_embeddings.py` (or reset/re-upload PDFs) immediately after switching `HF_MODEL_NAME`.

> [!WARNING]
> **VRAM & Latency Tradeoff for `allenai/led-base-16384`.**
> LED-base uses sliding-window local attention (window 1024) + global attention on token 0, so weight VRAM drops from ~775 MB to ~350–400 MB fp16, **but** un-capped 16k inputs can still spike activations on a 4 GB card. Keep `LED_MAX_INPUT_TOKENS = 4096` (configurable up to `6144` if benchmarked safe) and verify exact peak VRAM via `scripts/gpu_benchmark.py` before switching the default.

> [!NOTE]
> **Zero new Python dependencies required.**
> `sentence-transformers`, `transformers`, `torch` (`2.15.0+cu132`), and `redis` are already installed. Note that `nomic-ai/nomic-embed-text-v1.5` requires `trust_remote_code=True` (and `einops` if not installed), whereas **`BAAI/bge-small-en-v1.5`** works natively with zero extra flags/packages.

---

## Open Questions

> [!IMPORTANT]
> Decisions to finalize before implementation:
> 1. **Embedding choice:** Start with **`BAAI/bge-small-en-v1.5`** (zero extra deps, 512 ctx, 384d, ~70 MB fp16) or **`nomic-ai/nomic-embed-text-v1.5`** (8k ctx, Matryoshka-sliced to 384d, ~275 MB fp16, `trust_remote_code=True`)?
> 2. **Figure VLM default:** Keep `ENABLE_FIGURE_VLM=true` with `VLM_MAX_FIGURES_PER_PAPER=2` + caption filtering, or default to `false` (opt-in per run)?
> 3. **Stage merging:** Keep `Extraction`, `Stage-2 Summary`, and `Triples` as separate cached stages (safer retries & resume checkpoints, ~3 calls/paper), or merge `Extraction + Stage-2 Summary` into 1 combined JSON call (~2 calls/paper)?
> 4. **ArXiv LED variant:** Prefer base `allenai/led-base-16384` or scientific-paper fine-tuned `patrickvonplaten/led-base-16384-finetuned-arxiv`? (Verify exact availability on Hugging Face Hub before downloading.)

---

## Proposed Changes

### 1. Configuration & Constants (Dependencies First)

#### [MODIFY] [settings.py](../src/research_intelligence_system/config/settings.py)
Make local model selection and OpenRouter quota guards env-configurable without editing code:

```python
    # Local embedding & summarization models (RTX 3050 4 GB budget)
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIM: int = 384
    EMBEDDING_QUERY_PREFIX: str = (
        "Represent this sentence for searching relevant passages: "
    )
    SUMMARIZER_BACKEND: str = "led"  # led | bart | none
    SUMMARIZER_MODEL_NAME: str = "allenai/led-base-16384"
    SUMMARIZER_MAX_INPUT_TOKENS: int = 4096

    # OpenRouter free-tier call & token minimization
    ENABLE_FIGURE_VLM: bool = True
    VLM_MAX_FIGURES_PER_PAPER: int = 2
    VLM_CAPTION_FILTER: bool = True
    LLM_STAGE_CACHE_ENABLED: bool = True
    LLM_STAGE_CACHE_TTL_SECONDS: int = 604800  # 7 days
    CRITIC_MIN_FAITHFULNESS_SKIP: float = 0.80
    CRITIC_MIN_ENTITY_COVERAGE_SKIP: float = 0.70
```

#### [MODIFY] [constants/\_\_init\_\_.py](../src/research_intelligence_system/constants/__init__.py)
Keep `HF_MODEL_NAME` and `VECTOR_DIM` aligned with `settings` defaults (`"BAAI/bge-small-en-v1.5"` and `384`) so existing imports across `evaluation/` and `scripts/` continue working without edits:

```python
VECTOR_DIM = 384  # compatible with all-MiniLM-L6-v2, bge-small-en-v1.5, and MRL-sliced nomic-v1.5
HF_MODEL_NAME = "BAAI/bge-small-en-v1.5"
```

#### [MODIFY] [.env.example](../.env.example)
Document `EMBEDDING_MODEL_NAME`, `SUMMARIZER_BACKEND`, `SUMMARIZER_MODEL_NAME`, `SUMMARIZER_MAX_INPUT_TOKENS`, `VLM_MAX_FIGURES_PER_PAPER=2`, `LLM_STAGE_CACHE_ENABLED=true`, and `CRITIC_MIN_FAITHFULNESS_SKIP=0.80`.

---

### 2. Local Embedder Upgrade (`vector_store.py`)

#### [MODIFY] [vector_store.py](../src/research_intelligence_system/rag/vector_store.py)
- Load `settings.EMBEDDING_MODEL_NAME` (falling back to `HF_MODEL_NAME`) inside `_load_embedder(device)`.
- Support Matryoshka truncation cleanly (`truncate_dim=settings.EMBEDDING_DIM` when using `nomic-embed-text-v1.5` and vector width > `EMBEDDING_DIM`, re-normalizing after slice).
- Apply `settings.EMBEDDING_QUERY_PREFIX` **only** inside `embed_query(text)` (critical for BGE/E5 retrieval quality; never prefix document chunks).
- Pass `trust_remote_code=True` only when the configured model ID starts with `nomic-ai/`.
- Keep `model_manager.register("embedder", ..., approx_gb=0.10..0.28)` aligned with the selected model.

```python
def _load_embedder(device: str) -> SentenceTransformer:
    model_name = settings.EMBEDDING_MODEL_NAME or HF_MODEL_NAME
    kwargs: Dict[str, Any] = {"device": device}
    if model_name.startswith("nomic-ai/"):
        kwargs["trust_remote_code"] = True
    model = load_with_local_fallback(SentenceTransformer, model_name, **kwargs)
    if device == "cuda":
        try:
            model.half()
        except Exception as exc:
            logger.debug(f"[GPU] embedder fp16 skipped: {exc}")
    return model
```

```python
def _maybe_truncate_and_normalize(vecs, target_dim: int):
    # Safe no-op for native 384d models (bge-small-en-v1.5 / MiniLM).
    # For MRL models (nomic-embed-text-v1.5 768d -> 384d), slice then L2-normalize.
    ...
```

---

### 3. Local Stage-1 Summarizer Upgrade (`summarizer_agent.py`)

#### [MODIFY] [summarizer_agent.py](../src/research_intelligence_system/agents/summarizer_agent.py)
- Generalize `_load_bart_bundle` → `_load_local_summarizer_bundle(device)` supporting `SUMMARIZER_BACKEND`:
  - **`led` (default):** `AutoTokenizer` + `AutoModelForSeq2SeqLM` loading `settings.SUMMARIZER_MODEL_NAME` (`allenai/led-base-16384` or arXiv-tuned variant) in `torch.float16` on CUDA. Sets `global_attention_mask` (`1` on BOS token `0`, `0` elsewhere) and caps input at `settings.SUMMARIZER_MAX_INPUT_TOKENS` (`4096`).
  - **`bart` (legacy fallback):** Existing `BartTokenizer` + `BartForConditionalGeneration` (`facebook/bart-large-cnn`).
  - **`none`:** Skips local Seq2Seq model loading cleanly (for ultra-low-RAM testing).
- Keep `policy="stage"` and `release_on_exit=True` inside `ModelManager.acquire("local_summarizer", priority=Priority.ANALYSIS)`.
- Increase section input slice from `text[:3000]` → `text[:12000]` when `SUMMARIZER_BACKEND == "led"` so full Methodology/Results sections are compressed **locally at 0 OpenRouter tokens**.
- Reduce `num_beams` from `4` → `2` on 4 GB VRAM when input > 2,048 tokens to cut beam activation peak memory and latency.
- Expose the produced `section_summaries` dict directly to downstream `ExtractionAgent` (see §5).

```python
def _generate_led_summary(bundle: Dict[str, Any], text: str, max_tokens: int, min_tokens: int) -> str:
    import torch

    tokenizer = bundle["tokenizer"]
    model_obj = bundle["model"]
    device = bundle["device"]
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=int(settings.SUMMARIZER_MAX_INPUT_TOKENS),
        padding=False,
    ).to(device)
    global_attention_mask = torch.zeros_like(inputs["input_ids"])
    global_attention_mask[:, 0] = 1
    num_beams = 2 if inputs["input_ids"].shape[1] > 2048 else 4
    with torch.inference_mode():
        ids = model_obj.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            global_attention_mask=global_attention_mask,
            max_length=max_tokens,
            min_length=min_tokens,
            no_repeat_ngram_size=3,
            num_beams=num_beams,
            early_stopping=True,
        )
    return tokenizer.decode(ids[0], skip_special_tokens=True)
```

---

### 4. Redis Stage Cache (0 API Calls on Re-Runs / Duplicate PDFs)

#### [NEW] `src/research_intelligence_system/core/llm_stage_cache.py`
- Deterministic cache key: `amaris:stage_cache:{stage}:{prompt_version}:{file_hash}:{model}` (falls back gracefully to no-op when Redis is unreachable or `LLM_STAGE_CACHE_ENABLED=false`).
- Methods: `get_cached_stage(stage, file_hash, model, prompt_version="v1")` and `set_cached_stage(...)` with TTL `settings.LLM_STAGE_CACHE_TTL_SECONDS` (7 days).
- Wired into `orchestrator_agent.py` around `entity_extraction`, `summarization`, `triple_extraction`, and `gap_detection` (skipped automatically when `force=true`).
- Re-uploading the same PDF in another chat or retrying after an unrelated stage failure consumes **0 OpenRouter calls** for already-cached stages.

---

### 5. OpenRouter Call & Input-Token Reductions

#### [MODIFY] [openrouter_vlm.py](../src/research_intelligence_system/tools/openrouter_vlm.py)
- Change default `VLM_MAX_FIGURES_PER_PAPER` from `8` → `2` (saves up to **6 API calls per paper**).
- Add `_is_high_value_figure(fig)` filter when `settings.VLM_CAPTION_FILTER` is `True`:
  - Prioritize figures whose caption contains keywords (`architecture`, `overview`, `pipeline`, `framework`, `results`, `ablation`, `comparison`, `accuracy`, `bleu`, `f1`, `plot`, `chart`, `curve`, `diagram`).
  - Skip tiny images (`min(width, height) < 180 px`) or logo-like aspect ratios (`max(w,h)/min(w,h) > 5.0`).
- Cache VLM description in Redis by SHA-256 of `image_bytes` so re-ingesting identical figures costs **0 VLM calls**.

#### [MODIFY] [critic_agent.py](../src/research_intelligence_system/agents/critic_agent.py)
Currently `CriticAgent` can make **up to 4–5 OpenRouter calls per paper**.
- Run the **local** `compute_hallucination_score()` + deterministic entity-coverage ratio check **first** (0 API calls).
- If `faithfulness_score >= settings.CRITIC_MIN_FAITHFULNESS_SKIP` (`0.80`) **and** `entity_coverage >= settings.CRITIC_MIN_ENTITY_COVERAGE_SKIP` (`0.70`) **and** `len(summary) >= 600`:
  - **Skip all Critic LLM calls**, compute a deterministic quality score (`0–10`) from faithfulness + coverage + length, and return immediately (**saves 2–5 OpenRouter calls/paper!**).
- When Critic refinement *is* triggered, cap `_MAX_ATTEMPTS = 1` instead of `2`.

#### [MODIFY] [extraction_agent.py](../src/research_intelligence_system/agents/extraction_agent.py) & [orchestrator_agent.py](../src/research_intelligence_system/agents/orchestrator_agent.py)
- Add optional `section_digests: Optional[Dict[str, str]] = None` parameter to `ExtractionAgent.extract(...)`.
- Run local Stage-1 LED/BART section compression **before** OpenRouter `entity_extraction` so `ExtractionAgent` receives compact local digests (~1,200–1,800 chars instead of ~8,300 raw chars — **~60% fewer input tokens**), while preserving raw `RESULTS TABLES` verbatim for metric accuracy.
- Tighten `max_tokens` caps on `triple_extractor.py` (`4000 -> 2000`), `gap_detection_agent.py` (`3000 -> 1800`), and `literature_review_agent.py` (`2500 -> 1800`) to avoid oversized generation reservations against the `20,000` TPM window.

---

### 6. Re-Indexing & Benchmark Scripts

#### [NEW] `scripts/reindex_embeddings.py`
- CLI utility that reads all existing chunks/payloads from Qdrant `research_papers` (or re-reads PDFs under `artifacts/data/`), re-embeds with the new `settings.EMBEDDING_MODEL_NAME` in `run_with_oom_retry()` batches, and upserts back with identical `paper_id`/`chat_id`/`page` metadata.
- Supports `--dry-run`, `--recreate` (required only if switching `384d -> 768d`), and prints elapsed time + chunk count.

#### [MODIFY] [gpu_benchmark.py](../scripts/gpu_benchmark.py)
- Add side-by-side rows for:
  - `sentence-transformers/all-MiniLM-L6-v2` vs `BAAI/bge-small-en-v1.5` (and optional `nomic-ai/nomic-embed-text-v1.5` 384d MRL)
  - `facebook/bart-large-cnn` vs `allenai/led-base-16384` (at 1k, 2k, 4k input lengths)
- Record real resident MB, peak MB, throughput, and fp16 cosine sanity in [GPU_BUDGET.md](GPU_BUDGET.md).

---

### 7. Documentation

#### [MODIFY] [README.md](../README.md) & [GPU_BUDGET.md](GPU_BUDGET.md)
- Update model table with measured numbers, re-index command, and expected OpenRouter calls/paper budget (`~4–6` cold, `0` warm cached).

---

## Expected Impact Summary

| Metric | Current Baseline | After This Plan |
| --- | --- | --- |
| **Embedder context** | 256 tokens (`all-MiniLM-L6-v2`) | **512** (`bge-small`) or **8,192** (`nomic-v1.5`) |
| **Local summarizer context** | 1,024 tokens (`bart-large-cnn`, news) | **4,096–6,144 tokens** (`led-base-16384`, long-doc) |
| **Peak VRAM (RTX 3050 4 GB)** | `~1.38 GB` (`~583 MB` resident) | **`~1.0–1.3 GB`** (`~610–810 MB` resident) |
| **OpenRouter VLM calls / paper** | up to `8` | **`0–2`** (caption-filtered + SHA-256 cached) |
| **OpenRouter Critic calls / paper** | up to `4–5` | **`0`** when local checks pass, else **`1`** |
| **Total OpenRouter calls / paper** | `~12–20` | **`~4–6` cold · `0` cached** |
| **Extraction input size** | ~8,300 chars raw | ~2,500–3,500 chars (LED digests + tables) |

---

## Verification Plan

### Automated Tests
1. Add `tests/unit/test_local_models_and_quota.py` covering:
   - Query-prefix applied only in `embed_query` (never `embed_documents`).
   - Matryoshka truncation + L2 re-normalization (768d → 384d).
   - LED global attention mask shape and `SUMMARIZER_BACKEND=none` bypass.
   - `llm_stage_cache` hit/miss/TTL and Redis-down graceful fallback (with fake Redis).
   - `openrouter_vlm` caption-relevance prioritization, small-image skip, `VLM_MAX_FIGURES_PER_PAPER=2` cap, and byte-hash cache hit.
   - `CriticAgent` short-circuits with **0 LLM calls** when local faithfulness ≥ `0.80` and entity coverage ≥ `0.70`, and runs 1 refine call when below threshold.
2. Run lint & full unit + GPU test suite:
   ```powershell
   .\.venv\Scripts\ruff.exe check .
   .\.venv\Scripts\pytest.exe -m "not integration" --cov -q
   ```

### Hardware & Evaluation Benchmarks (RTX 3050 4 GB)
1. Measure real peak VRAM, throughput, and fp16 sanity:
   ```powershell
   .\.venv\Scripts\python.exe scripts/gpu_benchmark.py
   ```
   Confirm peak VRAM with resident set + LED-base stays well below `GPU_BUDGET_GB=3.0` and fp16 cosine sanity `> 0.999`.
2. Run Phase 6 retrieval & summary ablations comparing old vs. new models (keep new defaults only if Recall@k/MRR/nDCG and ROUGE/faithfulness match or beat baseline):
   ```powershell
   .\.venv\Scripts\python.exe -m evaluation.run --suite retrieval
   .\.venv\Scripts\python.exe -m evaluation.run --suite summary
   ```
3. Re-index existing Qdrant points:
   ```powershell
   .\.venv\Scripts\python.exe scripts/reindex_embeddings.py --dry-run
   .\.venv\Scripts\python.exe scripts/reindex_embeddings.py
   ```

### Manual Verification
1. Upload a multi-page research paper with figures and run analysis once (cold): inspect `analysis-status` `stages` and logs to confirm **~4–6 OpenRouter calls total** and LED-base released after Stage 1.
2. Re-run analysis on the same paper (`force=false`) or re-upload the same PDF in a new chat: verify Redis stage cache logs hits and OpenRouter calls drop to **0**.
3. Ask 2–3 QA questions and confirm cited page highlights still resolve accurately after Qdrant re-indexing.
