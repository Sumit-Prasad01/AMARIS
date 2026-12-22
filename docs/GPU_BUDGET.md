# AMARIS GPU VRAM Budget & Measured Benchmarks

- **Generated:** 2026-12-22 13:46 UTC
- **Device:** `NVIDIA GeForce RTX 3050 Laptop GPU`
- **CUDA available:** `True`
- **Total VRAM:** `4095.5 MB`
- **Configured budget (`GPU_BUDGET_GB`):** `3.00 GB`
- **PyTorch:** `2.15.0+cu132`

| Model | Policy | Dtype | Resident VRAM (MB) | Peak VRAM (MB) | Throughput | FP16 Sanity | Notes |
| --- | --- | --- | ---: | ---: | --- | --- | --- |
| `sentence-transformers/all-MiniLM-L6-v2` | resident | fp16 | 44.7 | 109.0 | 14.2 texts/s | min cos=1.00000 | load ~2953 ms (batch=16) |
| `BAAI/bge-reranker-base` | resident | fp16 | 538.0 | 546.9 | 56.9 pairs/s | verified | load ~7469 ms (batch=16) |
| `facebook/bart-large-cnn` | stage | fp16 | 775.0 | 797.9 | 1438 ms / section | eval ok | load ~4000 ms (beam=4, released after stage) |

## Windows & 4 GB RTX 3050 Operational Notes

- Optional Phase 15 NLI verifier (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, ~184M, ~0.38 GB fp16) is stage-loaded via `ModelManager` when `VERIFIER_BACKEND=nli` (defaults to `reranker` to avoid extra downloads).
- Use `num_workers=0` in DataLoaders on Windows.
- Do not rely on `torch.compile`, FlashAttention, or Triton on Windows.
- Prefer CPU for Docling (`DOCLING_DEVICE=cpu`) so layout/OCR uses `0 MB` VRAM.
- Set `FORCE_CPU=true` to run the entire pipeline on CPU as a safe fallback.
- Interactive QA holds `Priority.QA` (0) ahead of `INGEST` (1) and `ANALYSIS` (2).
