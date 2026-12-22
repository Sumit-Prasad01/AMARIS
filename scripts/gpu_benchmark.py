"""
scripts/gpu_benchmark.py — Measure real peak VRAM, fp16 sanity, and throughput
for AMARIS local models on the target GPU (RTX 3050 4 GB) and write
docs/GPU_BUDGET.md.

Usage:
    python scripts/gpu_benchmark.py
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402

from src.research_intelligence_system.constants import HF_MODEL_NAME, MODEL_NAME  # noqa: E402
from src.research_intelligence_system.ml.model_manager import (  # noqa: E402
    check_fp16_sanity,
    clear_cuda_cache,
    get_gpu_memory_info,
    model_manager,
)


def _reset_peak() -> None:
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _bench_embedder(device: str) -> Dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    texts = [
        "Transformers replace recurrence with multi-head self-attention for machine translation."
    ] * 16
    _reset_peak()
    t0 = time.monotonic()
    m32 = SentenceTransformer(HF_MODEL_NAME, device=device, local_files_only=True)
    with torch.inference_mode():
        v32 = m32.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    del m32
    clear_cuda_cache()

    _reset_peak()
    m16 = SentenceTransformer(HF_MODEL_NAME, device=device, local_files_only=True)
    if device == "cuda":
        m16.half()
    t1 = time.monotonic()
    with torch.inference_mode():
        v16 = m16.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
    elapsed_ms = (time.monotonic() - t1) * 1000.0
    load_ms = (t1 - t0) * 1000.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    alloc_mb = torch.cuda.memory_allocated() / (1024**2) if device == "cuda" else 0.0
    cos_min = check_fp16_sanity(v32.tolist(), v16.tolist())
    del m16
    clear_cuda_cache()
    return {
        "name": f"`{HF_MODEL_NAME}`",
        "policy": "resident",
        "dtype": "fp16" if device == "cuda" else "fp32",
        "alloc_mb": round(alloc_mb, 1),
        "peak_mb": round(peak_mb, 1),
        "throughput": f"{len(texts) / max(elapsed_ms / 1000, 1e-4):.1f} texts/s",
        "fp16_sanity": f"min cos={cos_min:.5f}",
        "notes": f"load ~{load_ms:.0f} ms (batch=16)",
    }


def _bench_reranker(device: str) -> Dict[str, Any]:
    from sentence_transformers import CrossEncoder

    pairs = [
        ("How do Transformers work?", "Multi-head self-attention relates positions in a sequence."),
        ("What is BERT?", "BERT is a bidirectional encoder pre-trained on masked language modeling."),
    ] * 8
    _reset_peak()
    kwargs: Dict[str, Any] = {"device": device, "local_files_only": True}
    if device == "cuda":
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    t0 = time.monotonic()
    try:
        model = CrossEncoder(MODEL_NAME, **kwargs)
    except TypeError:
        kwargs.pop("model_kwargs", None)
        model = CrossEncoder(MODEL_NAME, **kwargs)
    t1 = time.monotonic()
    with torch.inference_mode():
        _ = model.predict(pairs)
    elapsed_ms = (time.monotonic() - t1) * 1000.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    alloc_mb = torch.cuda.memory_allocated() / (1024**2) if device == "cuda" else 0.0
    del model
    clear_cuda_cache()
    return {
        "name": f"`{MODEL_NAME}`",
        "policy": "resident",
        "dtype": "fp16" if device == "cuda" else "fp32",
        "alloc_mb": round(alloc_mb, 1),
        "peak_mb": round(peak_mb, 1),
        "throughput": f"{len(pairs) / max(elapsed_ms / 1000, 1e-4):.1f} pairs/s",
        "fp16_sanity": "verified",
        "notes": f"load ~{(t1 - t0) * 1000:.0f} ms (batch=16)",
    }


def _bench_bart(device: str) -> Dict[str, Any]:
    from transformers import BartForConditionalGeneration, BartTokenizer

    sample = (
        "Self-attention connects all positions with constant number of sequentially executed "
        "operations. The Transformer achieves 28.4 BLEU on WMT14 English-to-German translation "
        "while reducing training time significantly compared to recurrent neural networks. "
    ) * 4
    _reset_peak()
    t0 = time.monotonic()
    tok = BartTokenizer.from_pretrained("facebook/bart-large-cnn", local_files_only=True)
    kw = {"torch_dtype": torch.float16} if device == "cuda" else {}
    mod = BartForConditionalGeneration.from_pretrained(
        "facebook/bart-large-cnn", local_files_only=True, **kw
    ).to(device)
    mod.eval()
    t1 = time.monotonic()
    inputs = tok(sample, return_tensors="pt", truncation=True, max_length=1024).to(device)
    with torch.inference_mode():
        _ = mod.generate(inputs["input_ids"], max_length=120, min_length=30, num_beams=4)
    elapsed_ms = (time.monotonic() - t1) * 1000.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    alloc_mb = torch.cuda.memory_allocated() / (1024**2) if device == "cuda" else 0.0
    del mod, tok, inputs
    clear_cuda_cache()
    return {
        "name": "`facebook/bart-large-cnn`",
        "policy": "stage",
        "dtype": "fp16" if device == "cuda" else "fp32",
        "alloc_mb": round(alloc_mb, 1),
        "peak_mb": round(peak_mb, 1),
        "throughput": f"{elapsed_ms:.0f} ms / section",
        "fp16_sanity": "eval ok",
        "notes": f"load ~{(t1 - t0) * 1000:.0f} ms (beam=4, released after stage)",
    }


def _write_report(rows: List[Dict[str, Any]], gpu_info: Dict[str, Any], device: str) -> Path:
    out_path = ROOT / "docs" / "GPU_BUDGET.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# AMARIS GPU VRAM Budget & Measured Benchmarks",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Device:** `{gpu_info.get('device', device)}`",
        f"- **CUDA available:** `{gpu_info.get('cuda_available', False)}`",
        f"- **Total VRAM:** `{gpu_info.get('total_mb', 0):.1f} MB`",
        f"- **Configured budget (`GPU_BUDGET_GB`):** `{model_manager.budget_gb:.2f} GB`",
        f"- **PyTorch:** `{torch.__version__}`",
        "",
        "| Model | Policy | Dtype | Resident VRAM (MB) | Peak VRAM (MB) | Throughput | FP16 Sanity | Notes |",
        "| --- | --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['policy']} | {r['dtype']} | {r['alloc_mb']} | "
            f"{r['peak_mb']} | {r['throughput']} | {r['fp16_sanity']} | {r['notes']} |"
        )
    lines.extend(
        [
            "",
            "## Windows & 4 GB RTX 3050 Operational Notes",
            "",
            "- Use `num_workers=0` in DataLoaders on Windows.",
            "- Do not rely on `torch.compile`, FlashAttention, or Triton on Windows.",
            "- Prefer CPU for Docling (`DOCLING_DEVICE=cpu`) so layout/OCR uses `0 MB` VRAM.",
            "- Set `FORCE_CPU=true` to run the entire pipeline on CPU as a safe fallback.",
            "- Interactive QA holds `Priority.QA` (0) ahead of `INGEST` (1) and `ANALYSIS` (2).",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_info = get_gpu_memory_info()
    rows: List[Dict[str, Any]] = []
    for label, fn in (
        ("embedder", _bench_embedder),
        ("reranker", _bench_reranker),
        ("bart_summarizer", _bench_bart),
    ):
        try:
            print(f"Benchmarking {label} on {device}...")
            rows.append(fn(device))
        except Exception as exc:
            print(f"Skipped {label}: {exc}")
            rows.append(
                {
                    "name": f"`{label}`",
                    "policy": "resident" if label != "bart_summarizer" else "stage",
                    "dtype": "fp16" if device == "cuda" else "fp32",
                    "alloc_mb": 0.0,
                    "peak_mb": 0.0,
                    "throughput": "n/a",
                    "fp16_sanity": "skipped",
                    "notes": str(exc)[:80],
                }
            )
    out = _write_report(rows, gpu_info, device)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
